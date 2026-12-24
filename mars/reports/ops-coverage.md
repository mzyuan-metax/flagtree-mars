# ops-coverage — 算子覆盖清单（四态）

> 口径：**项目有什么测什么**。本项目覆盖类别 = 算子（FLAGTREE_BACKEND=mars 路径
> kernel，经 triton-mars 血统编译链 ttir→ttgir→MLIR→mlir-opt→LLIR→htcc→hcfatbin
> 编译执行，参考值 = torch eager 同设备同输入对拍）。
> 四态：支持✅ / 不支持❌（原因具体）/ 初判不支持⏳（待深挖，不计分母）/ 转支持⬆️。
> **覆盖率 =（支持+转支持）/（支持+转支持+不支持）= 12/15 = 80%**（初判 1 项不计分母）。
> 复现：`bash mars/tests/run_all.sh`（test_ops 13 项 + 诊断 diag_transpose_gap.py）；
> 逐项数据见 `mars/reports/realcard-run-2026-12-25.log` 与 AGENTS.md §6。
> 真机：Mars GPU，HPCC SDK 3.10.2.6，flagtree 0.5.0+mars wheel，2026-12-25。

## 支持清单（✅ 12 项）

| # | 算子族 | 用例/形状 | 结果（vs torch eager） | 验证方式 |
|---|---|---|---|---|
| 1 | elementwise add（masked load/store） | vector_add f32，1M | max\|diff\|=0.000e+00（位级一致） | test_ops.py::vector_add_float32 |
| 2 | elementwise add f16 | vector_add f16，1M | max\|diff\|=0.000e+00 | test_ops.py::vector_add_float16 |
| 3 | elementwise add bf16 | vector_add bf16，1M | max\|diff\|=0.000e+00 | test_ops.py::vector_add_bfloat16 |
| 4 | elementwise relu/select（tl.where） | relu f32，1M | max\|diff\|=0.000e+00（位级一致） | test_ops.py::relu_f32 |
| 5 | block reduction：sum（loop+mask） | sum_reduction f32，1M | rel=1.256e-06（与厂商 wheel 对照位级一致） | test_ops.py::sum_reduction_f32 |
| 6 | block reduction：max（loop+mask） | max_reduction f32，1M | max\|diff\|=0.000e+00（位级一致） | test_ops.py::max_reduction_f32 |
| 7 | matmul（tl.dot，f32 累加） | fp16 512³，64×64×32 | rel=1.115e-06 | test_ops.py::matmul_float16 |
| 8 | matmul（tl.dot，f32 累加） | bf16 512³ | rel=8.176e-07 | test_ops.py::matmul_bfloat16 |
| 9 | softmax row-wise（max+exp+sum） | f32 128×1024 | max\|diff\|=3.725e-09 | test_ops.py::softmax_f32 |
| 10 | atomic_add（原子加序非确定） | f32，64K→64 bin | max\|diff\|=5.341e-05 < 1e-3（容差内） | test_ops.py::atomic_add_f32 |
| 11 | tl.trans 于 tl.dot 操作数路径 | C=A@Bᵀ fp16 256³ | rel=5.647e-07 | diag_transpose_gap.py::matmul_bt 探针 |
| 12 | fp8e4nv dtype cast（float32→fp8） | 4096 元素 | 与 torch cast 位级一致（bitwise True） | test_api.py::api_fp8_cast |

另（数学库映射面，计入上表族内证据）：
- tl.math builtin exp/rsqrt/sqrt（BuiltinFuncExt lowering → ext_hpcc_mathlib.bc）：
  f32 对拍 max\|diff\|=0.000e+00（test_ops.py::mathlib_builtin_f32）；
- libdevice extern exp/rsqrt（`nv_to_hpcc_map` `__nv_*`→`hc_math_func_*`）：
  f32 对拍 max\|diff\|=0.000e+00（test_ops.py::libdevice_extern_f32）。

lowering 路径覆盖（TritonMarsGPUToLLVM）：LoadStore（masked/elementwise）✅、
Elementwise ✅、Reduce ✅、Dot/MMA ✅、atomic ✅、BuiltinFuncExt/mathlib ✅、
ConvertLayout——dot 管线内 ✅ / 独立 store ❌（见下）、Fp4ToFpScaled ⏳（见下）。

## 不支持清单（❌ 3 项，原因具体）

| # | 项 | 不支持原因 | 登记 |
|---|---|---|---|
| 1 | tl.trans / tl.permute 独立 store（load→trans→store 转置） | mars 后端 ConvertLayout 在 dot 管线之外对转置 blocked layout 的重排缺失——值以源 layout 顺序落位（上游规范 kernel `test_transpose` 亦复现；flagtree/triton-mars 双安装交叉实证为后端血统级缺口，非合并回归）；dot 内 trans 正常 | KI-FT-01；xfail 跟踪用例 test_ops.py::transpose_store_gap_tracking；诊断 diag_transpose_gap.py |
| 2 | TLE tile 扩展类 kernel（hctle 方言/passes + language/extra/hpcc/hctle） | 未移植（设计内裁剪）；compiler.py 条件导入守卫 `enable_hctle=False` 已实测；基础编译路径不依赖 | KI-FT-04；test_backend_guard.py::guard_hctle_not_ported |
| 3 | triton_dist / pyhtshmem 分布式 kernel | 未集成（设计内裁剪）；distributed dialect 导入守卫 `enable_dist=False` 已实测 | KI-FT-05；test_backend_guard.py::guard_dist_not_integrated |

## 初判不支持（⏳ 待深挖，不计分母）

| # | 项 | 初判依据 | 后续调研方向 |
|---|---|---|---|
| 1 | fp4_to_fp_scaled / rtne_no_nan（Fp4ToFpScaled lowering） | semantic/绑定/lowering 已并入，但基础验证套件未覆盖 fp4 路径，未做真卡专项验证 | 补 fp4 专项 kernel 真卡对拍（量化 GEMM 场景）后定四态归属 |

登记：`mars/docs/KNOWN-ISSUES.md` KI-FT-03；转支持时走 PORT-HISTORY「转支持记录」表。

## 转支持记录（⬆️）

暂无。机制与表式见 `mars/docs/PORT-HISTORY.md`。

## 上游测试套件可跑面（如实记录）

- `test/`（lit：Conversion/TritonGPU/Gluon/NVWS/Hopper/...）与 `unittest/`（gtest）
  依赖 triton-opt/FileCheck 等工具树——**mars 构建不建 bin/ 工具树**，lit/gtest 套件
  在本构建形态不可跑（tle lit 已按工具可用性门控）；功能验证面由 `mars/tests/`
  python 级 kernel 对拍套件承载（本清单）。
- `python/tutorials/` 教程 kernel 属 NVIDIA 主线语义示例，未纳入本清单验证面。

# KNOWN-ISSUES — 已知问题与规避

> 集中记录「现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态」。
> 与能力缺口清单（`mars/reports/`，四态）分开维护：本文件偏「问题与规避」，
> reports 偏「逐项支持/不支持结论」。状态流转（含「初判不支持→转支持」）与
> `mars/docs/PORT-HISTORY.md` 互链。

## KI-FT-01 tl.trans 独立 store 路径结果错乱（能力缺口，已确证）

- **现象**：`tl.trans(x)` / `x.T` 用于**独立 load→trans→store**（非 dot 操作数）时，
  store 出的值未按转置重排——观测到值以原始 layout 顺序落位
  （`o[n_i, m_j] = x[m_i, n_j]` 而非期望的 `x[m_j, n_i]`）；不同 block 尺寸
  （16/32/64/128）均复现，小尺寸还出现 NaN 垃圾值。
- **复现**：`mars/tests/diag_transpose_gap.py`（含上游规范 kernel：
  `python/test/unit/language/test_core.py::test_transpose` 的 load→x.T→store off2d.T 模式）；
  套件内跟踪用例 `test_ops.py::transpose_store_gap_tracking`（xfail 语义：缺口存在=PASS 跟踪，
  缺口消失=FAIL 告警走转支持流程）。
- **定界**（2026-12-25 真机实证，Mars GPU）：
  - 两个独立安装（flagtree wheel 与 triton-mars wheel，同一 mars codegen 后端血统）
    失败模式逐位一致 → **后端血统级缺口，非 FlagTree 三方合并回归**；
  - `tl.trans` 在 `tl.dot(a, tl.trans(b))` 操作数路径**正常**（fp16 rel ~5.6e-07）→
    缺口限定在 TritonMarsGPUToLLVM 的 ConvertLayout/store 独立路径；
  - 上游规范 kernel 在 vanilla triton（NVIDIA）语义下合法 → 非测试写法问题。
- **根因方向**：mars 后端 ConvertLayout 对 dot 管线之外的转置 blocked layout
  重排缺失/错误（store 值保持源 layout 顺序）。
- **规避**：转置需求改经 dot 操作数路径（`tl.dot(a, tl.trans(b))`）、
  或调整访存索引使 store 索引承担转置语义（值不 trans）、或 host 侧 `torch.t()`。
- **影响版本**：0.5.0 基线（main）。**是否上游缺陷**：否（mars 后端移植缺口）。
- **状态**：❌ 不支持（能力缺口，已确证；待深挖修复点）。登记于
  `mars/reports/ops-coverage.md` 不支持清单；修复后走「转支持」流程
  （PORT-HISTORY「转支持记录」+ KNOWN-ISSUES 改「已解决（转支持）」）。

## KI-FT-02 venv 系统站点包携带兄弟 triton-mars 发行版（环境口径，非 wheel 缺陷）

- **现象**：`importlib.metadata.entry_points()` 全局扫描看到 `triton.backends` 组含
  amd/mars/nvidia 三项；wheel 自身 `entry_points.txt` 实际只有 `mars`。
- **根因**：测试 venv 以 `--system-site-packages` 自兄弟 venv（另一项目的
  triton-mars 线环境）创建，兄弟 venv site-packages 中的 triton-mars 发行版
  （triton 3.6.0+mars 线）对其可见；
  全局 entry point 扫描聚合多发行版。运行时后端发现（`triton.backends.backends`）
  按「模块可导入」过滤，仍只解析出 `['mars']`（entry point 防御性跳过回归点，
  AGENTS §4 已记）。
- **规避/口径**：核验 wheel 打包口径时读 **flagtree dist 自身的 entry_points.txt**
  （`test_api.py::api_entry_point` 即此口径）；隔离环境建议不带
  `--system-site-packages` 或清理兄弟 triton 发行版。
- **影响版本**：环境级（与 wheel 无关）。**状态**：已定性（误报源），测试口径已固化。

## KI-FT-03 fp4_to_fp_scaled 未经真卡专项验证

- **现象/范围**：semantic/绑定/lowering 已并入（`language/semantic.py`
  `fp4_to_fp_scaled`/`rtne_no_nan` + TritonMarsGPUToLLVM Fp4ToFpScaled），
  但基础验证套件未覆盖 fp4 路径。
- **规避**：当前不支持依赖 fp4 扩展路径的 kernel；基础 fp32/fp16/bf16/int 路径不受影响。
- **影响版本**：0.5.0 基线。**是否上游缺陷**：否（验证缺口）。
- **状态**：⏳ 初判未验证（待深挖：补 fp4 专项 kernel 真卡对拍后再定四态归属）。

## KI-FT-04 hctle/TLE 未移植（能力缺口，设计内）

- **现象**：厂商发布线含 hctle 方言/passes（插件 so 内）与
  `triton/language/extra/hpcc/hctle` python 层；本树无（compiler.py 条件导入守卫，
  `enable_hctle=False` 已实测，见 `test_backend_guard.py`）。
- **影响**：TLE tile 扩展类 kernel 不在支持范围；基础编译路径不依赖 hctle。
- **影响版本**：0.5.0 基线。**状态**：❌ 不支持（设计内裁剪，登记 ops/api 清单）。

## KI-FT-05 pyhtshmem / triton_dist 未集成（能力缺口，设计内）

- **现象**：mars compiler 的 distributed dialect 导入为守卫态
  （`enable_dist=False` 已实测）；厂商独立 triton 发布线亦未含。
- **影响**：triton_dist 分布式编译路径不可用；核心单卡编译/运行不受影响。
- **影响版本**：0.5.0 基线。**状态**：❌ 不支持（设计内裁剪）。

## KI-FT-06 ext_hpcc_mathlib.bc 为 triton-mars 线构建产物复用

- **现象**：mars 后端数学库 bitcode（`tl.math`/libdevice 映射目标）复用 triton-mars
  线构建产物；与厂商 flagtree wheel 内版本非同一构建，但符号集一致（逐项核对过）。
- **验证**：`test_ops.py` mathlib builtin（exp/rsqrt/sqrt）与 libdevice extern
  （`libdevice.exp/rsqrt` 经 `nv_to_hpcc_map` → `hc_math_func_*`）真卡对拍通过
  （见 `mars/reports/ops-coverage.md`）。
- **影响版本**：0.5.0 基线。**状态**：已规避（行为验证通过；上游 hcExtMathLib
  源码不在本树，换 SDK 需复核 bitcode 兼容性）。

## 构建期已知坑（历史，已规避）

| 现象 | 根因 | 规避 | 状态 |
|---|---|---|---|
| LLVMExports generate 失败（ZLIB/zstd） | 无 zlib/zstd 开发头时 imported target 缺失 | 根 CMakeLists 内置 runtime 库 fallback IMPORTED target | 已规避 |
| tle lit 测试找不到 triton-opt | mars 构建不建 bin/ 工具树 | 按工具可用性门控 tle lit 测试 | 已规避 |
| 长构建 ssh 会话中断 | 构建时长超会话 | `nohup setsid ... &` detach + 日志轮询 | 纪律化 |

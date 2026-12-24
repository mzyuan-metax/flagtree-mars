# api-coverage — 函数 API 覆盖清单（四态）

> 口径：**项目有什么测什么**。FlagTree/triton 公开 API 面：包入口/后端选择/插件约定/
> 编译管线 API/语言核心面/运行时驱动/选项与调优。无 CLI/服务/Web 面（不测其余三类）。
> 四态：支持✅ / 不支持❌（原因具体）/ 初判不支持⏳（待深挖，不计分母）/ 转支持⬆️。
> **覆盖率 =（支持+转支持）/（支持+转支持+不支持）= 23/27 = 85.2%**（初判 2 项不计分母）。
> 复现：`bash mars/tests/run_all.sh`（test_api 20 项 + test_backend_guard 9 项）；
> 真机：Mars GPU，HPCC SDK 3.10.2.6，flagtree 0.5.0+mars wheel，2026-12-25。

## 支持清单（✅ 23 项）

### 包入口与后端选择（插件约定）

| # | API/约定 | 结果 | 验证方式 |
|---|---|---|---|
| 1 | 包导入与版本：flagtree wheel 提供 `triton` 模块，`triton.__version__=='3.6.0'` | OK | test_api.py::api_version |
| 2 | `triton._C.libtriton.mars` pybind 子模块（passes/load_dialects/mlir_opt/translate_mlir_to_llir/translate_llvmir_to_hcfatbin/link_extern_libs 全在位） | OK，无缺属性 | test_api.py::api_libtriton_mars |
| 3 | 后端发现 `triton.backends.backends == ['mars']`（entry point 防御性跳过：缺失模块不致崩溃） | OK | test_api.py::api_backends_list |
| 4 | `FLAGTREE_BACKEND=mars` 插件约定运行时表现（backend 包 + entry point + HPCCBackend/HpccDriver 可导入；setup.py 映射 TRITON_CODEGEN_BACKENDS） | OK | test_backend_guard.py::guard_flagtree_backend_convention |
| 5 | wheel mars-only 打包边界（运行时/打包目录均仅 mars；nvidia/amd 联编仅入 libtriton 方言链接） | OK | test_backend_guard.py::guard_wheel_mars_only |
| 6 | USE_HPCC 守卫行为：HPCC_PATH 在位 → `knobs.mars.use_hpcc=True` + htcc 路径解析；缺失 → False + 工具链路径 None（fail-fast 不静默） | 双态 OK | test_backend_guard.py::guard_use_hpcc_true/false |

### 运行时与目标

| # | API | 结果 | 验证方式 |
|---|---|---|---|
| 7 | `triton.runtime.driver.active` → HpccDriver（hc_runtime JIT 驱动） | OK | test_api.py::api_driver |
| 8 | `get_current_target()` → `GPUTarget(backend='hpcc', arch=80, warp_size=64)` | OK | test_api.py::api_target |
| 9 | `knobs.mars` 配置面（hpcc_path/use_hpcc/htgpu_llvm_path/htcc_path/mlir_opt_path） | OK（htcc=SDK htcgpu_llvm/bin/htcc，mlir-opt 包内） | test_api.py::api_knobs_mars |
| 10 | target_info 语义面：`is_cuda()/is_hpcc()`（hpcc 按 cuda 语义）、`is_hip()`=False；`TRITON_DISABLE_CUDA_CAMPAT=1` 回退开关双态 | OK | test_api.py::api_target_info + guard_campat_default/fallback |

### 编译管线 API

| # | API | 结果 | 验证方式 |
|---|---|---|---|
| 11 | `HPCCBackend.supports_target`（hpcc→True，cuda→False）+ parse_options/get_target_name | OK | test_api.py::api_backend_supports_target |
| 12 | 编译阶段 `make_ttir/make_ttgir/make_mlir/make_llir/make_hcfatbin` 全在位 | OK | test_api.py::api_compile_stages |
| 13 | `HPCCOptions` 编译选项 dataclass（num_warps/num_stages/num_ctas/maxnreg/pipeline/arch 等） | OK | test_api.py::api_options |
| 14 | entry point `triton.backends: mars`（flagtree dist-local entry_points.txt 仅 mars） | OK | test_api.py::api_entry_point |
| 15 | `triton.jit` 装饰器 + JITFunction `__getitem__` launch 执行 | OK（位级一致） | test_api.py::api_jit_run + test_ops 全套 |
| 16 | `JITFunction.warmup` → CompiledKernel（asm 阶段 ttir/ttgir/mlir/llir/hcfatbin） | OK | test_api.py::api_jit_warmup |
| 17 | 低层 `triton.compile(ASTSource, GPUTarget('hpcc',80,64))` | OK（metadata + hcfatbin） | test_api.py::api_compile_astsource |
| 18 | `triton.autotune` / `triton.Config` 多配置调优执行 | OK（位级一致） | test_api.py::api_autotune |
| 19 | `HPCCBackend.get_module_map`（libdevice → triton.language.extra.cuda.libdevice） | OK | test_api.py::api_module_map |
| 20 | `ext_hpcc_mathlib.bc` 数学库 bitcode 随包（tl.math/libdevice 映射目标） | OK | test_api.py::api_mathlib_bc |
| 21 | `triton.backends.mars.logger` 可选 launch trace（HCTRITON_LOG_LEVEL，默认 ERROR 级静默） | OK | test_api.py::api_logger |

### 语言核心面与工具

| # | API | 结果 | 验证方式 |
|---|---|---|---|
| 22 | `triton.language` 核心 API 面：arange/program_id/load/store（mask 语义）/where/max/sum/exp/dot/trans/atomic_add/cdiv/constexpr/多 dtype（f32/f16/bf16/fp8e4nv cast） | 13 算子用例全过（含位级一致判据） | test_ops.py 全套 |
| 23 | `triton.testing.do_bench` 基准工具 | OK | test_api.py::api_do_bench |

## 不支持清单（❌ 4 项，原因具体）

| # | 项 | 不支持原因 | 登记/验证 |
|---|---|---|---|
| 1 | nvidia/amd 后端运行时选择（`triton.backends.nvidia/amd`） | wheel 只打包 mars 后端（nvidia/amd 联编仅为满足 FlagTree 核心 NVWS/NVGPU 方言硬链接）；运行时导入 ModuleNotFoundError（实测） | test_backend_guard.py::guard_nvidia_amd_boundary |
| 2 | proton profiler（`triton.proton`） | 构建期 `TRITON_BUILD_PROTON=OFF` 裁剪，wheel 不含（ModuleNotFoundError 实测） | AGENTS.md §3 构建口径 |
| 3 | hctle/TLE python 层（`language/extra/hpcc/hctle`）与方言/passes | 未移植（设计内裁剪）；compiler.py 条件导入守卫，`enable_hctle=False` 实测 | KI-FT-04；guard_hctle_not_ported |
| 4 | triton_dist / pyhtshmem 分布式 | 未集成（设计内裁剪）；distributed dialect 守卫，`enable_dist=False` 实测 | KI-FT-05；guard_dist_not_integrated |

## 初判不支持（⏳ 待深挖，不计分母）

| # | 项 | 初判依据 | 后续调研方向 |
|---|---|---|---|
| 1 | gluon 执行面（`triton.experimental.gluon`） | 可导入（实测），但 kernel 执行面与 hpcc target 支持未验证；上游 test/Gluon 树在 mars 构建不建 | 评估 gluon 对 hpcc target 的依赖面，补最小 gluon kernel 真卡探针后定态 |
| 2 | fp4_to_fp_scaled 语义面（`semantic.fp4_to_fp_scaled`/`rtne_no_nan`） | 实现已并入（semantic/绑定/lowering），未做真卡专项验证 | 与 ops 清单 KI-FT-03 同源：补 fp4 专项对拍 |

## 转支持记录（⬆️）

暂无。机制与表式见 `mars/docs/PORT-HISTORY.md`。

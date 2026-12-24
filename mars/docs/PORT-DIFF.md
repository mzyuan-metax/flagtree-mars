# PORT-DIFF — 相对上游 FlagTree 0.5.0 的差异清单

> 人可读的移植差异清单：插件目录、构建系统改动、平台守护宏、python 层补丁、
> 更名标识符。便于复盘与向上游回馈。上游基线：flagos-ai/FlagTree commit
> `2c9a448f`（tag 0.5.0，triton 3.6.0 血统）。

## 1. 新增 mars 后端插件（`third_party/mars/`）

对齐 FlagTree 后端插件约定（与 `third_party/nvidia`、`third_party/amd` 同构）：

| 路径 | 内容 |
|---|---|
| `third_party/mars/CMakeLists.txt` | `add_triton_plugin(TritonMars triton_mars.cc)` → libtriton 的 mars pybind 子模块 |
| `third_party/mars/triton_mars.cc` | pybind `mars` 模块：passes 注册 / `load_dialects(HPCC)` / `mlir_opt` / `translate_mlir_to_llir` / `translate_llvmir_to_hcfatbin`（调 htcc）/ `link_extern_libs` |
| `third_party/mars/include/` | TritonMarsGPUToLLVM + TritonMarsGPUTransforms 头（Passes.td/h） |
| `third_party/mars/lib/` | op 级 lowering 与 pipeline passes（C++）：LoadStore / Dot(MMA) / Elementwise / Reduce / ConvertLayout / Barrier / SPMD / View / TensorPtr / BuiltinFuncExt / Fp4ToFpScaled 等 |
| `third_party/mars/backend/` | 打包进 `triton/backends/mars` 的 python 后端：`compiler.py`（HPCCBackend，make_ttir→ttgir→mlir→mlir-opt→llir→htcc→hcfatbin）、`driver.py`/`driver.c`（JIT 运行时驱动，hc_runtime）、`logger.py`（可选 launch trace，HCTRITON_LOG_LEVEL）、`lib/ext_hpcc_mathlib.bc`（hpcc 数学库 bitcode） |
| `third_party/mars/language/cuda/` | libdevice/gdc/utils（`triton.language.extra.cuda`，经 third_party 语言扩展机制打包） |

后端来源：triton-mars 线（triton 3.6.0 + mars codegen 后端全源码移植成果），
以三方合并方式（vanilla triton 3.6.0 / FlagTree 0.5.0 / triton-mars）并入。

## 2. 构建系统改动

| 文件 | 改动 |
|---|---|
| `setup.py` | `FLAGTREE_BACKEND=mars` → `backends=[mars]`；选中 mars 时 `TRITON_CODEGEN_BACKENDS` 追加 `nvidia;amd`（FlagTree 核心硬链接 NVWS/NVGPU 方言库，联编与厂商发布 libtriton 组成一致）；**wheel 只打包 mars 后端**；entry point `triton.backends: mars = triton.backends.mars` |
| 根 `CMakeLists.txt` | `FLAGTREE_BACKEND=mars` 走核心 `include/`+`lib/` 构建分支（与 cambricon 等同款）；`third_party/mars/include` 追加为后端头路径；ZLIB/zstd imported-target runtime fallback（无开发头机器可 generate） |
| `.gitignore` | `third_party/mars/backend/bin/`（mlir-opt 构建期拷贝，不进 git）；移除上游对 `AGENTS.md` 的忽略（本 fork 选择入库） |
| tle lit 测试 | 按工具可用性门控（mars 构建不建 bin/ 工具树，triton-opt 等不存在时跳过） |

## 3. USE_HPCC 条件编译守卫（核心侧 hpcc 适配）

hpcc 适配以 `-DUSE_HPCC` 守卫并入 FlagTree 核心（`TRITON_USE_HPCC` 打开，mars 后端默认开）。
双侧修改需手工三方合并的仅 7 个文件：`TritonOps.td`、`TritonGPUOps.td`、`Dialect.h`、
`Membar.cpp`、`TritonToTritonGPUPass.cpp`、`Ops.cpp`、`ir.cc`；其余为单侧差异自动合并。

关键合并点：`TritonOps.td` LoadOp 参数序 `…, isVolatile, flagtree_hints(FlagTree),
contiguityInterConstGroup(hpcc)`——mars 侧 `ChangeLayoutForConstancyLoad.cpp` 重建
LoadOp 时按此序补传 `getFlagtreeHints()`（FlagTree hint 管理与 hpcc 常量性分析的交汇点）。

## 4. python 层 mars 补丁（相对 vanilla triton 3.6.0）

| 文件 | 补丁 |
|---|---|
| `python/triton/knobs.py` | `mars_knobs`：HPCC_PATH / htcgpu_llvm 目录 / htcc / mlir-opt 路径探测；`use_hpcc` 随 HPCC_PATH 存在性 |
| `python/triton/language/core.py` | `nv_to_hpcc_map`：`__nv_*` → `hc_math_func_*`（走 ext_hpcc_mathlib.bc） |
| `python/triton/runtime/driver.py` | HpccDriver 优选（hpcc 设备激活驱动） |
| `python/triton/compiler/compiler.py` | hcfatbin 产物形态 + hpcc 跳过 max_threads 检查 |
| `python/triton/language/semantic.py` | `fp4_to_fp_scaled` / `rtne_no_nan` |
| `python/triton/language/target_info.py` | `is_cuda()/is_hpcc()`：hpcc target 按 cuda 语义处理（`TRITON_DISABLE_CUDA_CAMPAT=1` 可回退） |
| `python/triton/backends/__init__.py` | 后端发现防御性跳过：entry point 对应模块缺失时不报错（wheel 只打包 mars 时 nvidia/amd entry 不致崩溃） |

## 5. 更名标识符（卫生红线，非功能差异）

nvidia/amd 上游有两个标识符因巧合包含厂商栈子串，已更名（原名见移植台账，不入本仓库）：
`MmaEmitFn`、`gpuDirectRDMASupport`。全树厂商源栈标识扫描（大小写不敏感、含子串）= 0 命中。

## 6. 移除项

| 项 | 说明 |
|---|---|
| `.github/`（workflows/actions/dependabot/ISSUE 模板/CODEOWNERS） | 零 CI 约定 |
| `README_cn.md`（上游中文 README 指针） | 上游基线内为指向上游主页的链接文件；本仓 README 中英双版见根目录 |

## 7. 与厂商发布 wheel 的形态差异（逐项核实过，非盲抄）

详见 AGENTS.md §2.3 表。要点：mars 代码静态链入 libtriton.so（厂商为
`marsTritonPlugin.so` dlopen 插件，功能等价）；hctle/TLE 未移植（compiler.py
条件导入守卫）；python 层 compiler.py/driver.py 为更新一代（launch 路径泄漏修复、
`launch_pdl`/`extra_options` 选项、cap 87→89 映射；cap 80 路径与厂商等价）。

# AGENTS.md — FlagTree + mars (Mars HTHPCC / hpcc) 后端集成

> 面向 AI agent 与开发者：本仓库是什么、如何构建、关键集成决策、真卡验证结果与已知限制。
> 本仓库内容零厂商源栈标识，统一 **hpcc / mars / ht** 口径。

## 1. 仓库概述

- **项目**：[FlagTree](https://github.com/flagos-ai/FlagTree/) **0.5.0** 基线 + **`mars` codegen 后端**，面向 **Mars HTHPCC（hpcc）** GPU（`htcore1000/1500/1600`）。
- **Mars 版本**：`flagtree0.5.0-hpcc3.10.2.6`。
- **产物版本**：`flagtree-0.5.0+mars3.10.2.6`（与 HPCC SDK 3.10.2.6 配套；构建时经 `FLAGTREE_WHEEL_VERSION` 注入）。
- **基线**：FlagTree tag `0.5.0`（triton `3.6.0` 血统，`python/triton/__init__.py __version__='3.6.0'`）。
- **mars 后端来源**：triton 3.6.0 + mars 后端全源码移植线（`triton-mars` 成果，hpcc 口径），以三方合并方式并入 FlagTree 0.5.0 核心。

## 2. 集成设计

### 2.1 目录形态（对齐 FlagTree 后端插件约定）

```
third_party/mars/
├── CMakeLists.txt            # add_triton_plugin(TritonMars triton_mars.cc) → libtriton 的 mars pybind 子模块
├── triton_mars.cc            # pybind `mars` 模块：passes 注册 / load_dialects(HPCC) / mlir_opt /
│                             #   translate_mlir_to_llir / translate_llvmir_to_hcfatbin（调 htcc）/ link_extern_libs
├── include/                  # TritonMarsGPUToLLVM + TritonMarsGPUTransforms 头（Passes.td/h）
├── lib/                      # op 级 lowering 与 pipeline passes（C++）
└── backend/                  # 打包进 triton/backends/mars 的 python 后端
    ├── __init__.py
    ├── compiler.py           # HPCCBackend：make_ttir→ttgir→mlir→mlir-opt→llir→htcc→hcfatbin
    ├── driver.py / driver.c  # JIT 运行时驱动（hc_runtime），C 模板编译为 launch 模块
    ├── logger.py             # 可选 launch trace（HCTRITON_LOG_LEVEL，默认 ERROR 级静默）
    └── lib/ext_hpcc_mathlib.bc  # hpcc 数学库 bitcode（tl.math libdevice 映射目标）
```

- 后端发现：`FLAGTREE_BACKEND=mars` → setup.py `backends=[mars]` → `TRITON_CODEGEN_BACKENDS`、
  entry point `triton.backends: mars = triton.backends.mars`、`triton/backends/mars/` 打包。
- **联编说明**：FlagTree 0.5.0 核心（TritonGPU transforms / instrumentation）硬链接 nvidia/amd 的
  NVWS/NVGPU 等方言库，故 setup.py 在选中 mars 时把 `nvidia;amd` 一并加入 `TRITON_CODEGEN_BACKENDS`
  （与厂商发布 libtriton 的组成一致）；**wheel 只打包 mars 后端**。

### 2.2 核心三方合并（vanilla triton 3.6.0 / FlagTree 0.5.0 / triton-mars 线）

- hpcc 适配以 `USE_HPCC` 条件编译守卫并入核心（`-DUSE_HPCC` 由 `TRITON_USE_HPCC` 打开，mars 后端默认开）。
- 仅 7 个文件存在双侧修改需手工三方合并（`TritonOps.td`、`TritonGPUOps.td`、`Dialect.h`、`Membar.cpp`、
  `TritonToTritonGPUPass.cpp`、`Ops.cpp`、`ir.cc`）；其余为单侧差异自动合并。
- `TritonOps.td` LoadOp 参数序：`…, isVolatile, flagtree_hints(FlagTree), contiguityInterConstGroup(hpcc)`；
  mars 侧 `ChangeLayoutForConstancyLoad.cpp` 重建 LoadOp 时按此序补传 `getFlagtreeHints()`。
- python 层 mars 补丁：`knobs.mars`（HPCC_PATH/htgpu_llvm/htcc/mlir-opt 路径探测）、
  `language/core.py` 的 `nv_to_hpcc_map`（`__nv_*` → `hc_math_func_*`，走 ext_hpcc_mathlib.bc）、
  `runtime/driver.py` HpccDriver 优选、`compiler/compiler.py` hcfatbin 产物 + hpcc 跳过 max_threads 检查、
  `language/semantic.py` `fp4_to_fp_scaled`/`rtne_no_nan`、`language/target_info.py` `is_cuda()/is_hpcc()`
  （hpcc target 按 cuda 语义处理，`TRITON_DISABLE_CUDA_CAMPAT=1` 可回退）。

### 2.3 与厂商发布 wheel 的已知差异（逐项核实过，非盲抄）

| 项 | 厂商 wheel | 本树 | 说明 |
|---|---|---|---|
| mars 后端 python | compiler.py/driver.py 早期快照 | 更新一代（含 launch 路径 `Py_DECREF` 泄漏修复、`launch_pdl`/`extra_options` 选项、cap 87→89 映射） | 行为差异仅涉及 cap 86/89 与可选特性；Mars GPU（cap 80）路径等价 |
| mars 代码位置 | `backends/mars/lib/marsTritonPlugin.so`（dlopen 插件） | 静态链入 `libtriton.so` | triton-mars 已验证形态；功能等价 |
| hctle/TLE | 有（plugin so + `language/extra/hpcc/hctle`） | 无（compiler.py 条件导入守卫） | 已知限制，见 §5 |
| libtriton 组成 | nvidia+amd+mars(+hctle) | nvidia+amd+mars | 一致（除 hctle） |
| 行尾 | wheel 内 python 为 CRLF | LF | 打包差异，无行为影响 |

## 3. 构建方法（离线真卡机）

依赖：HPCC SDK（`/opt/hpcc`）、mars_llvm 开发包（LLVM/MLIR 22.0.0git，含 `libMLIRHPCCDialect.a`、
`libMLIRGPUToHPCCTransforms.a`、`bin/mlir-opt`、`bin/FileCheck`、`lib/cmake/{llvm,mlir,lld}`）、
python3.12 venv（torch/pybind11/cmake/ninja 经 site-packages 桥接可见）、`TRITON_OFFLINE_BUILD=1`。

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:$LD_LIBRARY_PATH
export TRITON_OFFLINE_BUILD=1
export TRITON_BUILD_PROTON=OFF
export LLVM_SYSPATH=$HOME/mars_llvm
export LLVM_LIBRARY_DIR=$HOME/mars_llvm/lib
export LLVM_INCLUDE_DIRS=$HOME/mars_llvm/include
export FLAGTREE_BACKEND=mars
export FLAGTREE_WHEEL_NAME=flagtree
export FLAGTREE_WHEEL_VERSION=0.5.0+mars3.10.2.6
export MAX_JOBS=16
export PATH=$HOME/mars_llvm/bin:$VENV/bin:$PATH
mkdir -p third_party/mars/backend/bin
cp -f $LLVM_SYSPATH/bin/mlir-opt third_party/mars/backend/bin/   # mlir-opt 不进 git
$VENV/bin/python -m pip wheel . --no-deps --no-build-isolation -w ~/flagtree-wheels/
```

构建期要点（坑记录）：
- `ZLIB::ZLIB` / `zstd::libzstd_shared`：无 zlib/zstd 开发头的机器上 LLVMExports 引用它们会 generate 失败，
  根 CMakeLists 已内置 runtime 库 fallback IMPORTED target。
- `FLAGTREE_BACKEND=mars` 时根 CMakeLists 走核心 `include/`+`lib/` 构建分支（与 cambricon 等同款），
  并把 `third_party/mars/include` 追加为后端头路径。
- tle 的 lit 测试依赖 triton-opt 等工具（mars 构建不建 bin/），已按工具可用性门控。
- 长构建用 `nohup setsid ... &` detach + 日志轮询；`pkill -f` 小心匹配到自身会话命令行。

## 4. 真卡验证（Mars GPU，HPCC SDK 3.10.2.6）

验证脚本：仓库外 `flagtree_verify.py`（vector-add f32/f16/bf16、sum-reduction、matmul fp16/bf16、
softmax、atomic-add；参考值 = torch eager）。运行环境：隔离 venv（`--system-site-packages` + site-packages
桥接，不动主 venv），`TRITON_BACKENDS_IN_TREE=1`，`LD_LIBRARY_PATH` 含 `/opt/hpcc/lib`、
`/opt/hpcc/htgpu_llvm/lib`、ompi 库目录。

产物：`flagtree-0.5.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`（414,011,264 B；
sha256 `ae3f644fb421ce478d53ecc13ce0d9ad2c2a3aad5a6400c1cf07b800b71dd13c`；125 文件）。
import 级：`triton 3.6.0`、`triton._C.libtriton.mars` OK、`knobs.mars.use_hpcc=True`
（htcc=`/opt/hpcc/htgpu_llvm/bin/htcc`）、后端发现 `['mars']`、激活驱动 `HpccDriver`、
target `GPUTarget(backend='hpcc', arch=80, warp_size=64)`；无 `TRITON_BACKENDS_IN_TREE`
环境变量亦可发现后端（entry point 防御性跳过的回归点）。

kernel 级（Mars GPU 真卡，与厂商 wheel 同机同脚本对照；参考值=torch eager）：

| 用例 | 厂商 wheel | 自产 wheel | 结论 |
|---|---|---|---|
| vector_add f32 (1M) | 0.000e+00 | 0.000e+00 | 一致 |
| vector_add f16 (1M) | 0.000e+00 | 0.000e+00 | 一致 |
| vector_add bf16 (1M) | 0.000e+00 | 0.000e+00 | 一致 |
| sum_reduction f32 | 1.297e-04 (rel 1.256e-06) | 1.297e-04 (rel 1.256e-06) | 位级一致 |
| matmul f16 512³ | 1.144e-04 (rel 1.115e-06) | 1.144e-04 (rel 1.115e-06) | 位级一致 |
| matmul bf16 512³ | 8.392e-05 (rel 8.176e-07) | 8.392e-05 (rel 8.176e-07) | 位级一致 |
| softmax f32 128×1024 | 3.725e-09 | 3.725e-09 | 位级一致 |
| atomic_add f32 | 9.155e-05 | 7.6e-05~9.5e-05（轮次间波动） | 一致（原子加序非确定，容差内） |

**SUMMARY 8/8 PASS**（自产）vs **8/8 PASS**（厂商基线）。确定性 kernel 数值位级一致
（同一编译管线 + 同一工具链）；atomic_add 波动来自原子浮点加序，属预期非确定。

wheel 文件清单 vs 厂商（125 vs 135）：
- 仅自产多出：`triton/backends/mars/logger.py`（可选 launch trace，新增文件）。
- 仅厂商有：`backends/mars/lib/marsTritonPlugin.so`（本树 mars 静态链入 libtriton，见 §2.3）、
  `instrumentation/libGPUInstrumentationTestLib.so`（测试库，0.5.0 的 mars 构建不建 test/ 树）、
  `language/extra/hpcc/hctle/*`（hctle python 层，见 §5 已知限制）。
- METADATA（Name/Version/Summary/Home-page/Author）与 entry_points 与厂商逐项一致。

### 4.1 功能测试闭环（2026-12-25，mars/tests/ 入库套件）

入库测试套件 `mars/tests/`（一键 `bash mars/tests/run_all.sh`；用法与判读见
`mars/docs/test-suite-usage.md`）：

| 套件 | 项数 | 结果（2026-12-25 真卡实跑） |
|---|---|---|
| `test_ops.py` 算子族 | 13 | 13/13 PASS（含 transpose 缺口 xfail 跟踪用例） |
| `test_api.py` 公开 API 面 | 20 | 20/20 PASS |
| `test_backend_guard.py` 插件约定与守卫 | 9 | 9/9 PASS |
| **合计** | **42** | **42/42 PASS，OVERALL: ALL SUITES PASS** |

- 原始日志：`mars/reports/realcard-run-2026-12-25.log`；四态清单：
  `mars/reports/ops-coverage.md`（算子 12/15=80%）、`mars/reports/api-coverage.md`
  （API 23/27=85.2%）；初判项（算子 1 + API 2）不计分母，登记
  `mars/docs/KNOWN-ISSUES.md`。
- **Runner 可复现门禁**：`run_all.sh` 写完/改动后已实跑验证（最终版 42/42）；
  仓库根相对路径自检（`$HERE/../..` 须含 setup.py + python/triton，失败 rc=4）。
- 新发现（本轮）：**KI-FT-01 tl.trans 独立 store 缺口**——上游规范 kernel
  （`test_core.py::test_transpose` 模式）在 mars 后端结果错乱；flagtree/triton-mars
  双安装交叉实证为后端血统级缺口（非合并回归）；`tl.dot` 内 trans 正常
  （rel 5.6e-07）。详见 `mars/docs/KNOWN-ISSUES.md` + `mars/tests/diag_transpose_gap.py`。
- 插件约定/守卫行为实证：`FLAGTREE_BACKEND=mars` 运行时表现（backend 包 + entry point +
  HPCCBackend/HpccDriver）、USE_HPCC 守卫双态（HPCC_PATH 在/不在 → use_hpcc True/False +
  工具链路径解析/None）、`TRITON_DISABLE_CUDA_CAMPAT` 回退双态、wheel mars-only 打包边界
  （nvidia/amd 运行时不可导入）、hctle/dist 守卫态——全部经 `test_backend_guard.py` 固化。
- 环境口径注意：测试 venv 以 `--system-site-packages` 自兄弟 venv 创建时，全局
  entry_points 扫描会混入兄弟 triton-mars 发行版的 amd/nvidia 项（KI-FT-02）；
  打包口径核验用 flagtree dist-local `entry_points.txt`（仅 mars），运行时后端发现
  不受影响（防御性跳过，仍 `['mars']`）。

### 4.2 性能基线（2026-12-25）

`mars/benchmarks/bench_kernels.py` vs torch 设备侧（SDK 库路径：hcBLAS/hcPyTorch）
同口径对照；台账与优化空间评估见 `mars/PERF.md`，原始数据
`mars/benchmarks/raw-2026-12-25-run1.log`。要点：elementwise/softmax 达 SDK 路径
0.69–0.94x；GEMM 面基准 kernel 为教学式固定 tile（0.16–0.49x vs hcBLAS），
优化空间（autotune/pipeline/dispatch）已登记，基线不是上限。

## 5. 已知限制

- **tl.trans 独立 store 路径结果错乱（KI-FT-01，2026-12-25 功能测试发现）**：
  load→`tl.trans`→store（非 dot 操作数）时值未按转置重排（以源 layout 顺序落位）；
  上游规范 kernel（`test_core.py::test_transpose`）亦复现；flagtree/triton-mars
  双安装交叉实证为 mars 后端血统级缺口（ConvertLayout dot 管线外重排缺失方向），
  非 FlagTree 合并回归；`tl.dot(a, tl.trans(b))` 操作数路径正常（rel 5.6e-07）。
  规避：转置经 dot 操作数路径 / store 索引承担转置语义 / host 侧 `torch.t()`。
  跟踪：xfail 用例 `test_ops.py::transpose_store_gap_tracking` + 诊断
  `mars/tests/diag_transpose_gap.py`；详见 `mars/docs/KNOWN-ISSUES.md`。
- **hctle/TLE 未移植**：厂商 wheel 含 hctle 方言/passes（`marsTritonPlugin.so` 内）与
  `triton/language/extra/hpcc/hctle` python 层；本树 compiler.py 对 hctle 为条件导入（缺失时跳过
  相关 passes），基础编译路径不依赖。TLE tile 扩展类 kernel 不在当前支持范围。
- **marsTritonPlugin.so 形态差异**：mars 代码静态链入 libtriton.so（见 §2.3）。
- **pyhtshmem / triton_dist**：未集成（厂商独立 triton wheel 亦未含；dist 相关代码路径为守卫态）。
- **ext_hpcc_mathlib.bc**：复用 triton-mars 线构建产物（与厂商 flagtree wheel 内版本非同一构建，
  符号集一致；上游 hcExtMathLib 源码不在本树）。
- **fp4_to_fp_scaled**：semantic/绑定/lowering 已并入，但未经真卡专项验证（基础验证套件未覆盖）。

## 6. 卫生铁律

- 全树厂商源栈标识扫描（大小写不敏感、含子串）= 0 命中。nvidia/amd 上游有两个标识符因巧合
  包含厂商栈子串，已更名（`MmaEmitFn`、`gpuDirectRDMASupport`；原名见移植台账，不入本仓库）。
- `.github/` 已移除（防 CI/dependabot 噪音）。
- `third_party/mars/backend/bin/`（mlir-opt 构建期拷贝）已入 `.gitignore`。
- 上游 `.gitignore` 原忽略 `AGENTS.md`；本 fork 选择入库（运维文档随树发布），已移除该忽略条目。
- GPU 型号全树零出现（X 系型号 → 泛称 Mars GPU；本轮已清除历史遗留 3 处）。
- 真机内部路径/venv 名不入仓（环境口径泛化；原始日志中 site-packages 路径以
  `<site-packages>` 占位）。

## 7. 审计记录

> 审计过程记录只入本节或 ledger（`mars/docs/PORT-HISTORY.md`），不入 README。

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-25 | 推送前全树红线（audit.sh） | flagtree-mars main（含 mars/ 扩展） | PASS（六项检查零命中；首跑 1 命中=审计记录自身复述型号字面，已改写后重扫通过） | 首跑命中为记录文本自引（非内容泄露） | 已修复并重扫通过；推送前复跑确认 |
| 2026-12-25 | 历史遗留 X 系型号自查 | AGENTS.md（3 处含 X 系型号字面的「Mars」标题/表注） | 真命中（§0.6 全树禁型号） | 非误报 | 已清除（→ Mars GPU 泛称）；README 重写时同步规避；审计记录自身亦不得复述型号字面 |
| 2026-12-25 | 原始日志卫生自查 | reports/benchmarks 原始数据 | 设备名行含 GPU 型号、venv 路径含内部路径 | 非误报 | 已脱敏（Mars GPU / `<site-packages>` 占位） |
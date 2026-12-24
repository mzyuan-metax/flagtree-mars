# QUICK_START — 编译 / 验证 / 运行详细步骤

> 根目录 README 的「编译」「验证」「运行」三节只留可复制代码块；完整步骤、
> 环境口径与排错在本文件。环境快照见 [ENV.md](ENV.md)。

## 1. 编译（离线真卡机）

### 1.1 前置

- HPCC SDK（`/opt/hpcc`：htcc、hc_runtime、htgpu_llvm）
- mars_llvm 开发包（LLVM/MLIR 22.0.0git：`libMLIRHPCCDialect.a`、
  `libMLIRGPUToHPCCTransforms.a`、`bin/mlir-opt`、`lib/cmake/{llvm,mlir,lld}`）
- Python 3.12 venv（torch / pybind11 / cmake / ninja 经 site-packages 桥接可见）

### 1.2 构建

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

# mlir-opt 构建期拷贝（不进 git）
mkdir -p third_party/mars/backend/bin
cp -f $LLVM_SYSPATH/bin/mlir-opt third_party/mars/backend/bin/

# 出 wheel（长构建：建议 nohup setsid detach + 日志轮询）
$VENV/bin/python -m pip wheel . --no-deps --no-build-isolation -w ~/flagtree-wheels/
```

### 1.3 构建注意事项（坑）

- `ZLIB::ZLIB` / `zstd::libzstd_shared`：无开发头时根 CMakeLists 已内置 runtime 库
  fallback IMPORTED target，无需额外处理。
- `FLAGTREE_BACKEND=mars` 时根 CMakeLists 走核心 `include/`+`lib/` 构建分支，并把
  `third_party/mars/include` 追加为后端头路径；nvidia/amd 方言库联编入 libtriton
  （核心硬链接需要），**wheel 只打包 mars**。
- tle 的 lit 测试依赖 triton-opt 等工具（mars 构建不建 bin/），已按工具可用性门控。
- 长构建用 `nohup setsid ... &` detach + 日志轮询；勿用 `pkill -f`（ssh 自身命令行
  会被匹配）。

## 2. 验证（功能测试闭环）

### 2.1 环境

隔离 venv（不动主 venv）；`LD_LIBRARY_PATH` 含 `/opt/hpcc/lib`、
`/opt/hpcc/htgpu_llvm/lib`。GPU 纪律：跑前 `ht-smi` Process 段确认目标卡空闲，
共享机用 flock 排队锁；测毕复核释放。

### 2.2 一键测试

```bash
# 仓库根目录执行；自动 export HPCC_PATH、钉 GPU1、取队列锁
bash mars/tests/run_all.sh

# 期望输出末尾：
#   SUMMARY test_ops 13/13 PASS
#   SUMMARY test_api 16/16 PASS
#   SUMMARY test_backend_guard 9/9 PASS
#   OVERALL: ALL SUITES PASS
```

参数与判读详见 [docs/test-suite-usage.md](docs/test-suite-usage.md)。

### 2.3 覆盖清单

四态清单（支持✅/不支持❌/初判不支持⏳/转支持⬆️）：
`mars/reports/ops-coverage.md`（算子族）、`mars/reports/api-coverage.md`（API 面）。

## 3. 运行（使用 flagtree 写 kernel）

```python
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m)
             + tl.load(y_ptr + offs, mask=m), mask=m)

n = 1 << 20
x = torch.randn(n, device="cuda")
y = torch.randn(n, device="cuda")
o = torch.empty_like(x)
add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
torch.cuda.synchronize()
assert torch.equal(o, x + y)
```

要求：`HPCC_PATH` 在 import torch 前已 export（`knobs.mars` 探测 htcc 路径）；
hpcc target 按 cuda 语义处理（`torch.cuda.*` 可用；`TRITON_DISABLE_CUDA_CAMPAT=1`
可回退严格语义）。

性能基准：`mars/benchmarks/bench_kernels.py`（口径与数据见 [PERF.md](PERF.md)）。

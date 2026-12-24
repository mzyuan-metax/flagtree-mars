# flagtree-mars

[English](README.md)

## 1. 概述

FlagTree 是 fork 自 triton-lang/triton 的多 AI 芯片统一编译器，提供 Triton 风格的
编程接口与多后端编译管线。本仓库是其 Mars HTHPCC（hpcc）源码集成版：保持 FlagTree
编译器核心与接口，以 `USE_HPCC` 守卫三方合并方式集成第一方 `mars` codegen 后端，
完成到 hpcc 工具链（`htcc` 编译器 + MLIR/LLVM）的适配，并已在真实 Mars GPU 上完成
编译与功能验证。

> 上游源：[flagos-ai/FlagTree](https://github.com/flagos-ai/FlagTree)（MIT）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.5.0 | FlagTree 编译器核心 + `mars` codegen 后端三方合并集成；真卡功能套件 42/42；tag `v0.5.0` |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游
> 版本——本 README 全文不出现 SDK 版本号。

## 2. 特性

**支持**：
- FlagTree 编译器核心 + 第一方 `mars` codegen 后端（`FLAGTREE_BACKEND=mars` 插件约定启用）
- 完整 JIT 编译链：ttir → ttgir → MLIR → mlir-opt → LLIR → `htcc` → hcfatbin
- 真卡验证的算子族：elementwise（f32/f16/bf16）、块归约、matmul（fp16/bf16 `tl.dot`）、
  row-wise softmax、atomic-add、`tl.dot` 内 `tl.trans`、数学库映射（`tl.math` builtin +
  libdevice extern）；确定性 kernel 与 torch eager 参考位级一致
- hpcc 运行时驱动（HpccDriver，hc_runtime）；hpcc target 按 cuda 语义处理
  （`TRITON_DISABLE_CUDA_CAMPAT=1` 可回退）
- 公开 API 面：`triton.jit` / autotune / 低层 `triton.compile`（ASTSource + GPUTarget）/
  基准工具（`triton.testing.do_bench`）/ fp8e4nv dtype cast

**不支持 / 已知限制**：
- `tl.trans`/`tl.permute` 独立 store 路径（dot 管线外 ConvertLayout 缺口；dot 内 trans
  正常）——KI-FT-01 跟踪，xfail 用例固化
- hctle/TLE 未移植（设计内裁剪；基础编译路径不依赖）
- pyhtshmem / triton_dist 未集成（设计内裁剪；代码路径为守卫态）
- `fp4_to_fp_scaled` 已并入但未经真卡专项验证（初判，待深挖）
- nvidia/amd 后端联编入 libtriton（方言链接）但 wheel 不打包（mars-only）；
  proton profiler 未构建
- mars 后端静态链入 `libtriton.so`（非独立插件 so 形态，功能等价）

## 3. 功能

- 以 Python 编写 Triton 风格 GPU kernel，经 mars codegen 后端编译到 Mars GPU
- JIT 执行与设备端缓存；多配置 autotune 与配置选择
- 低层编译 API（`ASTSource`/`GPUTarget`）与基准测试工具

**测试覆盖**（项目涉及的类别；不涉及的类别不列行）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 12/15（80%） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 23/27（85.2%） | [api-coverage.md](mars/reports/api-coverage.md) |

> 初判不支持项（算子 1 项 + API 2 项）不计入分母，在清单中单列待深挖；不支持项
> 与具体原因逐条见各清单文件；逐项数据与方法见 [AGENTS.md](AGENTS.md)。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 FlagTree（flagtree-mars），按序执行、
每步报告结果、失败即止：
1. 检测运行环境：GPU 驱动 / HTHPCC SDK 在位检查；
2. 获取源码：git clone https://github.com/mzyuan-metax/flagtree-mars.git；
3. 编译：FLAGTREE_BACKEND=mars + LLVM_SYSPATH，构建 flagtree wheel；
4. 安装：隔离 venv 内 pip install 构建产物；
5. 验证：bash mars/tests/run_all.sh（期望全套件 PASS），再跑最小
   Triton kernel（vector-add）与 torch 参考对拍。
```

## 5. 编译

```bash
export FLAGTREE_BACKEND=mars TRITON_OFFLINE_BUILD=1 LLVM_SYSPATH=$HOME/mars_llvm
mkdir -p third_party/mars/backend/bin
cp -f $LLVM_SYSPATH/bin/mlir-opt third_party/mars/backend/bin/
python -m pip wheel . --no-deps --no-build-isolation -w dist
```

> 详细步骤、环境与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md)；
> 依赖见第 8 节。

## 6. 验证

```bash
bash mars/tests/run_all.sh
# 期望末尾：SUMMARY test_ops 13/13 PASS / SUMMARY test_api 20/20 PASS /
#           SUMMARY test_backend_guard 9/9 PASS / OVERALL: ALL SUITES PASS
```

> 详细验证条件与用法见 [mars/QUICK_START.md](mars/QUICK_START.md) 与
> [mars/docs/test-suite-usage.md](mars/docs/test-suite-usage.md)；逐项清单见
> [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```python
import torch, triton, triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m)
             + tl.load(y_ptr + offs, mask=m), mask=m)

n = 1 << 20
x, y = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
o = torch.empty_like(x)
add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
torch.cuda.synchronize()
assert torch.equal(o, x + y)
```

> `HPCC_PATH` 须在 import torch 前 export。无独立 demo 案例（未建
> `mars/samples/`）；更多用法见 [mars/QUICK_START.md](mars/QUICK_START.md)。
> 性能基线见 [mars/PERF.md](mars/PERF.md)。

## 8. Requirements

**硬件**：Mars GPU。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（最低版本约束；确切构建环境见
[AGENTS.md](AGENTS.md)）；Mars 驱动前置。

**关键依赖**（完整精确版本见依赖文件；安装见 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13.1（mars 栈 hcPyTorch 构建） | kernel 参考实现 + 设备运行时 |
| Python | 3.12 | wheel 构建/测试 venv |
| flagtree | 本仓构建 wheel | 提供含 mars 后端的 `triton` 模块 |

依赖文件：[mars/requirements.txt](mars/requirements.txt)。

## 9. Release 情况

各版本以 tag 发布（当前 `v0.5.0`），预编译 wheel 见附件；见
[Releases](../../releases) 页。许可与引用：见 [LICENSE](LICENSE)（MIT；triton 血统：
Copyright 2018-2020 Philippe Tillet / Copyright 2020-2022 OpenAI；FlagTree 上游
MIT）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.

# flagtree-mars

## 概述

FlagTree 是 fork 自 triton-lang/triton 的多 AI 芯片统一编译器，提供 Triton 风格的
编程接口与多后端编译管线。本仓库是其 Mars HTHPCC（hpcc）源码集成版：保持 FlagTree
编译器核心与接口，以 `USE_HPCC` 守卫三方合并方式集成第一方 `mars` codegen 后端，
完成到 hpcc 工具链（`htcc` 编译器 + MLIR/LLVM）的适配，并已在真实 Mars GPU 上完成
编译与功能验证。

> 上游源：[flagos-ai/FlagTree](https://github.com/flagos-ai/FlagTree)（MIT）。
> **Mars 版本**：`flagtree0.5.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- FlagTree 编译器核心 + 第一方 `mars` codegen 后端（`FLAGTREE_BACKEND=mars` 启用）
- 完整 JIT 编译链：ttir → ttgir → MLIR → mlir-opt → LLIR → `htcc` → hcfatbin
- 真卡验证覆盖的 kernel 面：vector-add（f32/f16/bf16）、sum-reduction、matmul
  （fp16/bf16）、softmax、atomic-add；确定性 kernel 与 torch eager 参考位级一致
- hpcc target 按 cuda 语义处理（`TRITON_DISABLE_CUDA_CAMPAT=1` 可回退）

**不支持 / 已知限制**：
- hctle/TLE 未移植：TLE tile 扩展类 kernel 不在当前支持范围（基础编译路径不依赖）
- pyhtshmem / triton_dist 未集成（dist 相关代码路径为守卫态）
- `fp4_to_fp_scaled` 已并入但未做真卡专项验证
- mars 后端静态链入 `libtriton.so`（非独立插件 so 形态，功能等价）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.5.0 | FlagTree 编译器核心 + mars codegen 后端三方合并集成，真卡 8/8 验证 |

## 编译

前置条件：HPCC SDK、mars_llvm 开发包（LLVM/MLIR，含 `bin/mlir-opt`）、Python venv；
完整环境与依赖见 AGENTS.md。

```bash
export FLAGTREE_BACKEND=mars TRITON_OFFLINE_BUILD=1 LLVM_SYSPATH=$HOME/mars_llvm
mkdir -p third_party/mars/backend/bin
cp -f $LLVM_SYSPATH/bin/mlir-opt third_party/mars/backend/bin/
python -m pip wheel . --no-deps --no-build-isolation -w dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

验证脚本 `flagtree_verify.py` 随仓库外环境提供（运行方式见 [AGENTS.md](AGENTS.md) 真卡验证节）。

测试条件：Mars GPU 真卡；基础验证套件 8/8 通过，确定性 kernel 与参考实现位级一致
（atomic-add 为预期非确定、容差内一致）；逐项测试数据在 AGENTS.md。

## 运行

部署、Demo、模型与算子性能信息见 [AGENTS.md](AGENTS.md)。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT，triton 血统：Copyright 2018-2020 Philippe Tillet /
Copyright 2020-2022 OpenAI；FlagTree 上游 MIT）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
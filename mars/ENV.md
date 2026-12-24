# ENV — 离线真机环境快照

> 真卡机环境口径（不含内网 IP / 凭据——红线 §0.4）。编译复现对照此文件，
> 不必翻 AGENTS.md 长篇构建节。机器为 air-gapped 离线真卡机（无外网、无 docker），
> 依赖全部本地 wheelhouse。

## 硬件

| 项 | 值 |
|---|---|
| GPU | 2× Mars GPU（X 系列；测试用 GPU1，GPU0 可能承载外部服务勿动） |
| CPU / 内存 | 128 核 / 2 TB |
| 磁盘 | /home 分区 ~875 G（余量充足） |

## 软件栈

| 组件 | 版本/路径 |
|---|---|
| HPCC SDK | 3.10.2.6，`/opt/hpcc`（htcc 1.0.0；hc_runtime；htgpu_llvm） |
| htcc | `/opt/hpcc/htgpu_llvm/bin/htcc` |
| mars_llvm 开发包 | `~/mars_llvm`（LLVM/MLIR 22.0.0git；含 libMLIRHPCCDialect.a、libMLIRGPUToHPCCTransforms.a、bin/mlir-opt、lib/cmake/{llvm,mlir,lld}） |
| Python | 3.12.11（隔离 venv，`--system-site-packages`；路径见 AGENTS.md 环境口径） |
| torch | 2.13.1（mars 栈构建，hcPyTorch 路径） |
| triton（flagtree wheel） | flagtree 0.5.0+mars3.10.2.6（提供 `triton` 模块，3.6.0 血统） |
| 构建工具 | cmake 4.5.1、ninja 1.13.2、pybind11 2.13.6（venv 内） |

## 环境变量集合（构建 + 运行）

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=/opt/hpcc/lib:/opt/hpcc/htgpu_llvm/lib:$LD_LIBRARY_PATH
# 构建期：
export TRITON_OFFLINE_BUILD=1
export TRITON_BUILD_PROTON=OFF
export LLVM_SYSPATH=$HOME/mars_llvm
export LLVM_LIBRARY_DIR=$HOME/mars_llvm/lib
export LLVM_INCLUDE_DIRS=$HOME/mars_llvm/include
export FLAGTREE_BACKEND=mars
export FLAGTREE_WHEEL_NAME=flagtree
export FLAGTREE_WHEEL_VERSION=0.5.0+mars3.10.2.6
export MAX_JOBS=16
# 运行期可选：
#   TRITON_DISABLE_CUDA_CAMPAT=1   # hpcc 不按 cuda 语义处理（回退）
#   HCTRITON_LOG_LEVEL=...         # mars 后端 launch trace（默认 ERROR 级静默）
#   TRITON_ENABLE_PERSISTENT_AUTOTUNE_CONFIGS=1 / TRITON_AUTOTUNE_CONFIG_PATH=<dir>
```

## wheelhouse / 产物路径（真机口径；具体落盘路径属环境私有信息，不入仓）

| 路径角色 | 说明 |
|---|---|
| flagtree wheel 产物目录 | 构建输出 `~/flagtree-wheels/`（真机上） |
| 构建源码树 | 真机构建树（含 build/ 中间产物），与仓库工作树分离 |
| 测试 venv | 隔离 venv（`--system-site-packages` 自兄弟 venv 创建——注意 KI-FT-02：兄弟 triton-mars 发行版对其可见，核验打包口径用 dist-local entry_points.txt） |
| GPU 排队锁 | `~/.gpu-test.lock`（flock -w；路径可用 `GPU_LOCK` 覆盖） |

## 依赖安装来源

air-gapped：pip 全离线 `--no-index --find-links <wheelhouse> --no-deps`；
安装脚本 `mars/scripts/install_deps.sh`（离线感知）。

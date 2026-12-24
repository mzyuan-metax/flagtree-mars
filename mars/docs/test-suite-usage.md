# 测试脚本用法（mars/tests/）

> 一键入口：`bash mars/tests/run_all.sh`（Runner 可复现门禁：AGENTS §6 宣称的
> 结论必须能被本 runner 复现；runner 改动后须实跑验证）。

## 组成

| 文件 | 角色 | 条件 |
|---|---|---|
| `run_all.sh` | 一键 runner：HPCC_PATH 自动 export、LD_LIBRARY_PATH 扩展、GPU 排队锁（flock）、逐套件 timeout、汇总退出码 | 一键 |
| `common.py` | 共享 harness：`RESULT <name>: PASS\|FAIL \| <detail>` 行 + `SUMMARY <suite> <pass>/<total> PASS` | — |
| `test_ops.py` | 算子族 13 项：vector-add f32/f16/bf16、relu、sum/max reduction、matmul fp16/bf16、softmax、atomic-add、transpose 缺口跟踪（xfail 语义）、tl.math builtin、libdevice extern | Mars GPU |
| `test_api.py` | 公开 API 面 20 项：版本/libtriton.mars pybind/后端发现/knobs/驱动/target/编译阶段/options/entry point/JIT warmup+运行/target_info/module map/mathlib.bc/logger/autotune/compile ASTSource/do_bench/fp8 cast | Mars GPU（执行项） |
| `test_backend_guard.py` | 插件约定与守卫 9 项：FLAGTREE_BACKEND 约定运行时表现/wheel mars-only/nvidia-amd 边界/USE_HPCC 守卫真双态/CUDA campat 回退开关/dist 守卫/hctle 守卫 | 无 GPU 亦可（子进程导入级） |
| `diag_transpose_gap.py` | KI-FT-01 诊断复现（独立工具，**不在 run_all 内**）：上游规范 kernel + 单 tile + dot 内 trans 三探针 | Mars GPU |

## 运行方式

```bash
# 一键（真机口径：自动锁 GPU 队列、钉 GPU1、HPCC_PATH 自动 export）
bash mars/tests/run_all.sh

# 指定 python / 设备 / 超时 / 锁
PYTHON=$FLAGTREE_VENV/bin/python CUDA_VISIBLE_DEVICES=1 \
SUITE_TIMEOUT=1800 GPU_LOCK_TIMEOUT=7200 bash mars/tests/run_all.sh
```

环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `PYTHON` | 自动探测（`FLAGTREE_VENV` → python3 → python） | 需装有 flagtree wheel 的解释器 |
| `HPCC_PATH` | 未设且 /opt/hpcc 存在时自动 export | `knobs.mars.use_hpcc` 门控依据 |
| `CUDA_VISIBLE_DEVICES` | 1 | 共享 2 卡机默认 GPU1（GPU0 可能承载外部服务） |
| `GPU_LOCK` | `~/.gpu-test.lock` | flock 排队锁路径（目录不存在则跳过锁） |
| `GPU_LOCK_TIMEOUT` | 7200 | flock -w 秒数 |
| `SUITE_TIMEOUT` | 1800 | 单套件 timeout 秒数 |

## 结果判读

- 每用例一行 `RESULT <name>: PASS|FAIL | <detail>`；每套件末 `SUMMARY`；
  runner 末 `OVERALL: ALL SUITES PASS` 或 `FAIL`。
- 退出码：0=全过；1=有用例失败；2=测试内 FATAL（如无 GPU）；3=无 python；
  4=**仓库根自检失败**（`mars/tests` 相对深度与仓库结构不符——防「多写一层 `..`」
  类错误，前例教训）。
- `transpose_store_gap_tracking` 为 **xfail 语义跟踪用例**：KI-FT-01 缺口存在=PASS
  （跟踪态）；缺口消失=FAIL 告警（提示走「转支持」流程：PORT-HISTORY 转支持记录 +
  KNOWN-ISSUES 条目改写 + reports 清单状态流转）。
- 确定性 kernel 判据：与 torch eager 参考位级一致（max|diff|=0 或 rel < 1e-5）；
  atomic-add 为原子加序非确定，宽容差（1e-3）内一致即 PASS。

## 最近一次真卡实跑

2026-12-25，Mars GPU，HPCC SDK 3.10.2.6，flagtree 0.5.0+mars wheel：
`test_ops 13/13 + test_api 20/20 + test_backend_guard 9/9 = 42/42 PASS`，
`OVERALL: ALL SUITES PASS`（原始日志 `mars/reports/realcard-run-2026-12-25.log`）。

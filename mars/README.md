# mars/ — 移植扩展目录总说明

> 本目录集中存放 FlagTree mars (Mars HTHPCC/hpcc) 后端移植的**全部项目新增文件**；
> 上游源码树保持原始结构不重组（`mars-hpcc-github` §6A）。

## 子目录与文件职责

| 路径 | 职责 |
|---|---|
| `README.md` | 本文件：目录总说明 |
| `README.orig.md` | 上游基线 README 备份（原样保留） |
| `QUICK_START.md` | 详细编译/验证/运行步骤（根 README 三节只留代码块） |
| `ENV.md` | 离线真机环境快照（SDK/工具链/环境变量/wheelhouse 口径） |
| `PERF.md` | 性能基准与优化台账（SDK 库同口径基线 + 优化空间评估） |
| `PROMPT.md` | 完整提示词（根 README「提示词」节入口；结构化文档，不命名"技能"） |
| `requirements.txt` | Python 依赖单一事实源（精确版本） |
| `benchmarks/` | 性能基准脚本 + 原始结果数据 |
| `docs/` | 项目文档：PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK / 测试脚本用法 / 索引 |
| `reports/` | 测试报告与覆盖率清单（四态：ops-coverage / api-coverage + 真卡实跑日志） |
| `tests/` | 功能测试代码（一键 `run_all.sh`，可复现；Runner 可复现门禁） |
| `scripts/` | 依赖安装等脚本（`install_deps.sh` 离线感知） |

本移植无推理模型案例与独立算子库明细目录需求：kernel 验证在 `tests/`（算子族
对拍）与 `reports/`（清单）承载；无 demo 案例则不建 `samples/`（§6A.10 取舍）。

## 与根目录 README / AGENTS.md 的分工

- 根 `README.md`（英文）/ `README_CN.md`（中文）：十节门面——能力、覆盖率结论、
  入口命令代码块；**不含**过程细节与审计记录。
- `AGENTS.md`：约束、条件、过程描述、集成设计、已知限制、验证状态与测试覆盖明细、
  审计记录（仓内 mars 版本标识/SDK 版本号的唯一载体）。
- 本目录：可复现资产（测试/基准/脚本）+ 逐项清单与历史台账（docs/reports）。

## 维护技能（本地技能名，不随仓推送）

- `mars-hpcc-github`：目录/文档/测试报告/发布规范总维护
- `mars-hpcc-offline-build`：离线真卡编译验证底座
- `mars-hpcc-flagtree`：本项目专属约定（插件形态/联编/守卫/对齐证据）
- `mars-hpcc-triton` / `mars-hpcc-dev-frameworks`：mars 后端来源与 hcTriton 使用侧知识
- `mars-hpcc-audit`：红线审计门禁

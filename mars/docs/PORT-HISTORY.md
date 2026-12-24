# PORT-HISTORY — 版本移植记录

> 表格化逐版本记录移植历史；「转支持记录」表与 `mars/reports/` 四态清单、
> `mars/docs/KNOWN-ISSUES.md` 互链。

## 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-18/19 | FlagTree 0.5.0（commit 2c9a448f，triton 3.6.0 血统） | HPCC SDK 3.10.2.6 | third_party/mars 插件（triton-mars 线三方合并）；USE_HPCC 守卫 7 文件手工合并；python 层 7 处补丁；setup.py mars 后端发现 + nvidia/amd 联编 mars-only 打包 | —（首版以功能打通为目标） | 8/8 kernel 用例 PASS（vector-add f32/f16/bf16、sum、matmul f16/bf16、softmax、atomic-add；确定性 kernel 与 torch eager 位级一致，与厂商 wheel 同机对照一致） | main / tag v0.5.0 |
| 2026-12-25 | 同上（基线不变） | 同上 | 功能测试闭环：`mars/tests/` 三套件 42 项（算子 13 / API 20 / 插件约定与守卫 9）；发现并定界 KI-FT-01（tl.trans 独立 store 缺口，双安装交叉实证为后端血统级）；PERF 基准 vs torch/hcBLAS 同口径 | PERF 台账建立（`mars/PERF.md` + `mars/benchmarks/`） | 42/42 PASS（run_all.sh 一键复现）；transpose 缺口以 xfail 跟踪用例固化 | main（增量提交） |

## 转支持记录

> 机制见 `mars-hpcc-github` §5A：初判不支持 → 深度调研/适配 → 转支持。
> 表头：项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交。

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （暂无） | — | — | — | — | — | — |

当前「初判不支持（待深挖）」候选：KI-FT-01（tl.trans 独立 store）、
KI-FT-03（fp4_to_fp_scaled 未专项验证，⏳ 状态）。转支持时在此登记并同步
`mars/reports/` 清单状态流转与 `KNOWN-ISSUES.md` 条目改写。

## 反哺去向

> 三类反哺记录（`mars-hpcc-github` §0.10）：类别 ①②③ / 目标技能 / 经验摘要 / 日期。

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-25 | ① 项目技能 | `mars-hpcc-flagtree` | 功能测试闭环口径（mars/tests 三套件 42 项）；KI-FT-01 trans-store 缺口定界方法（上游规范 kernel + 双安装交叉 + dot 操作数路径对照）；entry point 系统站点包泄漏定性口径（dist-local entry_points.txt）；wheel mars-only 打包核验方法；技能稿 `skill-update-SKILL.md` 双写待 lead 执行 |
| 2026-12-25 | ② 平台技能 | `mars-hpcc-triton` / `mars-hpcc-dev-frameworks` | hcTriton/mars codegen 血统在 tl.trans 独立 store 路径的缺口（ConvertLayout dot 管线外重排缺失方向）——跨 triton-mars/flagtree-mars 两项目复现，达 ≥2 项目晋升条件，候选写入平台技能「待验证/已知缺口」 |
| 2026-12-25 | ③ 项目规范技能 | `mars-hpcc-github` | 能力缺口的 xfail 跟踪用例范式（缺口存在=PASS 跟踪、缺口消失=FAIL 告警走转支持）作为四态机制的 runner 落地形态；建议总规范收录（待用户审批，§0.11 审批闸） |
| 2026-12-25 | ② 平台技能 | `mars-hpcc-offline-build` / `mars-hpcc-github` §9 | 浅克隆仓库 tag 卫生教训：规范化重写后本地 tag 可能仍指旧提交——force-push tag 前必须先 `git rev-parse <tag>^{commit}` 与远端 `ls-remote` 比对 SHA（本次 Gitee tag 误推旧提交后即时回正）；§9.12 的浅克隆变体 |

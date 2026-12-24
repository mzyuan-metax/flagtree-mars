# UPSTREAM-TRACK — 上游同步追踪

> 记录官方上游（flagos-ai/FlagTree）main / tag 的新版本追踪：
> 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支。
> 服务 main 跟官方 main 的长期迭代，以及版本分支的 tag 移植决策
> （tag 分支不自动移植——未指明目标 tag 时须先询问，见 mars-hpcc-github §1A）。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-18 | tag 0.5.0（commit 2c9a448f，triton 3.6.0 血统） | 首次移植基线：三方合并并入 mars 后端；上游树结构原样保留（test/、unittest/、third_party/nvidia·amd·tle·f2reduce·proton 均在上游基线内） | 8/8 kernel 真卡 PASS；wheel METADATA/entry_points 与厂商发布线逐项一致 | main / tag v0.5.0 |
| 2026-12-25 | 同上（未引入新上游版本） | 功能测试闭环 + 文档扩展（mars/ 目录），无上游内容变更 | 42/42 PASS | main（增量提交） |

## 追踪说明

- 上游 FlagTree 为多芯片统一编译器（triton 血统 + FlagTree hint 管理 + TLE 等扩展），
  新版本同步时重点核对：`TritonOps.td`/`TritonGPUOps.td` 参数序变化（LoadOp 等
  flagtree_hints 交汇点）、core 与 mars 双侧修改文件清单是否增长、
  python 层补丁文件（knobs/core/driver/compiler/semantic/target_info）上游是否变更。
- 上游 tag 移植决策：需要新 tag 分支时列出候选 tag 并询问，不自行挑选。

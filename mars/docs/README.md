# docs/ — 项目文档索引

> 移植项目详细文档统一存此（`mars-hpcc-github` §6A.11）。与 `mars/reports/` 分工：
> reports 放覆盖率摘要与总结，docs 放逐项明细、历史记录与问题台账。

| 文档 | 内容 |
|---|---|
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（表格化）+ 转支持记录表 + 反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（现象→根因→规避→影响版本→状态），含 KI-FT-01..06 |
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游 FlagTree 0.5.0 的差异清单（插件/构建/守卫/补丁/更名） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游 main/tag 同步追踪与 tag 移植决策记录 |
| [test-suite-usage.md](test-suite-usage.md) | `mars/tests/` 测试脚本用法与结果判读 |

## 逐项支持/不支持清单落点

- 算子族覆盖（mars 后端 kernel 面）：`mars/reports/ops-coverage.md`（四态清单）
- 公开 API 面：`mars/reports/api-coverage.md`（四态清单）
- 能力缺口的设计内裁剪（hctle/TLE、triton_dist）：KNOWN-ISSUES KI-FT-04/05 +
  reports 不支持清单（原因具体）

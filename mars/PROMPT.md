# PROMPT — 完整提示词（flagtree-mars 移植与维护）

> 根目录 README「提示词」节为精简可复制版；本文件是完整版与约束。
> 结构化任务文档（不命名"技能"）。适用对象：AI agent 或开发者执行本仓
> 移植迭代、功能测试、性能优化、发布。

## 角色与目标

你负责 `mzyuan-metax/flagtree-mars`（FlagTree 0.5.0 基线 + mars codegen 后端 →
Mars HTHPCC）的维护迭代。目标栈口径统一 **hpcc / mars / ht**；GPU 一律泛称
**Mars GPU**（型号不入仓）。

## 会话启动门禁（动手前）

1. 加载技能：`mars-hpcc-github`（总规范）+ `mars-hpcc-offline-build`（离线编译）
   + `mars-hpcc-audit`（审计）+ `mars-hpcc-flagtree`（项目专属）+
   `mars-hpcc-triton` / `mars-hpcc-dev-frameworks`（平台底座，按涉及面）。
2. 读项目技能与所载平台技能的「待验证 / 已知缺口」节，纳入工作计划。
3. `git status` 干净；与远端一致（远端被规范化重写时先对齐再增量）。

## 红线（一切推送内容）

- 禁厂商标识（子串级、大小写不敏感）；禁 X 系 GPU 型号（全树）；
  README 禁 SDK 版本号与 mars 版本标识（AGENTS.md/mars/ 可含）；
  commit/release notes 正文禁版本号；零 CI（`.github/` 不入仓）；
  零运维信息（IP/密码/内网路径/凭据——含真机用户目录路径）。
- 推送前 `audit.sh` 全树 + `--text` 门禁；审计记录只入 AGENTS.md「审计记录」
  小节或 ledger，**不入 README**。

## 任务类型与流程

### A. 功能测试（项目有什么测什么）

- 覆盖类别按实际 API 面定：本项目 = **算子**（mars 后端 kernel：经 triton-mars
  血统编译链执行，vs torch eager 对拍）+ **函数 API**（triton/flagtree 公开面：
  入口/后端选择/插件约定/守卫行为）。无 CLI/服务/Web 面则不测其余三类。
- 必验面：`FLAGTREE_BACKEND=mars` 插件加载路径（运行时表现）、USE_HPCC 守卫
  行为（knobs.mars.use_hpcc 随 HPCC_PATH 双态）、mars kernel 编译→执行 vs
  torch 参考、上游测试套件可跑面（lit/gtest 树在 mars 构建不建，如实记录）。
- 测试代码入 `mars/tests/`：一键 `run_all.sh`、条件注释、HPCC_PATH 自动 export、
  仓库根相对路径自检（rc=4 防深度错误）。
- **Runner 可复现门禁**：runner 写完/改动后必须实跑一遍；宣称与实跑一致。

### B. 四态清单

- 支持✅ / 不支持❌（原因具体）/ 初判不支持⏳（登记 KNOWN-ISSUES 待深挖）/
  转支持⬆️（PORT-HISTORY 转支持记录表）。
- 覆盖率 =（支持+转支持）/（支持+转支持+不支持）；初判不计分母。
- 落点：`mars/reports/ops-coverage.md`、`mars/reports/api-coverage.md`。

### C. 性能（基线不是上限）

- 第一基线 = SDK 自带库同口径（torch 设备侧 = hcBLAS/hcPyTorch 路径）；
  无对照记绝对值+条件；原始数据入 `mars/benchmarks/`；优化空间评估写明。

### D. 真机纪律

- 编译运行一律真机（air-gapped）；本地只做编辑/git/文档。
- GPU：测前 ht-smi 查空闲；排队锁 flock -w；钉卡；测毕复核释放。
- 禁 `pkill -f`（ssh 自匹配陷阱）——精确 PID。
- 长任务 `nohup setsid ... &` detach + 轮询；ssh 命令短小；
  编译 `taskset -c 0-7 nice -n 10`（重编译可放宽 -j）。
- HPCC_PATH 先于 import torch。

### E. 发布与回写

- Conventional Commits（无版本号）；audit.sh 门禁；GitHub main + Gitee 镜像
  （Gitee SSH 用 `GIT_SSH_COMMAND="ssh -F /dev/null"`；失败走 HTTPS）；
  Projects 三 issue 回写（版本状态/已知问题/待执行计划）。
- 三类反哺：① 项目技能稿 → `skill-update-SKILL.md`（双写由 lead 执行）；
  ② 平台经验 → 目标平台技能；③ 总规范建议只记录。PORT-HISTORY 记反哺去向。

## 验证口径速查

```bash
# 功能测试一键
bash mars/tests/run_all.sh          # 期望 42/42（13+20+9）+ OVERALL: ALL SUITES PASS
# 性能基准
HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/bench_kernels.py 3
# 诊断（KI-FT-01）
python mars/tests/diag_transpose_gap.py
```

## 已知限制速查（详见 mars/docs/KNOWN-ISSUES.md）

- KI-FT-01 ❌ tl.trans 独立 store 缺口（dot 内 trans 正常；xfail 跟踪用例固化）
- KI-FT-03 ⏳ fp4_to_fp_scaled 未专项验证
- KI-FT-04 ❌ hctle/TLE 未移植（设计内）
- KI-FT-05 ❌ pyhtshmem/triton_dist 未集成（设计内）
- KI-FT-06 已规避 ext_hpcc_mathlib.bc 复用 triton-mars 线产物（符号集一致）

---
name: agent-a-a2-operational-knowledge-20261224
description: Agent A APPS-Plus — A0 轨迹证据流审计 + A2 操作保真知识选择算法 (A0fix 对照), main_v1 运行中
metadata:
  type: project
---

# Agent A — A2 操作保真知识选择（2026-12-24）

## 从 A0 轨迹查到的"知识在哪一步消失"

脚本：`scripts/stage5_agent_a/evidence_flow_audit.py` → `outputs/stage5_agent_a/evidence_flow_audit.{md,json}`
（读 `outputs/stage5_formal_20261219/A0/journal.sqlite` + `rounds.json`，0 API）。

1. **蒸馏产出很具体**：140 次 distill → 420 条 `[G#]`（378 个不同标题），R1 110 / R2 82 个 distinct 反引号代码级字面量。
2. **merge 抽象掉**：A0 的 `CROSS_PROBLEM_MERGE_TEMPLATE`（"Reject problem-specific"）把 210 条候选压成 12 条，只剩 7 个代码级字面量；
   `compose` 全文合成后，12 条池条目在最终技能中的 bigram 覆盖率 0.05–0.29，`title_in_skill` 几乎全 False。
3. **merge 截断 + 坍缩**：base merge cap 2000 → finish=length（无 `</Experiences>`），F4 重试 cap 4000 才 stop；
   两轮 `#c2` 输出**逐字节相同**（不同输入！）→ R2 的 210 条新蒸馏被完全压平。pool R1 == R2（15585 字符）。
4. **对照**：A0 最终技能 3526 字符、8 节、无算法捷径 → SkillOpt 17598 字符 / 20 个算法小节。
5. **巨大缺口**：Test 260 道 `class Solution` 题四臂 257/260 全败；Train 失败池 326 中 68 道为 cls 题（stdin 外壳下契约不匹配）。
   非 cls 题 SkillOpt − S0 = +11.18pp。

## A2 算法（`scripts/stage5_a2_run.py`）

继承 A0 全部机制（G=4、每槽温度、per-qid distill、轮级 merge、全文合成、gate net 接受、跨轮 pool 传递、父链检查）。
**唯一改动：知识选择 = operation 记录**（`{when, do, example, avoid}` JSON；保留算法/数据结构/题型/伪代码；允许窄 scope；不被"泛化过滤"丢弃）。
开关：`--distill {operational,a0fix,legacy}`、`--merge {operational,a0fix,legacy}`、`--compose {operational,legacy-v2}`、`--pool-max`、`--workers`。
对照 A0fix = A0 旧 `<Experiences>` 模板 + 共同修复（distill 不截 1500 字/带程序代码/reason、merge cap 8192 + CROSS 模板）。

离线验收：`scripts/stage5_agent_a/test_a2_offline.py`（operational/legacy 一轮、两轮父链、并发、pool JSON 往返）全过。
真实 smoke：`outputs/stage5_a2_smoke_v1`（+ `smoke_v2` 并发）；`outputs/stage5_a2_smoke_v1/A2/rounds.json`。

## 主实验 main_v1（运行中）

- `outputs/stage5_a2_main_v1/A2/` — operational distill/merge/compose, pool-max **12** (= A0fix, 对齐), 2 轮 × 70 × g=4, gate 337, workers 8
- `outputs/stage5_a2_main_v1/A0fix/` — a0fix distill/merge, legacy-v2 compose, pool-max 12, 同上
- 日志 `outputs/stage5_a2_main_v1_{A2,A0fix}.log`
- 归档：`outputs/stage5_a2_main_v1_aborted_A0fix_legacy_merge/`（merge 参数错，8 条 accept_infra）；
  `outputs/stage5_a2_main_v1_aborted_pool24_A2/`（pool 24→12 对齐，8 条 accept_infra）
- 最终启动：13:00 左右两臂（A2 pool 12、A0fix a0fix 模板，各 8 并发）；训练顺序与 A0 相同（`training_order(fail_pool,2,70)` 完全一致）
- 12:53 时 A2 44/70、A0fix 43/70（r1 进行中），运行正常，无 infra
- 下一步：完成后 Mini559（dev）评估 A2/A0fix（复用 S0/A0/SkillOpt 基线），胜者 Mini241 verify；
  与历史 A0 / SkillOpt 比较；若未超 SkillOpt，继续调 pool 容量 / 轮数 / distill 目标（开关已备）。

相关：[[appsplus-stage5-test-results-20261224]]、[[stage5-mini-benchmark-20261223]]

## main_v1 第 1 轮结果（2026-12-24 15:28）

| 臂 | accepted | net | rescue | regress | committed | pool |
|---|---|---|---|---|---|---|
| A0（历史，对照） | False | −1 | 35 | 36 | S0 (607686) | 12 条 legacy |
| **A2** | True | **+2** | 40 | 38 | 63a0604e | 12 条 operation（含最小割/补图/二分图/排序数组 trick 等） |
| **A0fix** | True | **+16** | 46 | 30 | dafd3d69779d | 12 条 legacy `<Experiences>`（16495 字符） |

A0fix r1 显著优于历史 A0 r1（net −1）→ 共同修复（完整文本+程序代码+reason+cap8192）本身带来增益。
A2 的 pool 更像 SkillOpt 的算法捷径（12 条具体操作），gate net 暂时低于 A0fix。
r2 进行中；最终比较看 r2 后 gate net + Mini559。

## main_v1 第 2 轮结果与最终技能（2026-12-24 18:26）

| 臂 | R1 net | R2 net | R2 accepted | 最终 committed | 最终技能长度 |
|---|---|---|---|---|---|
| A0fix | +16 (46/30) | +5 (39/34) | False | dafd3d69779d | 3555 |
| A2 | +2 (40/38) | +4 (36/32) | True | a44edc132ffc | 14461 |
| A0 历史 | −1 | +21 | True | 399d041c7d33 | 3526 |
| SkillOpt | — | — | — | — | 17598 |

- A0fix r2 未接受 → 停在 r1；A2 连续两轮正向（+2→+4），最终 14461 字符，含 10 条具体算法操作（最小割/二分图/补码图/lazy deletion/排序数组 trick）。
- Mini559 (dev) 评估启动：A0fix `outputs/stage5_a2_main_v1/mini_eval/A0fix_dev`（PID 33266），A2 `.../A2_dev`（PID 45715，由 wait_then_mini watcher 的 after_main_v1 自动启动）。基线：S0 325, A0 329, SkillOpt 388。
- 导出技能：`outputs/stage5_a2_main_v1/skills/{A2,A0fix}_final.md`。
- 跟踪报告：`outputs/stage5_agent_a/PROGRESS_TRACKING_20261224.md`。
- 用户点名的 `docs/progress_reports/2026-12-24/Agent-A_APPS-Plus_复核与跟踪.md` 本地不存在（全盘搜索未找到）；只有 `docs/进展汇报_2026-12-24.md`（全局汇报，含 A2 main_v1 进度）。

## Mini559 (dev) 最终结果（2026-12-24 19:15）

| 方法 | Mini559 | 率 |
|---|---:|---:|
| SkillOpt（历史） | 388/559 | 69.41% |
| **A0fix** | **347/559** | **62.08%** |
| A0（历史） | 329/559 | 58.86% |
| S0 | 325/559 | 58.14% |
| **A2** | **306/559** | **54.74%** |

- **A0fix − S0 = +3.94pp (p=.033) 显著**；A0fix − A0 = +3.22pp (p=.11)；A0fix − SkillOpt = −7.33pp。
- **A2 − A0fix = −7.33pp (p=1.25e-4) 显著负**；A2 − S0 = −3.40pp (p=.073)；A2 − A0 = −4.11pp (p=.022)。
- 分层：A2 两层都差（S0-pass 保持 265 vs A0fix 287；S0-fail 救回 41 vs 60）。A0fix 两层都略好。
- **结论：操作保真知识选择（A2）假设不成立 → 止损，不进 Mini241。以 A0fix（共同修复）为新基线。**
- 报告：`outputs/stage5_agent_a/REPORT.md`；跟踪：`.../PROGRESS_TRACKING_20261224.md`。
- 用户提到的 `docs/progress_reports/2026-12-24/Agent-A_APPS-Plus_复核与跟踪.md` 本地不存在。

## 2026-12-25 复核 + A0fix-Extended R3（resume 续跑）

- P0-1: `outputs/stage5_agent_a/gate_audit.md`（Gate 337, S0 hard 207/130 参照；A0fix R2 拒因 5<16；A2 R2 接受因 4>2）。
- P0-2: `resume_state_audit.md`（从 main_v1/A0fix journal 重建 R2 结束态：incumbent dafd3d69779d、pool sha 2b22ce9089c5、best 16；R2 被拒的 pool 仍传入 R3）。
- 新增 `--resume-from` 到 `scripts/stage5_a2_run.py`（离线测试通过：R3 从 incumbent/pool/best 续）。
- **A0fix-Extended R3（12:37）：accepted, net 23 (rescue 45/regress 22), committed 66cf45fa4042, 4514 chars** —— 超过 R1 的 16。
  - R3 pool 与 R2 pool 99.5% 相同（同 13 titles，0 增 0 删）；但 R3 compose（全文重写）纳入 R2 pool 的新增内容（class-method 接口优先、Graph&Spatial Model、Multi-Objective tuple compare），太史了 R1 的 3555→4514。
  - 发现：a0fix merge 无程序截断，R2/R3 池是 13 条（prompt 说 12）。
- R4 运行中（12:38 起）。watcher `wait_ext_and_eval.py` 会在 R4 commit 后导出 final + Mini559。

## A0fix-Extended 完成（12-25 14:54）

| 轮 | net (救回/回退) | accepted | committed | 技能长度 | pool titles |
|---|---:|---|---|---:|---:|
| R1 | +16 (46/30) | ✅ | dafd3d69779d | 3555 | 12 |
| R2 | +5 (39/34) | ❌ | dafd3d69779d | 4522 | 13（3增2删） |
| R3 | **+23 (45/22)** | ✅ | **66cf45fa4042** | 4514 | 13（0/0，与R2 99.5%） |
| R4 | +19 (50/31) | ❌ | 66cf45fa4042 | 4518 | 13（0/0） |

- 最终技能 = R3 技能 `66cf45fa4042`（4514 字符，文件 sha 04a1abd17aa4）。
- R3 增益来自全文重写把 R2 池的新内容（class-method 接口优先/Graph/Spatial/Multi-Objective）写入；R4 同池同 13 条 → 池饱和。
- 同池不同 compose 的 net 方差 ~±9（16/5/23/19）→ gate 337 噪声大。
- Mini559 评估 A0fix_ext_dev 进行中（14:56 起，30-40 min）→ `outputs/stage5_a2_ext_v1/mini_eval/A0fix_ext_dev/result.json`。

## A0fix-Extended 最终：Mini559 344/559（12-25 15:48）

- 最终技能 (R3, 66cf45fa4042, 4514 字符) Mini559 = 344/559 (61.54%)，与 A0fix R1 (347, 62.08%) 无差异 (−0.54pp, p=.84)；vs S0 +3.40pp (p=.084)；vs SkillOpt −7.87pp。
- R4 net 19 < best 23 → 拒绝。四轮 gate: 16, 5(拒), 23(接), 19(拒)。
- 池 R1 后饱和（R3/R4 0 增 0 删）；同池重写 net 方差 16/5/23/19 → gate 噪声。
- 最终报告：`outputs/stage5_agent_a/FINAL_REPORT_20261225.md`（A–E 结构），`sustained_learning_diagnosis.md`、`skillopt_evolution_analysis.md`、`knowledge_evolution_analysis.md`、`gate_audit.md`、`resume_state_audit.md`、`paired_threeway.csv`。

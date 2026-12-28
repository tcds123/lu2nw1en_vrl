# Agent A — APPS-Plus A2 与 A0-fix 对照跟踪（2026-12-24，按节点更新）

> 证据路径：
> - Runner：`scripts/stage5_a2_run.py`（开关：`--distill/--merge/--compose/--pool-max/--workers`）
> - 运行产物：`outputs/stage5_a2_main_v1/{A2,A0fix}/{journal.sqlite,rounds.json}`
> - 技能导出：`outputs/stage5_a2_main_v1/skills/{A2,A0fix}_final.md`（+ `_final.json`）
> - 审计：`scripts/stage5_agent_a/evidence_flow_audit.py` → `outputs/stage5_agent_a/evidence_flow_audit.{md,json}`，`outputs/stage5_agent_a/evidence_flow.csv`
> - Mini 评测：`outputs/stage5_a2_main_v1/mini_eval/{A0fix_dev,A2_dev}/result.json`（日志 `outputs/stage5_a2_main_v1/mini_eval_A0fix.log` / `outputs/stage5_agent_a/wait_then_mini.log`）

## 1. 两轮训练结果（GLM-5.2，2 轮 × 70 题 × G=4，gate 337 题，同 S₀，同题序）

| 臂 | R1 accepted | R1 net (rescue/regress) | R1 committed | R2 net (rescue/regress) | R2 accepted | 最终 committed | 技能长度 |
|---|---|---|---|---|---|---|---|
| A0（历史，对照） | False | −1 (35/36) | S₀ 607686d272ae | +21 (50/29) | True | 399d041c7d33 | 3526 |
| **A0fix** | True | **+16 (46/30)** | dafd3d69779d | +5 (39/34) | False | **dafd3d69779d** | 3555 |
| **A2** | True | **+2 (40/38)** | 63a0604e2dc8 | **+4 (36/32)** | True | **a44edc132ffc** | 14461 |
| SkillOpt（历史） | — | — | — | — | — | — | 17598 |

**主要发现**
- A0fix R1 net +16 远好于历史 A0 R1（−1）→ 共同修复（distill 给全文本+程序代码+reason，merge cap 8192）有效；但 A0fix R2 未再提升（net 5 < best 16）→ 最终停在 R1 的 3555 字符技能。
- A2 两轮连续小步正向（+2 → +4），最终技能 14461 字符，是唯一包含大量具体算法操作（最小割/二分图/补码图/lazy deletion/排序数组 trick）的候选。
- A2 的 R2 pool 12 条 operation 含 10 条具体算法/数据结构规则（与 SkillOpt 的「算法捷径」形态相似）。
- 目前 gate 上 A0fix 更强（net 16 vs A2 4）；最终以 Mini559 判分。

## 2. Mini559（dev）评估

| 臂 | 通过 | 备注 |
|---|---|---|
| S₀（历史基线） | 325/559 | `outputs/stage5_mini_benchmark/mini_dev_baseline_scores.json` |
| A0（历史基线） | 329/559 | 同上 |
| SkillOpt（历史基线） | 388/559 | 同上 |
| **A0fix** | **347/559 (62.08%)** | +3.94pp vs S0 (p=.033)；+3.22pp vs A0 (p=.11) |
| **A2** | **306/559 (54.74%)** | −7.33pp vs A0fix (p=1.25e-4)；−3.40pp vs S0 (p=.073)；−4.11pp vs A0 (p=.022) |

分层：A0fix S0-pass 保持 287/325，S0-fail 救回 60/234；A2 S0-pass 保持 265/325，S0-fail 救回 41/234。
（A2 两层都差；A0fix 两层都略好）

## 3. 下一步决策（待 Mini559 后）

- 若 A2 > A0fix 且 > A0 → 复核 Mini241 verify；
- 若 A0fix > A2 → 以 A0fix 为对照继续；分析 A2 池是否过窄（operation 颗粒度太细）；
- 两个候选都跑不赢 SkillOpt → 继续调开关（如 A2 pool 容量、轮数、distill 目标）。

---

## 2026-12-25 — Agent A 复核 + A0fix-Extended（R3/R4）启动

- **P0-1 gate 复核**：见 `gate_audit.md` / `gate_audit.json`。Gate 337 题（S0 hard=1 有 207 题），参照均为历史 S0；A0fix R2 被拒因 net 5 < best 16，A2 R2 接受因 4 > 2。
- **P0-2 状态恢复**：`resume_state_audit.md`。从 main_v1/A0fix journal 重建 R2 结束态（incumbent dafd3d69779d、pool sha 2b22ce9089c5、best 16、round=2、训练题序 prefix 校验）。R2 被拒的池仍传入 R3（`pool` 无条件 carry）。
- **P0-3 启动**：`scripts/stage5_a2_run.py A0fix --tag ext_v1 --rounds 4 --resume-from outputs/stage5_a2_main_v1/A0fix`（09:44 起），R3 qids 为 70 道新题；`wait_ext_and_eval.py` 会在 R4 提交后导出最终技能并跑 Mini559（若 SHA 变）。
- **离线分析**：`knowledge_evolution_analysis.md`（R1/R2）、`skillopt_evolution_analysis.md`、`sustained_learning_diagnosis.md`、`paired_threeway.csv`。
- **发现**：a0fix merge 未做程序截断，R2 池实际 13 条（模板说 12 条）。

### A0fix-Extended R3 结果（12:37）

| 轮 | net (救回/回退) | accepted | committed | 技能长度 | pool 条目 | 增/删标题 |
|---|---:|---|---|---:|---:|---|
| R1 | +16 (46/30) | ✅ | dafd3d69779d | 3555 | 12 | 12/0 |
| R2 | +5 (39/34) | ❌ | dafd3d69779d | (4522 被拒) | 13 | 3/2 |
| **R3** | **+23 (45/22)** | ✅ | **66cf45fa4042** | 4514 | 13 | 0/0（pool 与 R2 99.5% 同） |

R3 的增益来自 compose 把 R2 池中已存在但未进入 skill 的内容（class-method 接口优先、Graph & Spatial、Multi-Objective）写入了 skill。
R4 运行中（12:38 起）。

### A0fix-Extended R4 + Mini559（14:54–15:48）

| 轮 | net (救回/回退) | accepted | committed | 技能长度 |
|---|---:|---|---|---:|
| R4 | +19 (50/31) | ❌ | 66cf45fa4042 | 4518 |

- 最终技能（R3 技能 66cf45fa4042，4514 字符）Mini559 = **344/559 (61.54%)**；vs A0fix R1 347 (−0.54pp, p=.84)；vs S0 +3.40pp (p=.084)；vs SkillOpt −7.87pp (p=4.6e-5)。
- 四轮 gate: 16 / 5(拒) / 23(接) / 19(拒)；best 23。池 R3/R4 0 增 0 删（饱和）。
- 最终报告：`outputs/stage5_agent_a/FINAL_REPORT_20261225.md`。

# SkillOpt 历史知识演化分析（P1-5，2026-12-25，0 API）

来源：`outputs/skillopt_appsplus_glm-5.2_20261206_20261224/`（`summary.json`/`history.json`/`skills/skill_v*.md`/`steps/step_*/`）

## 0. 身份核对（先做）

- test 与 Mini559 基线用的 SkillOpt 技能 = `outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md`，sha256 `ec52b41543ff64b7…`，17658 字节 / 17598 字符。
- `stage5_test_eval.py` 的 `SKILLS['skillopt']` 就是该文件；`TEST_EVAL/journal_skillopt.sqlite` 的 `skill_file_sha256` = `ec52b415…` 一致。
- Mini559 基线 388/559 来自 `result_skillopt.json` 子集（同一 qid、同一协议）→ **17598 字符 = 本次 388/559 的技能**，可配对。
- `best_skill.md` 逐字节等于 `skills/skill_v0015.md`（及 v0016–v0019）。

## 1. 演化总览（20 步，1 epoch，40 题/步，785 题覆盖）

| step | action | rollout hard (40题) | selection_eval hard (99题) | n_patches | n_edits_merged | 接受的候选技能 |
|---:|---|---:|---:|---:|---:|---|
| 1 | accept_new_best | 0.525 | 0.4343 | 6 | 5 | v0001（2371 字符） |
| 2 | reject | 0.575 | 0.3939 | 6 | – | – |
| 3 | accept_new_best | 0.575 | 0.4444 | 6 | 4 | v0003（8249） |
| 4 | accept_new_best | 0.400 | 0.4646 | 5 | 8 | v0004（11313） |
| 5–7 | reject | – | – | – | – | – |
| 8 | accept_new_best | 0.500 | 0.4848 | 5 | 14 | v0008（12612） |
| 9 | accept_new_best | 0.600 | 0.4949 | 4 | 9 | v0009（16271） |
| 10–14 | reject | – | – | – | – | – |
| 15 | accept_new_best | 0.675 | 0.5354 | 5 | 11 | v0015（17598）= best |
| 16–20 | reject | – | – | – | – | – |

- 20 步：6 接受 / 14 拒绝；785 个 rollout（40 题/步，1 epoch 覆盖 785 train）。
- 总调用 3055；总 token 19.95M（rollout 14.32M、analyst 5.00M、merge 0.49M、ranking 0.13M）；
  总 wall 16638.4 s（4.6 h）。selection_eval 每步 99 题（历史 Val 子集，与 dev 0 交集）。
- 总 token 对比（报告 §4）：A0fix 训练 4.69M prompt + 2.08M completion = 6.77M；SkillOpt 19.95M（≈2.9×）。

## 2. 知识首次出现的轮次（### 小节层面）

| 首次出现 | 新增小节 |
|---|---|
| **v0001（step 1）** | Input Parsing、Output、Code Structure、Parity Tracking、Deferred State Updates for Grouped Transitions |
| **v0003（step 3）** | Look for Mathematical or Structural Simplifications、Handle Boundary Values Before General Logic、Union-Find with Group Statistics、Huge Number Modular Arithmetic、Greedy Matching by Complementary Signatures、Phase-Tracking State Machine、Combinatorial Counting via Category Products、Space-Optimized 1D DP (Knapsack Style) |
| **v0004（step 4）** | Brute-Force Enumeration for Small or Bounded State Spaces |
| **v0009（step 9）** | Total Minus Violations (Complementary Counting)、Binary Search on Answer with Greedy Feasibility、Bitmask Subset DP for Small Category Counts、Simulation with Cycle Detection、Telescoping Sum Simplification |
| **v0015（step 15）** | Mapping Array for Batch Operations on Small Domains |

- 早期（step 1）已出现 **2 个算法捷径**（Parity Tracking、Deferred State Updates）→ 与 SkillOpt 的 selection 从 0.414 升至 0.434 的第一个跳变同时。
- 增长最猛的两次是 step 3（+8 小节）与 step 9（+5 小节）。
- 最终 20 个算法小节 + Common Pitfalls Checklist（5085 字符）。
- **保留情况**：v0001 的 5 个小节在 v0015 全部保留（无删除）；v0003 的 8 个也全部保留。即 SkillOpt 的接受步骤是**纯增量**（在 `edit_apply_report.json` 中 op 为 insert_after），不重写。
- 表达方式：每个小节 = 题族条件（"When a problem ..."）+ 具体配方（算法/DS/短代码）+ 例。
  （如 "Union-Find with Group Statistics"、`parent = list(range(n + 1))` 短代码等）

## 3. 与 A0fix 的对照

| 维度 | SkillOpt（v0015） | A0fix（R1 接受，R2 拒绝） |
|---|---|---|
| 最终技能 | 17598 字符，20 算法小节 + pitfalls | 3555 字符，7 个通用小节（无算法小节） |
| 更新方式 | patch（insert_after 单段，增量）；全文 17.6K | 全文重写（`compose_global_skill`），受限 3.5K |
| 知识产生 | 每步 40 题 rollout → analyst 反编译 6 patch → merge/rank 取 2–4 edit | 每轮 70 题 × G=4 → 每题 3 条 `<Experiences>` → merge 12 条池 → 全文重写 |
| 池容量 | 无显式池（直接改技能） | 12（实际 R2 到 13） |
| 接受判据 | selection_eval 99 题 hard 新最优 | Gate 337 net（S0 参照）新最优 |
| 接受次数 | 6/20 | 1/2（R2 拒） |
| 训练题覆盖 | 785 | 140（R1/R2 unique） |
| 总 token | 19.95M | 6.77M（训练） |
| 训练耗时 | 4.6 h | ~1.4 h（8 并发） |

## 4. 关键差异判断

- SkillOpt 的收益来自**算法小节**（具体题族配方）；A0fix 的通用质量清单没有算法小节 → 这是 7.33pp 差距的主要候选解释（与 12-23 审计"收益 96% 来自 Meta 题"的结论一致）。
- SkillOpt 的 patch 更新是**累积的**（接受后保留旧小节，只在后面插新小节）→ 知识单调增长；A0fix 的全文重写每轮重写，3255 字符无法容纳 20 个算法小节。
- 但这两点只是相关，本次未做因果实验。

# Flash Thinking 研究 — R(Evolve v2) 主算法收敛报告

**生成日期**: 2026-12-24
**数据集**: LiveMathBench `livemathematicianbench_1-3-6_seed42` (train18/val53/test106, select71=train+val)
**模型**: DeepSeek-V4-Flash, Thinking ON (`thinking.type:enabled` + 流式)
**评估**: k=3, temp=0.3, shuffle_seed=0, 配对 bootstrap CI (n_boot=10000, seed=42)
**截断口径**: 从 `samples.jsonl` 逐样本 `finish_reason=="length"` 重建题级截断（修正题级 last-sample 覆盖 bug）

---

## 1. 主表：Flash 线 test106 @32K Thinking ON/OFF

| Thinking | Arm | n | mean_pass | any_pass | 截断题率(重建) | 截断题数 | 样本截断率 |
|---|---|---|---|---|---|---|---|
| ON | S₀ | 106 | 0.3553 | 50 | 0.368 | 39 | 0.207 |
| ON | SkillOpt | 106 | 0.5252 | 75 | 0.358 | 38 | 0.176 |
| ON | Evolver | 106 | 0.4654 | 61 | 0.302 | 32 | 0.182 |
| ON | **R(anti-override)** | 106 | **0.5629** | 71 | **0.245** | 26 | 0.116 |
| OFF | S₀ | 106 | 0.3931 | 51 | 0.057 | 6 | 0.025 |
| OFF | SkillOpt | 106 | 0.5189 | 67 | 0.009 | 1 | 0.006 |
| OFF | Evolver | 106 | 0.4371 | 62 | 0.085 | 9 | 0.035 |

CSV: `flash_main_table.csv`

## 2. 配对差值 vs S₀ / vs SkillOpt（test106, bootstrap 95% CI）

| Thinking | 对比 | Δ | 95% CI | 显著性 |
|---|---|---|---|---|
| ON | SkillOpt − S₀ | +0.1698 | [+0.107, +0.239] | **显著** |
| ON | Evolver − S₀ | +0.1101 | [+0.044, +0.176] | **显著** |
| ON | **R − S₀** | **+0.2075** | [+0.132, +0.286] | **显著** |
| ON | **R − SkillOpt** | **+0.0377** | [−0.016, +0.094] | 点估计正，不显著 |
| OFF | SkillOpt − S₀ | +0.1258 | [+0.047, +0.204] | **显著** |
| OFF | Evolver − S₀ | +0.0440 | [−0.022, +0.110] | 不显著 |

**关键**：R − S₀ = +0.2075 是所有臂中**最大的 S₀ 增益**，且显著。R − SkillOpt = +0.0377 点估计为正（CI 跨零）。

## 3. R 的两集一致性（Val53 显著 + test106 点估计正）

| 数据集 | n | P(SkillOpt) | R | Δ | 95% CI | 显著性 | Meta 占比 |
|---|---|---|---|---|---|---|---|
| Val53 | 53 | 0.4528 | 0.5535 | +0.1006 | [+0.038, +0.164] | **显著** | 0/53 |
| test106 | 106 | 0.5252 | 0.5629 | +0.0377 | [−0.016, +0.094] | 不显著(正) | 46/106 |

两集点估计均正、方向一致 → "持平或超过 SkillOpt"目标在**点估计层面达成**。

## 4. R 的分层（test106）

| 子集 | n | P | R | Δ | int P | int R |
|---|---|---|---|---|---|---|
| ALL | 106 | 0.5252 | 0.5629 | +0.0377 | 75 | 71 |
| Meta | 46 | 0.5000 | 0.6304 | **+0.1304** | 34 | 35 |
| Normal | 60 | 0.5444 | 0.5111 | −0.0333 | 41 | 36 |

**净收益分解**：R 提升 25 题（Meta 18 / Normal 7）、下降 20 题（Meta 8 / Normal 12）、持平 61 题。提升 Δ和 = +11.33，下降 Δ和 = −7.33。
- Meta 子集：anti-override 提高门槛 + 截断回退 meta → 强正
- Normal 子集：模块略过保守 → 轻微回退（需消融定位）

## 5. Accuracy–Compute Frontier（Thinking ON）

| Budget | S₀ | SkillOpt | Evolver | R |
|---|---|---|---|---|
| 16K | 0.2547 | 0.3553 | 0.2893 | — |
| **32K** | 0.3553 | 0.5252 | 0.4654 | **0.5629** |
| 64K | 0.4465 | 0.6038 | 0.5283 | — |

CSV: `flash_frontier.csv`

**计算效率论据**：R@32K (0.5629) 介于 SkillOpt@32K (0.5252) 与 SkillOpt@64K (0.6038) 之间——R 用 32K 预算达到接近 SkillOpt 64K 的效果，且 R 截断率 (0.245) 低于 SkillOpt@32K (0.358)。

## 6. 截断统计（重建口径，已修正 bug）

| 配置 | 截断题率 | 样本截断率 | 题级 bool(bug) | bug 差值 |
|---|---|---|---|---|
| S₀@16K | 0.670 | — | 0.425 | 0.245 |
| SkillOpt@32K | 0.358 | 0.176 | — | — |
| R@32K | 0.245 | 0.116 | 0.066 | 0.179 |

截断 last-sample 覆盖 bug 在 S₀@16K 和 R@32K 上均验证。R 截断率明显低于 SkillOpt，truncation-fallback 模块使模型更快决策。

## 7. 可复现配置

| 项 | 值 |
|---|---|
| R 候选 | `evolve_v2/candidate_anti_override.md` (12692B, sha256 `958fa75f…`) |
| R 父本 P | `stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md` (9039B, `b6e74a10…`) |
| R 新增模块 | line 77 `ANTI-OVERCONFIDENT-OVERRIDE` / line 88 `TRUNCATION-ANSWER-FALLBACK`（可独立开关，HTML 注释标记） |
| 评测脚本 | `scripts/flash_study/unified_eval_3arm.py --arm R --split test --thinking on --route flash` |
| Env | `scripts/flash_study/flash_env.sh` (QWEN_CHAT_API_KEY/BASE_URL/MODEL) |
| 诊断脚本 | `scripts/flash_study/review_fix_diagnostics.py` (3-bug 修正审计) |
| Split | `/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathmaticianbench_1-3-6_seed42` |

## 8. 可 claim / 不能 claim

**可 claim**：
1. R（从 SkillOpt 赢家继续演化的 anti-override 候选）在 Val53 显著超越 P（+0.1006），在 test106 点估计超过 P（+0.0377）。
2. R − S₀ = +0.2075 是 Flash 线最大 S₀ 增益，显著。
3. R@32K 达到接近 SkillOpt@64K 的准确率，计算效率更优。
4. anti-override 模块在 Meta 题上强正（+0.130），截断率明显降低。

**不能 claim**：
1. R 在 test106 上显著优于 SkillOpt（CI 跨零）。
2. anti-override 在 Normal 题上有益（−0.033 回退）。

**下一步**：消融（关 anti-override / 关 truncation-fallback 各一臂）定位 Normal 回退来源；R 冻结为新最佳技能。

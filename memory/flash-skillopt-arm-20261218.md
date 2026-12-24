---
name: flash-skillopt-arm-20261218
description: SkillOpt 臂完成 — best skill test=0.5566 vs S₀ baseline 0.3491 (+20.75pp), val best=0.5094, 4 epoch 12 step
metadata:
  type: project
---

# SkillOpt 臂结果 (Flash Thinking, 2026-12-18 完成)

## 配置
- 引擎: SkillOpt ReflACTTrainer, 4 epoch × 3 step = 12 steps
- 模型: deepseek-v4-flash (optimizer+target 同模型), Thinking-ON, 32K cap
- 数据: livemathematicianbench 1-3-6 seed42, train18/batch6, sel_env=71(select71), test=106(valid_unseen)
- exec_timeout=1800 (修复了 300 导致的 all-zero TIMEOUT)
- flash_thinking_patch.install(qwen_backend) 注入原生 Thinking
- 耗时: 69217s (~19.2h), 1282 calls, 25.1M tokens (prompt 3.0M + completion 22.1M)

## 优化轨迹 (val select71 hard score)
| epoch | accepts | rejects | best |
|-------|---------|---------|------|
| 1 (step1-3) | 2 | 1 | 0.2830 |
| 2 (step4-6) | 1 | 2 | 0.3019 |
| 3 (step7-9) | 2 | 1 | **0.5094** |
| 4 (step10-12) | 0 | 3 | 0.5094 (收敛) |

- **best step = 8** (epoch 3), best_selection_hard = 0.5094
- baseline_selection_hard = 0.2264 (S₀ on select71, 与 S₀ cache 0.2066 接近，口径略有差异)
- 5 accepts / 7 rejects / 0 skips

## Test 评估 (valid_unseen 106 题)
| 技能 | test_hard | test_soft |
|------|-----------|-----------|
| init/baseline (S₀) | **0.3491** | — |
| best-on-val (step 8) | **0.5566** | 0.5566 |
| final/last skill | 0.5094 | 0.5094 |

- **best skill test = 0.5566** (vs S₀ 0.3491, **Δ = +0.2076, +20.75 pp**)
- final skill test = 0.5094 (Δ = +0.1604, +16.04 pp)
- best > final → best skill (step 8) 是部署首选

## Token 消耗分解
- rollout (Solver 评测): 1240 calls, 24.58M tokens (97.9%) ← 绝对主体
- analyst (反思): 22 calls, 0.29M
- merge: 9 calls, 0.06M
- meta_skill: 3 calls, 0.067M
- slow_update: 3 calls, 0.076M
- ranking: 5 calls, 0.026M

## 产物
- `outputs/flash_thinking_study_20261216/stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md` (9039 bytes, 冻结)
- `.../summary.json`, `.../history.json`, `.../skills/skill_v0000~v0005.md`
- trace: `.../trace/rollout.jsonl` (1240 calls, 含 reasoning_content)

## RQ3 三臂对比 (进行中)
- S₀ baseline: select71 20.66%, test106 待统一评估
- **SkillOpt**: select71 val best=0.5094, test106 best=0.5566 (vs S₀ test 0.3491, +20.75pp)
- Evolver: 仍在运行 (iter1 facet Hypotheses), 候选 a650639fd7 已核实 Δ=+12.68pp CI>0 (select71)
- 待: Evolver 完成后冻结 evolved skill → 三臂统一 16K/32K/64K test106 评估

关联: [[flash-verify-candidate-a650639fd7-20261217]] (Evolver候选核实), [[flash-s0-baseline-k3-20261216]] (S₀基线), [[flash-rq2-budget-sweep-20261216]] (预算前沿)

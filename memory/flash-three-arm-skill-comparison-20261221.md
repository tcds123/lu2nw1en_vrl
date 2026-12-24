---
name: flash-three-arm-skill-comparison-20261221
description: 三臂 skill 结构对比 (S₀/SkillOpt/Evolver) — 为 Phase B/C 报告准备的分析框架
metadata:
  type: project
---

# 三臂 Skill 结构对比 (2026-12-21, Phase B/C 准备)

## S₀ (initial.md, 1823 bytes, hash=68571cb2a6)
路径: `/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md`
- 4 段简洁启发式: Option Comparison / Theorem-Level Precision / Hypotheses / Final Answer
- Final Answer: "Output the final answer as the single option label only"
- **无 Meta-option 策略, 无空答案防护, 无强度排序**

## SkillOpt (best_skill.md, 9039 bytes, hash=b6e74a106c)
路径: `outputs/flash_thinking_study_20261216/stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md`
- 在 S₀ 基础上大幅扩展 (5× 篇幅)
- **核心新增策略**:
  1. "Commit first and last" — 禁止空答案 (针对截断导致 blank 的失败模式)
  2. "Strongest-Statement and Meta-Option Decision" — **Meta-option 作为 DEFAULT 选择** (激进)
  3. "Pre-Commit Meta-Option Audit" — 具体选项 vs Meta 的逐项审计
  4. "Universal–Existential Quantifier Audit" — 量词顺序检查
  5. SLOW_UPDATE 段: Execution Discipline + Overstatement/Understatement Traps + Unboundedness/Divergence 识别
- **策略倾向**: 激进默认 Meta-option, 除非具体选项可验证为精确最强陈述

## Evolver iter1 (best_skill_iter1.md, 1823 bytes, hash=a650639fd7)
路径: `outputs/.../stage1_evolver/flash_stage1_evolver_20261216_192116/run_20261216_192118/best_skill_iter1.md`
- 与 S₀ 同结构 (4 段), 但 Option Comparison 段重写:
  - "rank every substantive option by **provability strength**"
  - Meta-option 作为"explicit warning" — 比 SkillOpt 温和 (不默认选, 而是警告)
- **策略倾向**: 精细 rank by strength, Meta-option 作为警示而非默认
- 独立重测: Δ=+12.68pp CI=+0.033, 收益全来自 Meta 题 (+23.1pp), Non-Meta 净零

## Evolver iter2 (待最终 TREE-BEST 判定)
- gate_trace 20 条记录, 2 个 facet PROMOTE (leaf-eval):
  - Theorem-Level Precision vsL +0.188 CI=+0.113
  - Hypotheses vsL +0.155 CI=+0.083
- 合并算子结果:
  - crossover (Option×Hypotheses): delta=+0.075 CI=-0.023 ❌ 未显著
  - overlay (2轴叠加): delta=+0.077 CI=+0.013 ✅ 边际显著, admitted=Y, became_best=N
- final skill 待产出 (merge_prune/rescue/veto + vsG + TREE-BEST iter2 后)

## 三臂对比的核心研究问题
1. **SkillOpt 激进 Meta 默认 vs Evolver 精细 rank** — 哪种策略在 test106 更有效?
2. **篇幅效应** — SkillOpt 9039 bytes vs Evolver ~1823 bytes, 是否更长 = 更好? 还是 Evolver 精简更稳?
3. **Meta vs Non-Meta 分层** — SkillOpt 的 Meta 默认是否在 Non-Meta 题上反而有害? (Evolver iter1 Non-Meta 净零)
4. **局部 vs 全局偏离** — Evolver leaf-eval 声明 +0.188/+0.155, test106 实测多少? (Phase D 诊断)

关联: [[flash-skillopt-arm-20261218]] [[flash-verify-candidate-a650639fd7-20261217]] [[flash-evolver-iter2-cumulative-20261221]] [[flash-weekend-infra-hardening-20261221]]

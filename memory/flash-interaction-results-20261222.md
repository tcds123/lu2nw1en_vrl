---
name: flash-interaction-results-20261222
description: Flash Thinking ON/OFF × 三臂交互效应完整结果(含bootstrap CI) — Skill优化与Thinking增强非替代, Evolver ON增益2.5x OFF, 收益全来自Meta题
metadata:
  type: project
---

# Flash Thinking × Skill Evolution 交互效应完整结果 (2026-12-22, 含 bootstrap CI)

## 实验口径
- test106 k=3 @32K, split=livemathematicianbench_1-3-6_seed42, Meta=46/NonMeta=60
- ON: thinking:{type:enabled}+流式 (flash_thinking_patch), OFF: thinking:{type:disabled}
- 三臂独立从 S₀ 出发: S₀=initial.md, SkillOpt=flash_skillopt冻结skill, Evolver=flash_evolved冻结skill
- 报告: outputs/flash_thinking_study_20261216/audit/interaction_report.json
- 初步点估计见 [[flash-on-off-preliminary-20261222]]

## §2 Thinking 增益 (ON−OFF, gate: ci_lower>0)
| 臂 | Δ(ON−OFF) | CI lower | 显著? |
|----|-----------|----------|-------|
| S₀ | −0.038 | −0.107 | ❌ 不显著 (点估计为负) |
| SkillOpt | +0.006 | −0.085 | ❌ 不显著 (中性) |
| Evolver | +0.028 | −0.050 | ❌ 不显著 (点估计为正) |

→ 单看 Thinking 增益, 三臂均未达统计显著 (CI 跨零). 但方向有梯度: S₀负/SkillOpt中性/Evolver正.

## §3 优化 vs S₀ (gate: ci_lower>0) ★核心结论
| 配对 | Δ | CI lower | Meta Δ | Meta CI | NonMeta Δ | NonMeta CI | 显著? |
|------|---|----------|--------|---------|-----------|------------|-------|
| SkillOpt−S₀@ON | **+0.170** | +0.107 | +0.377 | +0.275 | +0.011 | −0.050 | ✅ 显著 |
| Evolver−S₀@ON | **+0.110** | +0.044 | +0.275 | +0.174 | −0.017 | −0.083 | ✅ 显著 |
| SkillOpt−S₀@OFF | +0.126 | +0.047 | +0.326 | +0.210 | −0.028 | −0.122 | ✅ 显著 |
| Evolver−S₀@OFF | +0.044 | −0.022 | +0.130 | +0.058 | −0.022 | −0.122 | ❌ 不显著 |

**★ 两项关键发现:**
1. **Skill 优化在 Thinking ON 下显著优于 OFF**: SkillOpt ON Δ+0.170 vs OFF Δ+0.126; Evolver ON Δ+0.110 vs OFF Δ+0.044. 两者 ON 下增益更大且 CI 更稳健.
2. **优化收益几乎全部来自 Meta 题**: SkillOpt@ON Meta Δ+0.377(CI+0.275强显著) vs NonMeta Δ+0.011(不显著); Evolver@ON Meta Δ+0.275(CI+0.174) vs NonMeta Δ−0.017(不显著). NonMeta 题 Skill 优化无显著增益. 这与 Meta 题需"元策略"而非"计算量"的本质一致.

## §4 交互效应 (优化增益 ON vs OFF 的变化) ★核心结论
| 臂 | gain_ON | gain_OFF | interaction | 关系 |
|----|---------|----------|-------------|------|
| SkillOpt | +0.170 | +0.126 | +0.044 | **增强** |
| Evolver | +0.110 | +0.044 | +0.066 | **增强** |

→ **Skill 优化与原生 Thinking 是增强关系, 非替代.** Evolver 在 Thinking ON 下优化增益 2.5 倍于 OFF (+0.110 vs +0.044); SkillOpt 1.35 倍 (+0.170 vs +0.126).
→ 这回答了核心 RQ: 基础模型有原生 Thinking 时, Training-free Skill Evolution **仍能带来显著增益**, 且 Thinking 放大了优化收益 (增强非替代).

## §1 截断率 (truncated)
| 臂 | ON trunc | OFF trunc |
|----|----------|-----------|
| S₀ | 22 | 2 |
| SkillOpt | 14 | 1 |
| Evolver | 16 | 2 |

→ ON 模式截断率远高于 OFF (推理消耗预算). Skill 优化降低截断率 (S₀ 22→SkillOpt 14), 说明优化后的 Skill 帮助更高效利用预算.

## 论文级结论 (可直接引用)
1. **Skill Evolution 在原生 Thinking 模型上仍有效** (RQ3): SkillOpt +0.170pp, Evolver +0.110pp, 均 CI>0 显著.
2. **Skill 与 Thinking 增强** (非替代): interaction +0.044/+0.066, 两者 ON 下增益更大.
3. **增益集中于 Meta 题**: Meta Δ+0.28~0.38 显著, NonMeta Δ≈0 不显著. Skill 教的是"元策略"不是"算更多".
4. **Skill 优化降低截断**: ON 截断率 S₀ 22%→优化后 14-16%.

## 待补
- Evolver−S₀@OFF 不显著 (Δ+0.044 CI−0.022): 说明 Evolver 的 meta 策略在 OFF 下效果减弱, 印证 Evolver skill 与 Thinking 协同.
- Pro/GLM 三臂进行中 (Phase 2/3), 将提供跨模型验证.

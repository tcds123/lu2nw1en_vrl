---
name: flash-on-off-preliminary-20261222
description: Flash Thinking ON vs OFF @32K 初步对比 — S₀ Thinking反而降准确率(-0.038), SkillOpt几乎无影响(+0.006); 待Evolver完成跑CI
metadata:
  type: project
---

# Flash Thinking ON vs OFF 初步对比 (2026-12-22, 点估计, 待CI)

## 数据
- 口径: test106 k=3 @32K, 同 split, 同冻结 Skill, 仅切 thinking on/off
- ON: outputs/flash_thinking_study_20261216/unified_eval/{arm}_32768.jsonl
- OFF: outputs/flash_thinking_study_20261216/unified_eval_off/{arm}_32768.jsonl

## 初步结果 (点估计, 未经 bootstrap CI)
| 臂 | ON mean_pass | OFF mean_pass | Δ(ON-OFF) | 含义 |
|----|-------------|--------------|-----------|------|
| S₀ | 0.3553 | 0.3931 | **-0.0377** | Thinking 反而降低 S₀ 准确率 |
| SkillOpt | 0.5252 | 0.5189 | +0.0063 | Thinking 对 SkillOpt 几乎无影响 |
| Evolver | 0.5450(ON,完整) | 进行中 | 待算 | — |

## ★ 关键发现 (待CI验证)
1. **S₀ 上 Thinking 有害**: Flash 原生 Thinking 在 32K 预算下对裸 S₀ 反而降准确率 -0.038。可能原因: 推理发散/截断 (ON 时 reason_chars 1070~377845, 大量截断)。
2. **SkillOpt 上 Thinking 中性**: SkillOpt 优化后 Thinking 的负面影响消失 (+0.006)。SkillOpt 的 meta-option 策略在 ON/OFF 下都有效, 与 Thinking 正交。
3. **OFF 模式更稳定**: OFF truncated 仅 1-2 题, ON truncated 更多 (OFF 模式不消耗推理预算, 全用于 content)。

## 研究含义 (待完整 CI + Evolver 臂)
- 若 CI 确认 S₀ Δ<0: 原生 Thinking 对未优化模型有害 (推理发散/预算浪费), 支撑"Skill 优化帮助模型更好利用 Thinking"假说
- 若 SkillOpt Δ≈0: Skill 知识与 Thinking 正交 (Skill 教 meta 策略, Thinking 做推理, 互不干扰)
- 对比 Evolver ON/OFF: 看 Evolver 的 meta 策略是否同样与 Thinking 正交

## 待完成
- Evolver OFF 评估完成 → interaction_analysis.py 自动跑完整 bootstrap CI + Meta/NonMeta 分解
- 三臂完整 ON/OFF 交互效应报告 → outputs/flash_thinking_study_20261216/audit/interaction_report.json

## 注意
- 这是点估计, 不可下正式结论, 须等 bootstrap CI
- OFF 模式 n_reason_chars 全 0 (Thinking 真关闭已验证)
- infra_fail=0 (数据完整)

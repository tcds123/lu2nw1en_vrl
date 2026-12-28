---
name: evolve-v2-val53-result-20261224
description: R(anti-override)在Val53显著超越P(SkillOpt赢家) +0.1006 CI[+0.038,+0.164], 已启动test106终评
metadata:
  type: project
---

# Evolve v2 Val53 结果 (2026-12-24)

## Val53 配对比较 (Flash 32K ON, k=3, 53 共同题)

| 候选 | mean_pass | 正确/159 | vs P |
|------|-----------|---------|------|
| P (SkillOpt 赢家 b6e74a10) | 0.4528 | 72 | — |
| **R (anti-override)** | **0.5535** | **88** | **+0.1006** |
| **R-P CI** | | | **[+0.0377, +0.1635] 显著！** |

- R 救回 18 题, 回退 5 题, 净 +13 题
- **Val53 全是普通题 (0/53 Meta)** → R 在普通题上就显著超越 P, 不依赖 Meta 策略
- anti-override 模块对普通题也有益 (减少过度分析, 更快决策)
- P Val53 = 0.4528 与 SkillOpt 内部历史 final_selection_hard=0.4528 完全吻合 (口径一致)

## 候选 R 设计

基础: SkillOpt 赢家 P (9039B) + 2 个可独立开关模块:
1. ANTI-OVERCONFIDENT-OVERRIDE: 提高 meta override 门槛 (burden of proof on override)
2. TRUNCATION-ANSWER-FALLBACK: 截断时强制输出 meta-option
文件: outputs/flash_thinking_study_20261216/evolve_v2/candidate_anti_override.md (12669B)

## 下一步: test106 终评

R 胜 P → 按评审协议冻结 R 做 test106×3 终评 (Flash 32K ON)
- P test106 已有: SkillOpt_32768.jsonl mean=0.5252 (Meta 69/138, 普通 98/180)
- R test106 正在跑 (PID 77383)
- test106 含 46 Meta 题 → 验证 anti-override 对 Meta 题的真实效果
- 目标: R test106 ≥ P test106 (0.5252), 即超过或持平 SkillOpt

## 修复记录

首次 P/R 评测因未设 QWEN_CHAT_API_KEY 环境变量导致全 403 (53/53 infra_fail)
修复: scripts/flash_study/flash_env.sh + rerun_pr_val53.sh (curl 验证 API 后启动)
重跑 API 鉴权通过 HTTP 200, 结果真实

关联: [[evolve-v2-anti-override-20261224]] [[review-fix-diagnostics-20261224]]

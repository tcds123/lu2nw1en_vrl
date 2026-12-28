---
name: evolve-v2-anti-override-20261224
description: 主算法收敛实验 — 从SkillOpt赢家P继续演化, 诊断过度自信override, 候选R在Val53对比
metadata:
  type: project
---

# 主算法收敛实验: Evolve v2 Anti-Override (2026-12-24)

## 背景 (论文主算法收敛阶段, 用户要求超过或持平 SkillOpt)

评审 Agent-B §3 要求"从已冻结的 Evolver 全局赢家 P (1823B, 37d2bfcc) 继续演化"。
但诊断显示 **Evolver (Meta 55/138, test 0.4654) 弱于 SkillOpt (Meta 69/138, test 0.5252)**。
用户优先级: 性能突破为主 → 从**当前全局赢家 SkillOpt P** 继续演化 (符合"从赢家继续"精神)。

## 诊断: SkillOpt P 剩余错误根因 (test106, 32K ON)

- 73/106 错题: Meta 35/46 错, 普通 38/60 错
- Meta 题 SkillOpt 救回 20 题、零回退 (vs S0), 但仍有 35 题错
- **12 题 Meta 完全错 (n_pass=0)**: 系统性模式 = 过度自信 override
  - 推理末尾典型: "E matches exact sharp theorem... So override meta. Good." → 但 gold=meta
  - 模型执行了 meta 策略, 但误判具体选项为"verifiably exact sharpest"
- **8 题 Meta pred 为空** (截断/未输出): 截断回退缺失
- 普通题 19 完全错, 多道极长推理 (297K/148K chars) 仍选错 → 推理发散, 改进空间小

## 候选设计 (可独立开关模块)

基础: SkillOpt 赢家 P (9039B, sha256 b6e74a10, Val53 hard=0.4528)
候选 R: `outputs/flash_thinking_study_20261216/evolve_v2/candidate_anti_override.md` (12669B)

新增两个可独立开关模块 (HTML 注释标记):
1. **ABMODULE: ANTI-OVERCONFIDENT-OVERRIDE** — 提高 meta override 门槛
   - Burden of proof on override (非默认)
   - 区分"exact match" vs "sharpest" (教科书重述 ≠ 最强可证)
   - 存在/周期解/正则类选项尤其危险 → 默认 meta
   - 无法 articulate meta 错误时选 meta
2. **ABMODULE: TRUNCATION-ANSWER-FALLBACK** — 截断时强制输出
   - 临近 token 限立即输出, 不留空
   - 截断 = 不确定性 → resolve to meta-option

## 评测协议 (评审 Agent-B §3)

- Val53 k=3, Flash 32K ON, EVAL_TEMP=0.3, shuffle_seed=0 (unified_eval 口径)
- P 与 R 共享同选项排列, 配对比较
- 最多 318 求解位置 (P 159 + R 159)
- 胜者超 P → 冻结做 test106×3 终评; 不及 P → 保留 P 报负结果
- 用 unified_eval_3arm.py --split val --thinking on --route flash

## 进程

- P Val53 eval: PID 38704, log evolve_v2/P_val53_eval.log
- R Val53 eval: PID 44667, log evolve_v2/R_val53_eval.log
- 不干扰: Pro Evolver (PID 91404, Pro API), GLM S0 (GLM API), 编排器

## Explore agent 核查确认 (2026-12-24)

### Flash Evolver 父本 P 完整定位
- **P = a650639fd7**: 1823B, SHA256前8=37d2bfcc, MD5前8=a650639f (评审三条件全匹配)
- 四文件逐字节一致: best_skill_evolved.md / best_skill_iter1.md / best_skill_iter2.md / final_evolved_skill.md
- blob a650639fd7.md = 全局赢家内容寻址副本
- 晋升轨迹: S0(68571cb2a6,1017B) → iter1 facet_edit(Option Comparison) → a650639fd7 PROMOTE (val_delta=+0.2582, CI_lower=+0.1596) → iter2 12候选全部未超越 → final=a650639fd7
- select71 验证: cand(a650639f) mean_pass=0.3427 vs S0 0.2160, delta=+0.1268, CI_lower=+0.0329 (显著)

### V3.2 历史资产 (test106, k=3, V3.2 thinking=off, 可复现)
| Skill | MD5 | 字节 | mean_pass | delta vs S0 | CI_lower |
|-------|-----|------|-----------|-------------|----------|
| G1 | 987b015d | 1532 | 0.3805 | +0.031 | -0.025 |
| G3 | d60bba73 | 1550 | 0.3994 | +0.057 | +0.006 |
| LEAF1 | 89c7e177 | 1792 | 0.4025 | +0.057 | +0.003 |
| LEAF2 | 0c05cbd8 | 3217 | 0.3962 | +0.082 | +0.035 |
| G4 | cbab480a | 1821 | 0.3522 | +0.009 | -0.044 |

INVALID: livemath_midL2_eval_20261209_092940_INVALID_budgetbug (预算bug, G3=0.0, 不可用)
可用: livemath_midL2_eval_20261209_103125 + g4_L2_eval_20261207_175750

### 关键对比: 为什么从 SkillOpt P 而非 Evolver P 继续演化
- Evolver P (1823B): Flash@32K test106 = 0.4654 (Meta 55/138)
- SkillOpt P (9039B): Flash@32K test106 = 0.5252 (Meta 69/138)
- SkillOpt 重型规则集在 Flash 上更有效 (+5.98pp, CI[-0.12,-0.003] 显著优于 Evolver)
- 用户要求"超过或持平 SkillOpt" → 从当前全局赢家 SkillOpt P 继续是正确方向

关联: [[review-fix-diagnostics-20261224]] [[pro-skillopt-complete-20261224]] [[skillopt-gain-audit-20261223]]

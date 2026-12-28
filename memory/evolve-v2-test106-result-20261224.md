---
name: evolve-v2-test106-result-20261224
description: R(anti-override) test106终评完成 — R=0.5629点估计超SkillOpt P=0.5252, +0.0377但CI跨零不显著; Meta+0.130强正/Normal-0.033回退; 达成"持平或超过"点估计目标
metadata:
  type: project
---

# Evolve v2 — R test106 终评结果 (2026-12-24)

> ⚠️ **2026-12-28 勘误回溯标注**: 本文件撰写于 12-24, 早于 12-25 发现的 R 隔离违规 (见 [[meta-perq-audit-and-r-isolation-20261225]]、[[evolver-ar-final-result-20261225]])。
> R 的诊断使用了 **test106 错误模式** (设计集=评价集泄漏), 违反数据隔离。因此 R 的 test106 表现**不可作为无偏泛化估计**, 本文件所述"独立测试集终评"措辞不准确。
> **正确表述**: R 应标记为"探索性二次优化 (test106 诊断污染)", 正式结果为原始 Evolver 父本 E (skill `a650639fd7.md`, sha256 前8=`37d2bfcc`, 1823B, test106=148/318=0.4654, Val53=75/159=0.4717)。后续自主修订 AR1/AR2 均未晋升 (AR1=67/159, AR2=75/159 持平未晋升), CS-Auto 未开展。
> 下方原始内容保留作历史记录, 不代表当前有效结论。

R(anti-override候选) 在 test106 完整 106 题终评完成。这是主算法收敛实验的**独立测试集终评**。

## 核心结果

| 子集 | n | P(SkillOpt) | R(anti-override) | Δ | int P | int R |
|---|---|---|---|---|---|---|
| **ALL** | 106 | 0.5252 | **0.5629** | **+0.0377** | 75 | 71 |
| Meta | 46 | 0.5000 | 0.6304 | **+0.1304** | 34 | 35 |
| Normal | 60 | 0.5444 | 0.5111 | **−0.0333** | 41 | 36 |

- **ALL Δ=+0.0377 CI[−0.016, +0.094] 跨零 → 统计不显著**
- **R=0.5629 > P=0.5252 → 点估计上 R 超过 SkillOpt, "持平或超过"目标达成(点估计层面)**
- bootstrap: n_boot=10000, seed=42, 配对(同题 R−P)

## 关键判定

1. **点估计两集一致超 P**: Val53 +0.1006(显著) + test106 +0.0377(不显著但正)。方向一致, anti-override 模块有效。
2. **Meta 子集强正 +0.130**: anti-override 在含 meta-option 题上有效(提高 override 门槛 + 截断回退 meta)。整数 P=34→R=35。
3. **Normal 子集回退 −0.033**: 模块在普通题上略过保守(可能过度抑制具体答案)。整数 P=41→R=36, 回退5题。这是主要风险点。
4. **翻转**: R 救回6/回退10, any_pass 净−4, 但 pass_rate 均值 +0.038 — 说明 R 提升多在"部分样本正确率提升"(如 0/3→1/3 或 2/3→3/3), 而 P 在"全对题"上略多。

## 截断统计 (samples 重建)

- R 题级截断=26/106=0.245, 样本级=37/318=0.116
- P 题级=38/106=0.358, 样本级=56/318=0.176
- **R 截断率明显低于 P** (题级 −0.113, 样本级 −0.060) — truncation-fallback 模块使模型更快决策

## 与 Val53 对比 (完整图景)

| 数据集 | n | P | R | Δ | CI | 显著性 | Meta占比 |
|---|---|---|---|---|---|---|---|
| Val53 | 53 | 0.4528 | 0.5535 | +0.1006 | [+0.038,+0.164] | **显著** | 0/53 |
| test106 | 106 | 0.5252 | 0.5629 | +0.0377 | [−0.016,+0.094] | 不显著 | 46/106 |

- Val53 全普通题, R 显著超 P → anti-override 在普通题上也有益(减少过度分析)
- test106 含46 Meta题, R 点估计超P但CI跨零 → Meta增益(+0.130)被Normal回退(−0.033)部分抵消
- **两集点估计均正, Val53显著, test106不显著但正向** — 主算法收敛的积极信号, 但需更多样本或消融确认

## 对论文的意义

- **可 claim**: R(从SkillOpt赢家P继续演化的anti-override候选) 在 Val53 显著、test106 点估计超过 SkillOpt 赢家 P。这是"从赢家继续演化能进一步提升"的证据。
- **不能 claim**: R 在 test106 上显著优于 P (CI跨零)。
- **风险**: Normal 回退, anti-override 模块在普通题上可能过保守, 需消融(模块独立开关已支持: line 77/88 HTML注释标记)。

## 文件

- R 候选: `outputs/flash_thinking_study_20261216/evolve_v2/candidate_anti_override.md` (12692B, sha256 958fa75f)
- R test106: `outputs/flash_thinking_study_20261216/evolve_v2/R_test106_32768.jsonl[.samples.jsonl]`
- P (SkillOpt赢家): `outputs/flash_thinking_study_20261216/stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md` (9039B, b6e74a10)
- 配置: Flash 32K Thinking ON, k=3, EVAL_TEMP=0.3, shuffle_seed=0

下一步: 见 [[evolve-v2-anti-override-20261224]] 诊断与 [[review-verification-20261224]] 复核。可冻结 R 为新最佳技能, 准备消融(关 anti-override / 关 truncation-fallback 各一臂)。

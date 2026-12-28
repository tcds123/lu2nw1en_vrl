---
name: meta-label-audit-20261225
description: Meta标签审计 — meta_set.json只有test46题(缺train12+val27)，重新分类得85题; Val53实际27 Meta非0; R在Val53增益84%来自Meta题(非"不依赖Meta")
metadata: type: project
---

# Meta 标签审计与修正 (2026-12-25)

## 核心发现

`meta_set.json` (46题) **只标注了 test106 的 Meta 题，完全遗漏 train18(12) 和 val53(27) 的 Meta 题**。导致所有 Val53 分析把 27 道 Meta 题误判为 Normal。

## 重新分类结果 (用 tf_global_v2_math.is_meta_item 同口径)

| Split | n | Meta | NonMeta |
|---|---|---|---|
| train | 18 | **12** | 6 |
| val | 53 | **27** | 26 |
| test | 106 | **46** | 60 |
| **总计** | 177 | **85** | 92 |

与 Task3 声明(train12+val27+test46=85) **精确一致**。

## 根因

`audit_offline.py:load_meta_set()` 只对传入的 items(=test106) 调用 `meta_qid_set()`，生成 meta_set.json 时只用了 test split。meta_set.json 从未包含 train/val 的 Meta 题。

## 修正: Val53 重新分层 (R vs P)

| 子集 | n | P | R | Δ | 95% CI | 显著性 |
|---|---|---|---|---|---|---|
| ALL | 53 | 0.4528 | 0.5535 | +0.1006 | [+0.038, +0.164] | **显著** |
| **Meta** | 27 | 0.4321 | 0.5926 | **+0.1605** | [+0.062, +0.259] | **显著** |
| Normal | 26 | 0.4744 | 0.5128 | +0.0385 | [−0.039, +0.115] | 不显著 |

**结论修正**: R 在 Val53 的增益 **84% 来自 Meta 题** (Meta Δ +0.1605 vs Normal +0.0385)。之前"Val53 全普通题、R 不依赖 Meta 策略"的结论 **错误**。R 的增益机理与 SkillOpt 一致——集中在 Meta-option 捷径。

## test106 分层不变 (meta_set.json 的 test46 是对的)

test106 的 46 题 Meta 标签正确，之前 test106 分层(Meta+0.130/Normal-0.033)不受影响。

## 产物

- 完整 meta_set: `outputs/flash_thinking_study_20261216/meta_set_full177.json` (85题)
- 分类口径: `META_TEXT = "one of the remaining options is correct, but a stronger result can be proven"`, 检查 choices 文本 (shuffle-invariant)
- 分类函数: `tf_global_v2_math.is_meta_item` / `meta_qid_set`

## 影响

1. 所有 Val53 分析需用 meta_set_full177 重做分层
2. R "不依赖 Meta 策略" 的叙事 **作废**, R 增益机理 = Meta-option 捷径 (同 SkillOpt)
3. Evolver-AR 的 Val53 晋升评价须用正确 Meta 标签分层
4. 待修正: memory/evolve-v2-val53-result-20261224.md, review-verification-20261224.md, REPORT.md, 进展汇报

相关: [[evolve-v2-val53-result-20261224]] [[evolve-v2-test106-result-20261224]] [[review-verification-20261224]]

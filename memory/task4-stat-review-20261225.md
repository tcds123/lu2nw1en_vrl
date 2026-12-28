---
name: task4-stat-review-20261225
description: Task4统计复核 — test106四臂分层计数精确匹配(S0=113/Evo=148/SkillOpt=167/R=179); 截断末次覆盖bug再验证; 逐样本token成本台账
metadata: type: project
---

# Task 4 统计复核 (2026-12-25, 0-API)

## 一、历史分层计数精确匹配

用 meta_set_full177 的 test 子集 (46 Meta) 对四臂 test106 (k=3, 32K ON) 重新分层:

| 臂 | n | Meta (pass/138) | Normal (pass/180) | Total |
|---|---|---|---|---|
| S₀ | 106 | 17 | 96 | **113** |
| Evolver | 106 | 55 | 93 | **148** |
| SkillOpt | 106 | 69 | 98 | **167** |
| R | 106 | 87 | 92 | **179** |

与用户 Task4 声明 (S0 Meta17/Normal96/Overall113, Evolver 55/93/148, SkillOpt 69/98/167, R 87/92/179) **逐项精确一致**.

口径: `tf_global_v2_math.load_split(SPLIT_1-3-6, "test", shuffle_seed=0)` + `meta_qid_set(test_items)`, pass 累计 n_pass (k=3, 单题 max 3).

## 二、截断重建 (末次覆盖 bug 再验证)

从 samples.jsonl 逐样本 `finish_reason=="length"` 重建:

| 臂 | 样本截断 | 样本截断率 | 题级 any-trunc | 题级 bool 字段(有bug) | 差值 | 总 completion tokens |
|---|---|---|---|---|---|---|
| S₀ | 66/318 | 20.8% | 39 | 22 | +17 | 4.93M |
| Evolver | 58/318 | 18.2% | 32 | 16 | +16 | 5.29M |
| SkillOpt | 56/318 | 17.6% | 38 | 14 | +24 | 5.00M |
| R | 37/318 | 11.6% | 26 | 12 | +14 | 4.43M |

**bug 确认**: `tf_global_v2_math.py:224-225` 只置 `truncated=True` 从不 reset, 288-289 行用末样本 finish_reason 覆盖 → 题级 bool 字段系统性少计 14-24 题. 所有正式表格用重建值 (samples.jsonl 的 any-trunc).

## 三、Token 成本台账 (completion tokens, 318 样本)

R 总 token 4.43M 最低 (截断最少 + 推理更短); Evolver 5.29M 最高. R 的截断率 11.6% 显著低于父本 Evolver 的 18.2%, 印证 R 的 truncation-fallback 模块降低了超预算.

## 四、用途边界

这些历史 Test 分析**仅用于科研复核**, 不得流入 Evolver-AR 的诊断和编辑上下文 (用户 Task4 红线).

相关: [[meta-label-audit-20261225]] [[meta-perq-audit-and-r-isolation-20261225]] [[evolve-v2-test106-result-20261224]] [[review-verification-20261224]]

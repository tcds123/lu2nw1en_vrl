---
name: flash-rq2-budget-sweep-20261216
description: RQ2 budget sweep result (16K/32K/64K) — clear Accuracy-Compute frontier, 21/71 questions rescued by more budget
metadata:
  type: project
---

# RQ2 — Token Budget vs Performance (Flash Thinking, select71×k=3)

**日期**: 2026-12-16/17
**数据**: `outputs/flash_thinking_study_20261216/budget_sweep/` (16K + 64K) + `s0/` (32K, 已 symlink 入 budget_sweep/mt32768_k3_s0_baseline)
**曲线**: `outputs/flash_thinking_study_20261216/budget_sweep/budget_curve_3pt.json`
**配置**: S₀ skill (initial.md), select71, k=3, Flash Thinking ON, 路由=llm-openai-api

## Accuracy-Compute 前沿 (核心表)

| Budget | Accuracy(题级mean_em) | Completion(stop%) | Truncation% | Mean CT | Max CT | any_pass | wall_s |
|--------|----------------------|-------------------|-------------|---------|--------|----------|--------|
| 16K | 0.085 | 39.0% | 61.0% | 13400 | 16384 | 12/71 (16.9%) | 6621 |
| 32K | 0.207 | 73.2% | 25.4% | 19437 | 32768 | 22/71 (31.0%) | 9773 |
| 64K | 0.239 | 87.3% | 7.5% | 24898 | 65536 | 25/71 (35.2%) | 11001 |

## 关键发现

1. **单调前沿**: 预算↑ → 准确率↑ + 完成率↑ + 截断率↓。16K→64K 准确率从 8.5% → 23.9% (+15.4 pp)，完成率 39%→87%。
2. **收益递减但未饱和**: 32K→64K 准确率 +3.2 pp (0.207→0.239)，完成率 +14 pp；边际收益下降但仍有空间（64K 仍有 7.5% 截断）。
3. **真实 rescue 效应 (同题配对)**: 16K→64K，21/71 题准确率提升；其中 **10 题明确是"低预算截断→高预算答对"**（lo_len=True 且 hi_em>0）。证明增预算不只"更长"，部分题真的从不能答→能答。
4. **截断≠必然0分**: 64K 截断题 em=0.1333 (n=15) vs 非截断 0.2679 (n=56) — 截断题仍有非零正确率，推理已得结论但正文未完整收尾时答案可能已产出。

## 截断 vs 非截断正确率 (各预算)

| Budget | 截断题 em (n) | 非截断题 em (n) |
|--------|--------------|----------------|
| 16K | 0.0847 (59) | 0.0833 (12) |
| 32K | 0.1379 (29) | 0.2540 (42) |
| 64K | 0.1333 (15) | 0.2679 (56) |

16K 时截断/非截断几乎无差 (都~0.08) — 16K 太短, 即使不截断也答不对。32K+ 才分化。

## pass_rate 分布

| Budget | 0.0 | 0.33 | 0.67 | 1.0 |
|--------|-----|------|------|-----|
| 16K | 59 | 7 | 4 | 1 |
| 32K | 49 | 7 | 8 | 7 |
| 64K | 46 | 8 | 8 | 9 |

64K 有 9 题全对 (3/3) vs 16K 仅 1 题。

## 结论 (RQ2)

- 32K 是一个**关键拐点**: 16K 严重不足 (61% 截断, 8.5% acc), 64K 接近充分 (7.5% 截断, 23.9% acc)。
- 当前正式实验 cap=32768 处于拐点偏紧一侧 — 约 25% 调用被截。
- 增预算与 Skill 优化是否互补/替代 → 待 RQ3 三臂实验 (阶段 4) + 阶段 5 多预算统一评估回答。
- 可考虑向 8192 / 131072 扩展以确认前沿两端形态, 但三点已足以建立单调结论。

相关: [[flash-s0-baseline-k3-20261216]] [[flash-rq1-stage-profile-20261216]]

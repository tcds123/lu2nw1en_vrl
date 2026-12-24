---
name: flash-rq1-abandon-bias-20261217
description: Supplementary analysis — deadline abandons systematically target long-reasoning truncation-prone questions (3× trunc rate)
metadata:
  type: project
---

# 补充分析 — Deadline 弃题的系统评价偏差 (Priority #5)

**日期**: 2026-12-17
**脚本**: `scripts/flash_study/abandon_bias_analysis.py`
**数据**: `outputs/flash_thinking_study_20261216/stage1_evolver/.../abandon_bias_analysis.json`
**状态**: 初步 (基于 2 条 gate_trace 记录; verification 无 deadline 重测完成后将丰富)

## 方法

- "被弃题" = 在某次 eval_paired 中被 drop 的题 (per_item_delta 缺该 qid, 但它在 select71 中)
- 按"被弃频率"分组: never_dropped / sometimes_dropped / always_dropped
- 对比各组在 S₀ 上的特征: pass_rate, completion_tokens, reasoning_chars, truncation rate

## 核心发现

| 组 | n | S₀ pass | S₀ mean ct | S₀ mean rc | S₀ any-trunc % |
|----|---|---------|-----------|-----------|----------------|
| never_dropped | 26 | 0.218 | 17416 | 61740 | **19.2%** |
| sometimes_dropped | 45 | 0.200 | 20605 | 68375 | **53.3%** |
| always_dropped | 0 | — | — | — | — |

**被弃题的截断率 (53.3%) 是未被弃题 (19.2%) 的 ~2.8 倍**, 推理长度长 18% (20605 vs 17416 ct)。S₀ pass 差异较小 (0.218 vs 0.200), 但截断/推理长度差异显著。

## 结论

计算瓶颈 (5400s deadline) **系统性地丢弃长推理、高截断率的题目** — 恰好是最难的题 (需要最多计算)。这造成**评价偏差**: 候选 skill 在难题上的表现不被计入 delta/CI, gate 信号偏向"易题上的改进"。如果 skill 优化主要帮助难题, 则正向效应会被低估; 如果 skill 优化主要在易题上见效, 则会被高估。

## 传导链 (与 RQ1 一致)

```
32K cap 紧 → 长推理题截断率高 → 这些题单次推理耗时超 5400s deadline → eval_paired drop → 
paired delta 仅在易题上计算 → gate 信号偏差 → 进化方向可能偏离真正需要优化的难题
```

## 诚实约束

- 仅 2 条 gate 记录, 0 题 always_dropped。verification 重测 (无 deadline, 全 71 题) 完成后, 可对比"有 deadline (evolver)" vs "无 deadline (verify)"在同一候选上的 delta 差异, 直接量化偏差幅度。
- current analysis 用 S₀ 特征代理题目难度, 未直接用 evolver per-call trace 的单题 completion_tokens (trace 无 question id 字段)。

相关: [[flash-rq1-stage-profile-20261216]] [[flash-s0-baseline-k3-20261216]]

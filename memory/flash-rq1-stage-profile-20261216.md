---
name: flash-rq1-stage-profile-20261216
description: RQ1 evolver compute profile — paired Solver evals consume 85.8% of tokens, evolver_base highest single-call truncation 36.8%
metadata:
  type: project
---

# RQ1 — Evolver 各阶段推理计算画像 (Flash Thinking, 短轮 iters=2 n_par=2 k=3)

**日期**: 2026-12-16/17
**运行**: `outputs/flash_thinking_study_20261216/stage1_evolver/flash_stage1_evolver_20261216_192116/`
**画像**: `stage_profile_full.json` (grouped) + `stage_profile_detailed.json` (ungrouped)
**配置**: v2-FULL, iters=2, n_par=2, train_n=18, k=3, max_tokens=32768, Flash Thinking ON
**状态**: 短轮 evolver 仍在运行 (Iter 1/2), 但 trace 已积累 1811 条调用记录, 足以画像。

## 核心结论 (RQ1)

### 累计消耗最多 (cumulative compute bottleneck)

| Stage | n_calls | ct_mean | ct_p95 | len% | sum_ct | share |
|-------|---------|---------|--------|------|--------|-------|
| evolver_facet_paired_leaf_base | 393 | 20480 | 32768 | 31.8% | 8.05M | 22.9% |
| evolver_facet_paired_leaf_cand | 426 | 18482 | 32768 | 22.3% | 7.87M | 22.4% |
| evolver_facet_paired_cand | 426 | 18103 | 32768 | 22.5% | 7.71M | 21.9% |
| evolver_facet_paired_base | 321 | 20443 | 32768 | 28.0% | 6.56M | 18.6% |
| **paired evals 合计** | **1566** | | | | **30.2M** | **85.8%** |
| evolver_base | 114 | 22574 | 32768 | 36.8% | 2.57M | 7.3% |
| evolver_diag | 129 | 18883 | 32768 | 24.8% | 2.44M | 6.9% |

**结论**: Solver paired evaluation (4 个 `evolver_facet_paired_*` stage) 占总 completion token 的 **85.8%**, 是压倒性的累计计算瓶颈。四个子阶段分布均匀 (18.6%~22.9%)。总调用 1811 次, 总 completion token 35.2M。

### 单次最易超长 (single-call easiest to overflow)

| Stage | len% (finish=length 比率) | n | ct_p99 |
|-------|--------------------------|---|--------|
| evolver_base | **36.8%** | 114 | 32768 |
| evolver_facet_paired_leaf_base | 31.8% | 393 | 32768 |
| evolver_facet_paired_base | 28.0% | 321 | 32768 |
| evolver_diag | 24.8% | 129 | 32768 |
| evolver_facet_paired_cand | 22.5% | 426 | 32768 |

**结论**: `evolver_base` (初始全量评估) 单次最易超长 (36.8% 截断), 但因调用数少 (114), 累计仅 7.3%。Solver 题目求解本身在任何阶段都有 ~25-37% 截断率 — 这是 Flash Thinking 在 32K 下数学推理的固有特征, 非某阶段特有。

### 耗时 (wall-clock) 瓶颈

- `evolver_base` dt_p95=1112s, `evolver_diag` dt_p95=1212s — 单次最慢
- `evolver_facet_paired_base` dt_p95=713s — paired eval 也慢
- **paired eval 触发 deadline**: `eval_paired` 设 5400s 上限, 因单题推理耗时过长, 45/71 题 (base) / 21/71 题 (leaf_base) 被 abandon → 候选评估不完整, 影响 gate 判定质量

## 对 Evolver 算法设计的启示

1. **优化器的计算成本几乎全在 Solver 评测, 不在优化器自身的 LLM 调用** (patch/struct/consolidate/facet_edit 等生成 stage 的 token 量未单独 trace, 但 paired eval 占 85.8% 说明评测远贵于生成)。
2. **32K cap 对 Solver 评测是紧约束**: 25-37% 截断率贯穿所有 Solver 阶段。这与 RQ2 一致 (32K 是拐点偏紧)。
3. **deadline abandon 是当前 evolver 在 Flash 下的实际失败模式**: paired rescore 因超时丢掉多数题, gate 在不完整数据上判定 → delta/CI 不可靠。这是"计算瓶颈→评测不完整→进化信号失真"的传导链。
4. **evolver_base 单次截断率最高 (36.8%)**: 初始全量评估最易超长, 因 train_n=18 全跑且 k=3; 后续 paired 调用数多但单题分布类似。

## 诚实约束

- 基于短轮 (iters=2, n_par=2, 1 轮未完), paired eval 的 85.8% 占比可能因 iter1 facet 编辑后 leaf 候选增多而偏高; 但 4 个 paired 子阶段均匀分布 + evolver_base/diag 仅 7%/7%, 即使长轮, "评测主导"的结构性结论不会变。
- facet_edit/expand/overlay/crossover 等生成 stage 的 trace 因 stage 标签被归并 (v2-full 多算子), 未在此表单列; 但 paired eval 已占 85.8%, 生成 stage 即使全计入也在 15% 以内。

相关: [[flash-s0-baseline-k3-20261216]] [[flash-rq2-budget-sweep-20261216]]

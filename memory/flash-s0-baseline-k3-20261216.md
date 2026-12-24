---
name: flash-s0-baseline-k3-20261216
description: Flash Thinking S₀ baseline (select71×k=3@32K) final stats — 20.66% mean pass, 25.4% truncation
metadata:
  type: project
---

# Flash Thinking Study — S₀ Baseline (k=3, 32K, Flash Thinking ON)

**日期**: 2026-12-16
**运行**: `outputs/flash_thinking_study_20261216/s0/s0_formal_k3_k3_mt32768_20261216_161857/`
**缓存**: `outputs/flash_thinking_study_20261216/s0/s0_cache_k3.json` (symlink, 71 entries + manifest k=3)
**配置**: select71 (train+val, livemathematicianbench_1-3-6_seed42), k=3, max_tokens=32768, 路由=llm-openai-api + deepseek-v4-flash + thinking:{type:enabled} + streaming, workers=20

## 核心指标

| 指标 | 值 |
|------|-----|
| 题目级 mean_pass_rate | 0.2066 |
| any-pass (≥1/k 答对) | 22/71 (31.0%) |
| 样本级 finish=stop | 156/213 (73.2%) |
| 样本级 finish=length (截断) | 54/213 (25.4%) |
| 题目级 ≥1 截断 | 29/71 (40.8%) |
| 题目级全部完成 (3/3 stop) | 42/71 (59.2%) |
| wall 时间 | 9773s (~2h43m) |

## Token 消耗 (样本级 completion_tokens)

| 统计量 | 值 |
|--------|-----|
| mean | 19437 |
| median | 19338 |
| P90 | 32768 (= cap) |
| P95 | 32768 (= cap) |
| P99 | 32768 (= cap) |
| max | 32768 |

→ P90 即触顶, 说明 32K 对 ~25% 调用不足。

## 每题实际消耗 (k=3 样本 completion_tokens 之和)

mean=58311, median=58076, P90/P95/P99=98304 (3×32768), max=98304

## reasoning_chars (推理规模代理)

mean=65945, median=66498, max=138012 (~138K 字符 ≈ 35K token 推理)

## 截断 vs 非截断 正确率

| 题目类型 | mean_em | n |
|----------|---------|---|
| 截断题 (≥1 样本 length) | 0.1379 | 29 |
| 非截断题 (全部 stop) | 0.2540 | 42 |

**关键发现**: 截断题正确率 (0.1379) 显著低于非截断题 (0.2540), 但**非零** — 部分截断样本仍答对 (推理已得结论但正文未完整收尾, 或答案在截断前已产出)。这区别于旧 aimp-glm 路由的全零现象, 说明新路由下截断是真实数学难度而非传输 artifact。

## pass_rate 分布 (题目级)

- 0.0: 49 题 (69%)
- 0.33: 7 题
- 0.67: 8 题
- 1.0: 7 题

## 与历史对比

- 旧 k=5 S₀ (`outputs/xmodel/xflash_s0_k5_20261214.jsonl`): mean pass 23.66%, 26/71 截断 (问题级, 无逐样本台账)
- 本次 k=3: mean pass 20.66%, 29/71 截断题 — 口径不同 (k=3 vs k=5, 问题级 vs 样本级), 但量级一致。
- 本次**首次有完整逐样本逐调用台账**, 是 RQ2 budget sweep 的 32K 锚点。

## 用途

- **RQ2 (阶段 2)**: 本运行 = 32K 数据点。budget sweep 需补 16K + 64K。
- **RQ1 (阶段 1)**: `s0_cache_k3.json` 供 Evolver 复用, 保证三臂起点一致。
- **RQ3 (阶段 4)**: S₀ 臂 = 本缓存对应 skill (initial.md, skill_hash=68571cb2a6)。

相关: [[flash-study-stage0-verified-20261216]] [[flash-study-stage0-trace-gap-20261216]]

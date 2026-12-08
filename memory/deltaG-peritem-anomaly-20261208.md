---
name: deltaG-peritem-anomaly-20261208
description: ΔG 28/28 正向异常的逐题数据核查 — C vs G₄ per_item 未持久化, C vs L 正常
metadata:
  type: project
---

# ΔG 正向异常 — 逐题数据核查 (2026-12-08)

## 核心发现

gate_trace 中 C vs G₄ 的逐题配对数据**未持久化**。

可用数据:
- `per_item_delta` = C vs L (leaf comparison) — 28 候选完整
- `extra.delta_global` = C vs S₀ aggregate — 28 候选完整
- `evolver_log.baseline_val` = G₄ vs S₀ on select=71 — aggregate

缺失:
- C vs G₄ per_item: 只在 TREE-BEST 内存中, 未写 gate_trace
- G₄ 在每次 paired eval 中的实际采样 pass: 未记录
- CI_G (bootstrap CI of C vs G₄ delta): 未计算存盘

## C vs L 逐题模式 (正常)

- 71 题全部有 per_item_delta
- 33 题平均正, 30 题平均负, 8 题零
- ΔL 均值 +0.0022, stdev=0.0264
- 14/28 候选 ΔL > 0 → 合理

## 共享参考采样下的依赖

28 候选的 C vs L eval 共享相同 71 item set, L 侧采样可能是同一个锁定值.
候选之间不是独立的 → 不能用 P=2^{-28} 近似 28/28 全正的概率.

## 后续验证 (future work)

1. 离线重算 G₄ fresh pass rate on select=71
2. 对比 locked pass vs fresh pass → 量化 reference staleness
3. 如果偏差 > 0.03 → 修正 warm restart 的 G locking 机制
4. 补全 gate_trace 持久化: C vs G per_item + CI_G

## 参考

- [[livemath-skill-evolution-ledger]]
- [[run-e-v3-launch-20261207]]
- [[livemath-skill-evolution-ledger]]

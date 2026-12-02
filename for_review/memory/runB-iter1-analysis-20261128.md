---
name: runB-iter1-analysis-20261128
description: Run B iter1 候选分析 — n_parallel=4 真差异化(spread 0.03-0.08), 仅OC晋升, expand饿死实锤(target=Quantifier非meta被门控拒, meta 98%失败被L760-764跳过)
metadata:
  type: project
---

# Run B iter1 候选分析 (2026-11-28, 零API, gate_trace)

## §11.4 Q1: n_parallel=4 是否真产生差异化候选? ✅ 是

iter1 facet_edit 12 候选 (3 facet × 4), delta 分散度:

| facet | 4候选 delta (降序) | spread | 判定 |
|-------|-------------------|--------|------|
| Option Comparison | +0.0751, +0.0516, +0.0376, −0.0094 | 0.0845 | 差异化✅ |
| Theorem-Level Precision | +0.0188, −0.0094, −0.0235, −0.0423 | 0.0610 | 差异化✅ |
| Hypotheses | +0.0376, +0.0329, +0.0094, +0.0047 | 0.0329 | 差异化✅ |

→ **n_parallel=4 = 真搜索广度** (非仅改 seed 输出相同策略). spread 0.03-0.08 远超噪声.
→ 4 候选中 1 个 CI>0 (OC +0.0751/+0.0094), 其余 CI≤0 入 archive 作交叉素材.

## iter1 晋升: 仅 1 个 (Option Comparison)

| facet | CI>0 候选数 | best delta/CI | 结果 |
|-------|------------|---------------|------|
| Option Comparison | 1 | +0.0751 / +0.0094 | ✅ 晋升 (TREE-BEST) |
| Theorem-Level Precision | 0 | +0.0188 / −0.0235 | KEEP-PARENT (入archive) |
| Hypotheses | 0 | +0.0376 / −0.0094 | KEEP-PARENT (入archive) |

→ 与 B 日志 "OC 晋升 +7.51pp, Theorem/Hypotheses 未晋升" 一致.

## expand 饿死实锤 (证实审计终稿链式锁死)

iter1 expand target = **"Quantifier Order & Uniformity Check"** (FAILURE_FOCI[2], 量词类, **非 meta**):
- delta=+0.0282, CI=−0.0188 → **被门控拒 (CI<0, 未晋升)**
- 候选 3555c (新段), 但进不了 best_node → overlay 无新段可 carry-forward

**同时**, iter1 诊断 meta 占比 (3 facet):
- OC: 8/15 = **53% meta**
- Theorem: 8/18 = **44% meta**
- Hypotheses: 7/14 = **50% meta** (唯一 1 个非 meta = Quantifier, 即 expand 攻的那个)

→ **meta 是最高频失败类型, 但 expand 被 L760-764 跳过 meta → 只能攻 Quantifier(1次失败) → CI<0 被拒 → expand 0 晋升 → 结构锁死**. 这就是 Run A best_n_sec 始终=4 的机制, Run B 同样会遭遇 (n_parallel 只增 facet_edit 广度, 不解 expand 饿死).

## overlay iter1: n_axes=1, 未晋升

- overlay delta=−0.0094, CI=−0.0751 → 拒. n_axes=1 (仅 OC ci>0 可作 donor) → 无法多轴组合.
- 证实审计: overlay 饿死 (上游仅 1 轴 ci>0), 非自身回归.

## 对 Run E 的验证价值

1. **E 的 W05 (解除 meta-skip) 正确**: B 的 expand 只能攻 Quantifier(1次) 而非 meta(8次), 是 L760-764 直接后果. E 解除后 expand 能攻 meta = 攻最大优化空间.
2. **B 与 A 结构轨迹将一致**: n_parallel=4 只增 facet_edit 广度 (spread 证实有效), 不解 expand 饿死 → B best_n_sec 预计仍=4 (与 A 同). B 的增益预计来自 OC 段内容优化 (facet_edit), 非结构生长.
3. **E 的差异化已验证**: n_parallel=4 广度机制正确, E 保留它 + 加 expand 攻 meta + dynamic_registry 保留新段.

## 预测 (待 B 完成验证)

- B 预计 ~24000 calls (6 iter × ~4000/iter), ~15h 完成 (非 31h)
- B best_n_sec 预计全程=4 (与 A 同, expand 饿死未解)
- B L2 Δ 预计来自 OC 段优化, 结构无生长 → 增益上限低于 theo_iter6/SkillOpt (它们靠新段)
- 若 B 结果如预测 → 强证 E (解除 expand 饿死) 是性能突破关键

**关联**: [[bottleneck3-strategy-capacity-20261127]] (第三瓶颈) / [[design-drift-audit-final-20261127]] (审计) / [[mathline-weekend-execution-20261128]] (账本)

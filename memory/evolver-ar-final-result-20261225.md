---
name: evolver-ar-final-result-20261225
description: Evolver-AR最终结果——AR1和AR2均未晋升父本,二次演化收敛于持平
metadata:
  type: project
---

# Evolver-AR 最终结果 (2026-12-25 21:50)

## 核心结论

**Evolver-AR 二次演化未超越父本。AR1 和 AR2 均未晋升，保留父本 E (a650639fd7)。**

## 完整结果表 (Val53, k=3, 32K, thinking on)

| 臂 | n_pass | mean | Δ vs父本 | Meta(27) | Normal(26) | 截断率 | 救回/回退 |
|---|---|---|---|---|---|---|---|
| 父本 E | 75/159 | 0.4717 | (base) | 0.4691 | 0.4744 | 16.35% | - |
| AR1 | 67/159 | 0.4214 | -0.0503 | 0.3704 | 0.4744 | 23.9% | 4/8 |
| AR2 | 75/159 | 0.4717 | +0.0000 | 0.3827 | 0.5641 | 18.87% | 5/6 |

- AR1 CI: [-0.1258, +0.0189] 跨零
- AR2 CI: [-0.0818, +0.0881] 跨零
- 晋升规则: n_pass > 75 (strict integer), 两个候选均未达标

## 关键发现

1. **AR1 失败**: Procedure M (meta-detection) 过度选择 meta-option, Meta题 Δ=-0.0987; 推理变长截断率升至23.9%
2. **AR2 持平**: 更谨慎的 Procedure M (先查literal statement) 改善了 Normal 题 (Δ=+0.0897), 但 Meta 题仍退步 (Δ=-0.0864), 净效果抵消
3. **Meta 策略困境**: 两个候选的 Meta 题都变差, 说明自主诊断发现的"meta-option rule inverted"方向虽然真实, 但修订后过度修正——父本对 Meta 题的处理已经接近最优, 修改反而破坏
4. **Normal 题可改善**: AR2 在 Normal 题上 +0.0897, 说明 converse inflation / quantifier scope 检查有效, 但被 Meta 退步抵消

## 决策

- **保留父本 E** (a650639fd7, 37d2bfcc) 作为 Evolver 正式结果
- **停止搜索**: AR1/AR2 均未晋升, 不追加 AR3 (任务书: 最多2个候选)
- **不做 Test106 终评**: 无候选晋升
- **不做 Append 消融**: 无候选晋升

## 完整性校验

- AR1: ✅ 53唯一题号 + 159有效采样 + n_pass一致 + 0 infra_fail
- AR2: ✅ 53唯一题号 + 159有效采样 + n_pass一致 + 0 infra_fail

## 数据隔离

- 诊断只用 Train18 轨迹, 无 Val53/Test106 泄漏
- AR2 从父本E重新出发, 不继承AR1
- 与 R (探索性, 用test106诊断) 的隔离违规不同, Evolver-AR 严格遵守数据隔离

## 交付物

- W=outputs/weekend_20261226/livemath/
- reports/: main_table.csv, paired.csv, strata.csv, truncation.csv, budget.csv, ablation.csv, val_decisions.csv, provenance.md
- WEEKEND_REPORT.md, STATUS.md, RUNBOOK.md
- evolver_ar_stageD_report.json (含AR1+AR2配对详情)

参见 [[evolver-ar-stageD-ar2-20261225]] [[weekend-livemath-takeover-20261225]] [[evolver-ar-diagnose-revise-20261225]]。

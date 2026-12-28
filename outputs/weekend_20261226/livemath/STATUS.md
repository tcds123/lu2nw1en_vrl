# LiveMathBench 周末实验 STATUS

更新: 2026-12-25 21:52

## 时间窗口
- T₀: 2026-12-25 17:44:00
- 截止: 2026-12-27 17:44:00 (48h)
- 剩余: ~43.9h

## ★ 核心结论: Evolver-AR 二次演化未超越父本

**AR1 和 AR2 均未晋升，保留父本 E (a650639fd7, 75/159)。停止搜索。**

## 完整结果表 (Val53, k=3, 32K, thinking on)

| 臂 | n_pass | mean | Δ vs父本 | Meta(27) | Normal(26) | 截断率 | 救回/回退 | 晋升 |
|---|---|---|---|---|---|---|---|---|
| 父本 E | 75/159 | 0.4717 | (base) | 0.4691 | 0.4744 | 16.35% | - | - |
| AR1 | 67/159 | 0.4214 | -0.0503 | 0.3704 | 0.4744 | 23.9% | 4/8 | ✗ |
| AR2 | 75/159 | 0.4717 | +0.0000 | 0.3827 | 0.5641 | 18.87% | 5/6 | ✗ |

- AR1 CI[-0.1258,+0.0189], AR2 CI[-0.0818,+0.0881], 均跨零
- 晋升规则: n_pass > 75 (strict integer), 两候选均未达标

## 关键发现
1. AR1: Procedure M 过度选 meta-option, MetaΔ=-0.0987, 截断升至23.9%
2. AR2: 更谨慎 Procedure M, NormalΔ=+0.0897 改善, 但 MetaΔ=-0.0864 抵消, 持平
3. Meta 策略困境: 父本对 Meta 题已接近最优, 修改反而破坏
4. Normal 题可改善: converse inflation / quantifier scope 检查有效

## 决策
- 保留父本 E 作为 Evolver 正式结果
- 停止搜索 (最多2候选, 均未晋升)
- 不做 Test106 终评 (无晋升)
- 不做 Append 消融 (无晋升)

## 完整性校验
- AR1: ✅ 53题号+159采样+n_pass一致+0 infra_fail
- AR2: ✅ 53题号+159采样+n_pass一致+0 infra_fail

## 进程状态
| PID | 角色 | 状态 |
|---|---|---|
| 24922 | AR2 评测 | ✅ 已完成退出 |
| 88917 | AR2 完成处理器 | ✅ 已完成全流程退出 |
| 91404 | Pro Evolver | ✅ 后台继续 (35h+) |

## 交付物 (W=outputs/weekend_20261226/livemath/)
- WEEKEND_REPORT.md — 完整报告
- reports/ — 8 CSV + provenance.md (main_table, paired, strata, truncation, budget, ablation, val_decisions)
- STATUS.md / RUNBOOK.md — 状态与恢复手册
- manifest.json / state.json / events.jsonl — 状态持久化

## 查看命令
```bash
W=outputs/weekend_20261226/livemath
cat $W/WEEKEND_REPORT.md
cat $W/reports/main_table.csv
cat $W/reports/paired.csv
cat $W/reports/strata.csv
tail -20 $W/events.jsonl
```

## 后续可选 (低优先级)
- GLM 冒烟测试 (install_stream_patch 已修复)
- Pro Evolver 终评 (PID 91404 后台继续)
- R 探索性结果保留 (56.29%, 不删除)

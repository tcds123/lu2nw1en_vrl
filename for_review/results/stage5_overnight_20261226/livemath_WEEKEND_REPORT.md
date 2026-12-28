# LiveMathBench 周末实验报告 (Agent-B)

生成: 2026-12-25 21:50:41
T₀: 2026-12-25 17:44:00  截止: 2026-12-27 17:44:00

## 1. 执行摘要

- 父本 (Evolver a650639fd7) Val53: 75/159 (mean=0.4717)
- AR1 Val53: 67/159, 晋升=False
- AR2 Val53: 75/159, 晋升=False
- 晋升规则: n_pass > 75 (strict integer /159)

## 2. 主表 (main_table)

| 臂 | split | n_pass | mean_pass | 截断率 |
|---|---|---|---|---|
| EvolverParent_val | val | 75 | 0.4717 | 0.1635 |
| AR1_val | val | 67 | 0.4214 | 0.239 |
| AR2_val | val | 75 | 0.4717 | 0.1887 |

## 3. Val53 决策 (val_decisions)

| 臂 | n_pass | 父本 | 晋升 | 决策 |
|---|---|---|---|---|
| EvolverParent_val | 75 | 75 | False | 父本基线 |
| AR1_val | 67 | 75 | False | 未晋升→保留父本 |
| AR2_val | 75 | 75 | False | 未晋升→保留父本 |

## 4. 配对比较 (paired)

| 候选 | 父本 | split | n | delta_mean | CI_lower | CI_upper | 救回 | 回退 |
|---|---|---|---|---|---|---|---|---|
| AR1_val | EvolverParent_val | val | 53 | -0.0503 | -0.1258 | 0.0189 | 4 | 8 |
| AR2_val | EvolverParent_val | val | 53 | 0.0 | -0.0818 | 0.0881 | 5 | 6 |

## 5. 分层 (strata: Meta/Normal)

| 臂 | split | 分层 | n | mean_pass | n_pass |
|---|---|---|---|---|---|
| EvolverParent_val | val | Meta | 27 | 0.4691 | 38 |
| EvolverParent_val | val | Normal | 26 | 0.4744 | 37 |
| AR1_val | val | Meta | 27 | 0.3704 | 30 |
| AR1_val | val | Normal | 26 | 0.4744 | 37 |
| AR2_val | val | Meta | 27 | 0.3827 | 31 |
| AR2_val | val | Normal | 26 | 0.5641 | 44 |

## 6. 消融 (ablation: Append vs promoted)


## 7. 截断 (truncation)

| 臂 | split | n_samples | n_truncated | truncation_rate |
|---|---|---|---|---|
| EvolverParent_val | val | 159 | 26 | 0.1635 |
| AR1_val | val | 159 | 38 | 0.239 |
| AR2_val | val | 159 | 30 | 0.1887 |

## 8. 预算 (budget)

| 臂 | split | n_requests | total_tokens |
|---|---|---|---|
| EvolverParent_val | val | 159 | 2630345 |
| AR1_val | val | 159 | 3185210 |
| AR2_val | val | 159 | 3092296 |

## 9. 任务状态

- **AR1_Val53**: done — 53/53
- **Pro_Evolver**: running — 后台继续
- **GLM**: pending — 待API冒烟
- **AR2**: done_not_promoted — AR2=75/159, Δ=0.0000, MetaΔ=-0.0864 NormalΔ=+0.0897, 持平未晋升
- **Append_ablation**: skip — 无候选晋升, 不做消融
- **Test106_final**: skip — 无候选晋升, 不做Test106
- **offline_stats**: done — 含3臂(父本/AR1/AR2)统计完成
- **final_report**: done — WEEKEND_REPORT.md已更新
- **AR2_Val53_eval**: done — AR2=75/159=父本, 持平未晋升, 保留父本停止搜索

## 10. 资产溯源

详见 `reports/provenance.md`。父本 SHA: 37d2bfcc, AR1 SHA: 2071eb06

## 冻结资产


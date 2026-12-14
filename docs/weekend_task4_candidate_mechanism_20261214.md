# Task 4: 候选生成/经验积累/选择 协同改进研究 (2026-12-14, 离线, Train/Val only)

## 数据基础 (历史 gate_trace, val split, 不碰 test)
| run | n | 算子分布 | val_delta>0 | max | mean |
|---|---|---|---|---|---|
| RunE-v2-protect | 25 | facet_edit 22, overlay 1, expand 2 | 10/25 | +0.056 | +0.001 |
| RunE-v3-warm | 49 | facet_edit 43, overlay 2, expand 4 | 22/49 | +0.052 | -0.000 |
| RunE-v32-a | 5 | facet_edit 5 | 2/5 | +0.038 | +0.010 |
| RunF-leaf2 | 12 | facet_edit 12 | 9/12 | +0.056 | +0.014 |

## 核心洞见
### 1. 候选生成严重偏科
- **facet_edit 占 86-92%** (43/49, 22/25)，overlay/expand 极少。
- 后果：候选多样性低，搜索空间窄 → 边际收益难突破。

### 2. 候选"有方向性但无稳定净增益"
- 40-75% 候选 val_delta>0（点估计正），但 mean≈0（正负抵消）。
- max val_delta 稳定在 ~+0.05（小效应量 < CI 分辨率 n=53/71）→ 门控几乎不放过（RunF 12候选0晋升）。
- 与 RunF 结论一致: "边际候选效应量 < 统计分辨率"。

### 3. 经验积累未转化为生成质量
- RunE-v2→v3 warm-start 后候选 val_delta 分布未改善（mean +0.001→-0.000），max 持平 ~+0.05。
- 经验池增长（exp_pool 0→9845c）但候选质量平台化。

### 4. 选择口径隐患 (发现)
- RunF select 中 n00001 (S0 根) delta_vs_S0 = -0.033 ≠ 0 —— S0 节点被第一轮进化后的 baseline 重评，与初始 S0 口径不一致。
- → 跨 run/跨 checkpoint 比较须固定 baseline，否则 S0 自身都"变差"。

## 协同改进方向 (不在 Test 调参, 仅研究建议)
1. **算子平衡**: 强制 overlay/expand 最低配额 (如每轮 ≥1 overlay + ≥1 expand), 增候选多样性。
2. **经验→生成的反馈闭环**: 当前经验池增长但未选择性用于生成; 可让 rewriter 按失败类型路由到对应经验 (经验-失败对齐)。
3. **选择 baseline 统一**: 所有 checkpoint 用同一冻结 S0 baseline 计算 delta, 杜绝 n00001=-0.033 类口径漂移。
4. **小效应量问题**: 候选效应量 ~+0.05 < CI 分辨率 → 要么增大 eval 集/重复, 要么接受"单候选不晋升、需组合多候选叠加"。

## 状态
离线研究完成, 结论写入本文档。**未改运行代码**; 上述方向待用户决策是否在下一阶段实现。

---
name: crossmodel-livemath-s0-baseline-20261214
description: 跨模型 LiveMath S₀ 基线对比 — Flash V4.1 Thinking 全0(全截断) vs GLM-5.2 Non-thinking 0.202(20/71通过); GLM LiveMath 有健康基线可进化
metadata:
  type: project
---

# 跨模型 LiveMath S₀ 基线对比 (2026-12-14)

同一 LiveMath select71 (livemathematicianbench_1-3-6_seed42, k=3, seed=0):

| 模型 | 配置 | S₀ mean_pass | 作答情况 |
|---|---|---|---|
| **Flash V4.1** | Thinking, effort=5, 32K | **0.000** | 全 length 截断, content 空 (6题 probe + 完整 failure-evo 87次采样 100% 截断) |
| **GLM-5.2** | Non-thinking, 16K | **0.202** | 51全错/6×0.33/5×0.67/9全对 — 完整 71 题 |

证据:
- Flash: `docs/weekend_report_stage1_flash_20261211.md`
- GLM S₀ cache: `outputs/xmodel/glm-5.2_s0_20261210_092707_ABORTED_RPMconflict/run_20261210_092709/s0_cache.json` (完整 71 题, manifest n_items=71 k=3 seed=0; run 后续因 RPM 冲突中止但 cache 本身完整)

## 关键含义
- **Flash 的"零作答"是模型特性 (推理长度 vs 预算), 非 Skill 问题** — GLM 同数据集能答 20%。
- **GLM LiveMath 有健康基线 (0.202), 可支撑正式 v2-full 进化测 Δ** — 不像 Flash 全 0 无法度量。
- 论文价值: 同一基准, Flash 全截断 vs GLM 可答 → 强"模型能力差异"论据; 跨模型 Skill 进化在 GLM 上可观测。

## 关联
- [[runF-flash-thinking-direction-20261210]] (Flash 全0)
- Stage 4 跨模型准备: `scripts/runF_crossmodel_launch.sh glm-5.2`

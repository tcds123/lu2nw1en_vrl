---
name: evolver-ar-stageD-ar2-20261225
description: Evolver-AR Stage D结果(AR1未晋升67/159)和AR2候选生成(aa74b5c9)
metadata:
  type: project
---

# Evolver-AR Stage D + AR2 生成 (2026-12-25 19:30)

## AR1 Val53 完整结果

- **AR1 = 67/159, mean=0.4214** (vs 父本 75/159, mean=0.4717)
- **完整性校验通过**: 53唯一题号 + 159有效采样 + n_pass与samples一致 + 0 infra_fail
- **Stage D 配对**: Δ=-0.0503, CI[-0.1258,+0.0252], MetaΔ=-0.0988, NormΔ=0.0000
  - 救回4题, 回退8题, 截断10/53
  - **AR1 未晋升** (67 ≤ 75)

## AR1 失败分析

AR1 的 Procedure M (meta-detection) 反而让 Meta 题变差 (Δ=-0.0988), Normal 题持平。
说明 AR1 对 meta-option 的处理策略过于激进——把不该选 meta 的题也选了 meta。
诊断的6类问题中, "meta-option rule inverted" 的修订方向可能过度修正了。

## AR2 候选生成

- **AR2**: candidate_AR2.md, SHA=aa74b5c9, 6082B
- 从父本 E (a650639fd7) 重新出发, 复用 Train18 诊断, 用任务书 §3.3 修订 prompt
- 与 AR1 不同 (same=False), diff 54 行
- AR2 的 Procedure M 更谨慎: 先检查 literal statement 是否 present and correct, 再决定选 meta
- 修复了 403 鉴权错误: 脚本需加载 flash_env 环境变量 (从 yaml 读 API key)

## 修复的 bug

1. **stageD_eval.py SPLIT 拼写**: `livemathmaticianbench` → `livemathematicianbench` (少e)
2. **AR2/Append 脚本 403 鉴权**: 未加载 flash_env.sh, 添加 yaml 读 key + 环境变量
3. **offline_stats token 字段**: samples.jsonl 用 `completion_tokens` 非 `n_completion_tokens`

## 待启动 (分类器恢复后)

1. AR2 Val53×3 评测: `bash scripts/flash_study/start_ar2_eval.sh`
2. 补全编排器: `bash scripts/flash_study/start_orchestrator.sh`
3. AR2 评测完成后 → 完整性校验 → Stage D → 决策 (晋升则Test106+消融, 否则保留父本)

参见 [[weekend-livemath-takeover-20261225]] 和 [[evolver-ar-diagnose-revise-20261225]]。

---
name: overnight-phase2-status-20261222
description: 整夜编排Phase 2 Pro三臂状态快照(18:08) — Flash完整结论已落盘, Pro S0运行中(慢推理), 报告骨架已填充
metadata:
  type: project
---

# 整夜编排 Phase 2 状态快照 (2026-12-22 18:08)

## ✅ Phase 1 Flash: 完整结论已落盘
- 交互报告: `outputs/flash_thinking_study_20261216/audit/interaction_report.json`
- 完整结果: [[flash-interaction-results-20261222]]
- 报告骨架已填充: `docs/flash_thinking_research_report_skeleton.md` (摘要/§5.2/§8/§10)
- 初步点估计: [[flash-on-off-preliminary-20261222]]

核心结论:
1. Skill Evolution 在原生 Thinking 模型仍有效 (SkillOpt +0.170, Evolver +0.110, CI>0)
2. Skill 与 Thinking 增强 (非替代): interaction +0.044/+0.066
3. 优化收益全来自 Meta 题 (Meta Δ+0.28~0.38显著, NonMeta ≈0)
4. SkillOpt 全预算优于 Evolver

## 🔄 Phase 2 Pro: S₀ 运行中 (17:55 起)
- Pro S₀: 1/106 (PID 103469, --thinking on, reason_chars=37984 确认 Thinking 开)
- Pro 推理慢 (32K + Thinking ON + k=3), 预计 2-3h/臂
- 后续: 2b SkillOpt → 2c Evolver → 2d test106 统一评估 (编排器自动驱动)
- Pro 脚本已修复 thinking patch (Bug 4, 详见 [[overnight-launch-prep-20261222]])

## ⏳ Phase 3 GLM / Phase 4 跨模型: 排队
- GLM 脚本已修复 (stream + thinking-off patch, 顺序正确)
- 跨模型分析脚本就绪 (crossmodel_analysis.py)

## 运行中进程
- overnight_orchestrator: PID 56558 (Phase 2)
- Pro S₀ eval: PID 103469
- Monitor: bf3ffr249 (盯 Pro 阶段切换)

## 注意
- Pro S₀ 推理慢是预期行为, 非卡死 (进程活着, trace 落盘)
- 4 个关键 bug 已修复并记录 (docs/phase2_issues.md)
- 不停已授权的后台实验

## Pro S₀ 完成 (23:52) — 关键发现
- Pro S₀@32K: mean_pass=0.2987, trunc=47/106(**44%**), reason_chars mean=255K
- **反直觉: Pro@32K 反而低于 Flash@32K (0.299 vs 0.355, Δ-0.057)**
- 根因: Pro 推理极长(mean 255K chars), 32K预算下44%截断(vs Flash 20%), 大量题推理未完成即被截断
- 含义: 模型更强≠同预算更好; Pro的长推理在有限预算下反而吃亏; Pro需要更大预算(64K+)发挥优势
- 2b SkillOpt 已启动 (23:52), 正在跑 BASELINE(val53)

---
name: weekend-livemath-takeover-20261225
description: 周末LiveMathBench自主实验接管状态——编排器、AR1评测、完整性校验、决策树实现
metadata:
  type: project
---

# 周末 LiveMathBench 自主实验接管 (2026-12-25)

## 接管决策

用户任务书 `Agent-B_LiveMathBench_Weekend_20261226-27.md` 要求 48h 自主执行。
接管时核查发现旧链脚本 PID 14699 (`run_evolver_ar_stageDE_chain.sh`) 在等 AR1 Val53 达 53 行触发 Stage D, 但缺完整性校验。经用户授权, **停用旧链调度器 14699**, 由新补全编排器 (`weekend_complement_orchestrator.py`) 统一接管。保留求解器 PID 25819 (AR1 Val53) 和 PID 91404 (Pro Evolver) 不中断。

## 关键路径

- **W 目录**: `outputs/weekend_20261226/livemath/` (manifest/state/events/STATUS/RUNBOOK/reports/freeze)
- **T₀**: 2026-12-25 17:44, **截止**: 2026-12-27 17:44 (48h)
- **父本**: a650639fd7.md (SHA=37d2bfcc), Val53=75/159 (mean=0.4717)
- **AR1**: candidate_AR1.md (SHA=2071eb06, 6953B), Val53 评测中 (42/53, n_pass=49, trailing parent)
- **晋升阈值**: n_pass > 75 (strict integer /159), 最低 76/159
- **完整性校验**: `evolver_ar_integrity_check.py` — 53唯一题号 + 159有效采样 + n_pass一致 + 无infra_fail (已离线验证通过)

## 已实现脚本

1. `weekend_complement_orchestrator.py` — 唯一调度者, 完整性校验→StageD→决策树→AR2/消融/终评/统计
2. `evolver_ar_integrity_check.py` — Stage D 前强制校验
3. `evolver_ar_generate_ar2.py` — 从父本E重新出发, 复用Train18诊断
4. `evolver_ar_append_ablation.py` — Append消融对照 (仅追加不修改)
5. `weekend_offline_stats.py` — 从samples重建配对/分层/截断/预算表格
6. `weekend_final_report.py` — WEEKEND_REPORT.md 生成

## 103条samples来源澄清

用户要求核查 103条samples 中额外7条来源。核查结果: AR1 评测并发进行, samples.jsonl 逐采样写, jsonl 等每题 k=3 全部完成才写一行。多出条目是**正在进行的题的部分采样**, 非重复/错误。n_pass(jsonl) vs em(samples) 逐题一致 (0 不一致)。

## 待办

- 启动补全编排器后台 (分类器恢复后)
- AR1 达 53 行 → 完整性校验 → Stage D → 决策树
- GLM 冒烟测试 (低优先, 共享配额)
- 离线统计 + 论文表格 (主实验有结果后)

参见 [[evolver-ar-diagnose-revise-20261225]] 的 Stage B+C 诊断结果。

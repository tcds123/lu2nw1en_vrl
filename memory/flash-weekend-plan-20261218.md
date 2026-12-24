---
name: flash-weekend-plan-20261218
description: 周末自主执行计划 (12-18→12-21) — Evolver iter2完成→三臂统一评估→报告→跨模型扩展(Pro/GLM)
metadata:
  type: project
---

# Flash Thinking 周末自主执行计划 (2026-12-18 → 12-21)

## 状态 (截至 12-18 17:30)
- SkillOpt ✅ 完成 (test106=0.5566)
- Evolver 🔄 iter1 全部判定完成 (TREE-BEST=a650639f), 正在做 global rescore 收尾, iter2 未启动
- 统一评估基础设施 ✅ 已准备: unified_eval_3arm.py + launch_unified_eval.sh + unified_eval_summary.py
- 主计划文件: `docs/flash_weekend_plan_20261218.md`

## Phase A: Evolver 运行 (进行中)
- 等 iter2 完整结束 (~40h, 预计 12-20 上午)
- 冻结最终 evolved skill (TREE-BEST iter2)
- 不提前冻结, 不改协议

## Phase B: 三臂统一评估 (Evolver 完成后自动衔接)
- 9 配置: {S₀, SkillOpt, Evolver} × {16K, 32K, 64K} × test106 × k=3
- 脚本: `bash scripts/flash_study/launch_unified_eval.sh --resume`
- 断点续跑: --append 跳过已完成题
- 预估: ~1 天 (9 × 106 × 3 = 2862 calls, 但 S₀@32K 可复用 RQ2 数据)

## Phase C: 结果分析 + 报告
- 汇总: `python scripts/flash_study/unified_eval_summary.py --base outputs/.../unified_eval`
- 报告: `docs/flash_thinking_research_report.md`

## Phase D: 跨模型扩展
- 修正 EVAL_DEADLINE_S (5400s → None/大幅提高)
- DeepSeek-Pro: 从 S₀ 独立完成 SkillOpt + Evolver + 统一测试
- GLM-5.2: 同上
- V3.2: 视进度
- 重点: Evolver 跨模型有效性、稳定性、计算效率

## 无人值守规则
- Monitor 每 30min 检查, 到期自动 re-arm
- Evolver EXITED → 自动提取 skill → 启动统一评估
- 临时故障自动重试, 断点恢复
- 持续停滞/协议异常 → 保留现场 + 报告

## 关键产物路径
- 统一评估脚本: scripts/flash_study/unified_eval_3arm.py
- 启动器: scripts/flash_study/launch_unified_eval.sh
- 汇总: scripts/flash_study/unified_eval_summary.py
- 统一评估输出: outputs/flash_thinking_study_20261216/unified_eval/

关联: [[flash-skillopt-arm-20261218]] [[flash-verify-candidate-a650639fd7-20261217]] [[flash-rq1-stage-profile-20261216]] [[flash-rq2-budget-sweep-20261216]]

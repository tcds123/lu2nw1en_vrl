# 长任务运行登记表 (long-running runs)

> 2026-12-14 事故教训: GLM-5.2 NB 正式 run (PID 71128, 启动 09:32) 因随宿主机/监控中途中断而死亡,
> 停在 iter1+iter2 两个候选评估点后 (budget_ledger 10:39Z 后无更新), 无人发现。**以后所有超出单次会话的
> 长任务必须登记于此并定期 `pgrep` 核验。**

| 启动时间 | 任务 | 输出目录 | 状态 |
|---|---|---|---|
| 2026-12-15 ~09:00 | V3.2 Thinking 6 题门禁 | `outputs/xmodel/thinkgate/v32_D_20261215.jsonl` | 完成: 5 stop/1 length, 2/6 正确 |
| 2026-12-15 ~08:57 | V3.2 13 题重测 | `outputs/xmodel/thr_v32_*` | 完成 (14 题 / 1 个连接错误, 无系统截断) |
| 2026-12-15 09:49 | GLM-5.2 NB S₀ 65 题 (v3_glm_s0) | `outputs/overnight_thinking_20261215_glm/s0/s0_results.jsonl` | 完成 65/65, pass 0.169 |
| 2026-12-15 11:09 | **V3.2 S₀ 臂 65 题 (select71 全量, k=1, 32K, reasoning_effort=high)** | `outputs/overnight_thinking_20261215/s0/` | **运行中** (每请求 ~100-250s) |
| 2026-12-15 11:12 | **V3.2 Evolver smoke2** (train_n=2, probe=55, 修复 stage/skill_hash 记录) | `outputs/overnight_thinking_20261215/evolver_smoke2/` | **运行中** |
| 2026-12-14 (overnight) | Thinking 可用性验证 (V3.2/GLM/Flash) | `outputs/xmodel/` | 见 `docs/overnight_thinking_research_report_20261214.md` |

## 事故记录
- **2026-12-14 GLM-5.2 NB 正式 run 中断**: iter1 TREE-BEST Option Comparison +0.230 CI+0.131 (vsG), iter2 进行中死亡。
  gate_trace 有 4 行。**用户 12-15 决定不再重跑 GLM NB 正式 run** (Thinking 线已转移)。
- **2026-12-15 11:1x**: SkillOpt smoke2 (PID 71422) 手动停止 — SkillOpt 臂已证明端到端可跑 (baseline+rollout+optimizer 快路径均已验证), 为让 S₀/evolver 获取 RPM, 停止; 正式臂待 S₀ 完成后启动。
- 2026-12-14 手动停止 PID 380 (`xmodel_evolver_pro_launch.py --train-n 70`): DeepSeek-V4-**Pro**, 不在当晚授权模型内, 且共享 DeepSeek 路由。
- **2026-12-14/15 环境中断**: 会话期间宿主机/监控曾多次中断 (19:00 恢复, 约 09:00 前又出现一次), 期间启动的 probe 进程被杀。
  恢复机制: 所有请求立即落盘 jsonl (追加写), 重启后按已完成 qid 去重续跑。

## 2026-12-15 用户口径 (科研主线)
- 不因"历史 V3.2 可能本来就在 Thinking"而悲观或取消新实验: **新实验 = 明确开启+完整记录推理证据的独立正式实验**。
- 历史推理证据缺失如实记录; 重测改善可来自采样波动/均值回归/预算/部署变化, 不反推历史状态。
- 门禁放宽: 部分截断可接受, 有正常作答+可区分信号+可靠评估即可启动。
- 目标: 尽快冻结 V3.2 或 Flash 配置, 跑 S₀/Evolver/SkillOpt 三臂。

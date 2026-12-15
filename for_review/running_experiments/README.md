# running_experiments/ — 当前运行中实验（快照 2026-12-15，结果未冻结）

> ⚠️ 这些实验**正在运行**，本目录仅含快照时刻已落盘的部分产物，**不完整**。勿据此下结论。
> 完整登记表见 `REGISTRY.md`。进程快照见 `PROCESS_SNAPSHOT.txt`。

## 进行中的实验

| 实验 | 目录 | 状态（快照时刻） | 已落盘产物 |
|---|---|---|---|
| V3.2 S₀ 臂（select71 全量, k=1, 32K, reasoning_effort=high） | `v32_s0_arm_partial/` | 🟡 运行中 | manifest + s0.log（65/71 请求已发） |
| V3.2 Evolver smoke2（train_n=2, probe=55） | `v32_evolver_smoke2_partial/` | 🟡 运行中 | manifest + requests_summary + log |
| GLM-5.2 NB S₀（65 题） | `glm_nb_s0/` | ✅ 完成 | s0_results.jsonl（pass 0.169） |
| GLM-5.2 NB 正式 v2-full（PID 108514） | — | 🟡 运行中（25.7h+） | iter1 4 候选 +Δ, iter2 运行中（用户决定不再重跑） |
| Pro evolver（PID 65519, train-n=70, iters=1） | — | 🟡 运行中（6.7h） | — |

## 事故教训
2026-12-14 GLM NB 正式 run 曾因宿主机中断静默死亡（gate_trace 仅 4 行），无人发现。此后所有长任务必须登记（`REGISTRY.md`）并定期 `pgrep` 核验。详见 `REGISTRY.md`。

## 三臂实验目标（未完成）
V3.2 Thinking 三臂正式实验（S₀ / Evolver / SkillOpt, select71→test106）— 对应论文"Thinking 下进化"主表。当前仅 S₀ 臂 + evolver smoke 运行中，正式三臂待 S₀ 完成后启动。

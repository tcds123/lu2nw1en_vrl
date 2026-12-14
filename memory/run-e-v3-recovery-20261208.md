---
name: run-e-v3-recovery-20261208
description: Run E 正式收尾 — v2→v3 同链, 70,136 calls, 终局G=G₄(cbab480ae4) L2复用+0.94pp(medium); Iter3部分未补; v3源码已 tag 保护; 搜索无全局晋升但瓶颈待研究
metadata:
  type: project
---

# Run E v3 重启后恢复核查 (2026-12-08, 0 API)

环境重启后核查, 未启动任何真实 API。结论: **Iter1/2 完整, Iter3 已跑约 3.25/4 轴, 无全局晋升, 最终 G 仍为 G₄=cbab480ae4。v3 源码盘上已丢失(仅 git 可达), 引擎无树状态持久化 → 无法真正断点续跑。**

## 进程 / 环境
- 无存活 evolver 进程 (仅 jupyter)。v3 非“崩溃”, 是**环境重启连带终止**(ledger 最后写 12-08 17:34 CST / run.log 15:52)。
- 5 个 `/tmp/livemath-*` worktree 目录全部 MISSING (prunable)。`git worktree prune` 会清掉其 reflog → v3 commit 将不可达。

## 源码恢复 (关键保护动作)
- v3 commit `56e4602` (branch 未引用, 仅 `/tmp/livemath-b11-v3-fixed` reflog 引用)。
- v3 实际文件 = `rl/train/verl1/skill_evolution/skill_evolver_math_e.py` @ 56e4602, sha256 `306bae1a…` ✅ 与 manifest.py_sha256 一致。
- **盘上现文件 (7edd2bd7…) 不是 v3** — 比 v3 老(-152/+221 行), 未提交(在 gh 修改列表里)。
- `for_review/code/` 副本亦不符 (7edd2b…)。两副本均非 v3。
- 已加保护: `git tag -a protect-livemath-v3-56e4602 56e4602` (既存于 history 且标签可达; 恢复源码: `git show protect-livemath-v3-56e4602:rl/train/verl1/skill_evolution/skill_evolver_math_e.py`)。

## 实验产物 (完整, 在 outputs/, 未提交但端到端存在)
`outputs/livemath_runE_v3_warm_20261207_161243/run_data/run_20261207_161245/`:
s0_cache, tree_iter1/2, archive_iter1/2, best_skill_iter1/2(与 G₄ 逐字节相同 — 无晋升), gate_trace(51行), evolver_log(Iters1–2 + 12-08 诊断段), budget_ledger。
Run E v2 保护备份完整: `outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/` (G0–G4 + 全部 csv/json)。

## 终点判定
| 项 | 值 |
|---|---|
| 完整轮 | Iter1 (7.3h), Iter2 (9.5h) — 均 KEEP-PARENT/无 TREE-BEST, best_val_delta=0 |
| Iter3 | 部分: OC/TP/HY/Meta Strategy 各已评 (15候选), 全部 KEEP-PARENT; 最后 Meta Strategy 分支在候选评测中途被切断 |
| 最终 G | 仍是 G₄=cbab480ae4 (warm start 起点) — 整条 v3 0 次全局晋升 |
| 候选证据 | 49 条候选, 22 条 val_delta>0, **0 条 ci_lower≥0** |
| 累计预算 | v3 ledger 40,250 calls / 25.36h = **1,587 calls/h** (v2: 29,250/18.2h = 1,606/h); v3 可用 120,750 → 未触上限。⚠ 初版误记 “44 calls/h” 已修正 |
| Crossover | 0 次 (donor 需 val_ci>0, archive 全 ≤0 — 统计约束, 非 bug) |

## 恢复能力 (为何不能真正断点续跑)
- 引擎 `--resume`: resume_from = len(evolver_log.iters)=2 → 重跑 iter3..5, skill 起点取 best_skill_iter2 (=G₄)。**但树/leaf/archive/dynamic_registry 从 init_skill(G₄) 重建** (`_run_facet_tree`), 不持久化。Iter3 已做的 ~50% 会被重做。
- 无随机种子恢复 (S₀ 采样现场重算)。
- 依赖 v3 源码, 盘上已无 → 须先从 tag 导出并经 `.claude/worktrees/` 独立 worktree 运行 (勿用 /tmp)。
- 结论: 只能 “重跑 iter3 (再遇重启=Warm Restart)”, **没有无损 checkpoint 续跑路径**。

## 研究价值判断 (给“做减法”) — 2026-12-09 按用户裁决修正

**正式收尾 (2026-12-09 用户裁决)**: 不补 Iter3, 不启 Iter4/5, 不新 Warm Restart。Run E v2→v3 记为同一条研究链 (v2 完整 1.4 轮因 API 停滞中止 → v3 Warm Restart 完成 2 轮+Iter3 部分 → 环境重启终止)。
- 累计成本: **29,250 (v2) + 40,250 (v3) + 636 (G₄ L2) = 70,136 calls**。
- 终局 L2 复用 (已核对一致): `outputs/g4_L2_eval_20261207_175750/G4_L2_results.json`, test106, k=3, seed=0, paired, coverage 106/106; Δ=+0.94pp, CI_lower=−4.40 (medium); L3 meta 46: +9.4pp (CI +1.4), non-meta 60: −5.6pp (CI −13.3)。

**客观结论 (不写成“搜索有效/门控过严”的确定性证据)**:
> 当前算法经过大量搜索仍无全局晋升。候选生成、选择政策与组合机制的有效性尚未得到充分验证。Crossover 受 donor 资格约束未激活。具体性能瓶颈仍待研究。
- 22/49 候选 Δ>0 只是 44.9% 的正向点估计，**不能**证明生成质量良好，也**不能**证明存在被 CI 错拒的真实收益。
- “固定 S₀ 统一 fitness” 是**待研究的设计假设**，不是已验证的方案。

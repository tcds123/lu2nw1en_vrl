# LiveMath — Skill Evovler 版本溯源与保护 (2026-12-09)

本目录只放**实际运行过的精确源码副本**与版本映射。算法设计对比见 `docs/` 主文档。避免重复建档。

## 源码版本落地 (可长期恢复, 不依赖 /tmp worktree)

`skill_evolver_math_e.py` 是 LiveMath（数学线）evolver 的主体文件。

| 版本 | 来源 | sha256 (前12) | 说明 |
|------|------|---------------|------|
| Original | `main` branch (commit 53a9945) | `5580559e287e` | 原始设计: GEPA 种群 + 帕累托 + 失败驱动**局部 patch** (锚定当前 skill) + 慢更新; 机制 1–5 |
| Full Redesign v3 | commit `56e4602` (tag `protect-livemath-v3-56e4602`, branch `protect/livemath-v3-56e4602`) 中的 `rl/train/verl1/skill_evolution/skill_evolver_math_e.py` | `306bae1afee7` | B11+B12 修复后的 facet_tree 版, 实跑 SHA 即 v3 实验 (`manifest.py_sha256` 一致) |
| (盘上未提交旧件) | 工作树 | `7edd2bd7bddb` | e-corrected / for_review 旧副本, **非 v3**, 仅供参考 |

### 本环境实际 v3 源码

`for_review/versions/livemath_runE/skill_evolver_math_e_v3_56e4602.py` — 与 `306bae1a…` 字节一致。
恢复另两种方式:
```
git tag protect-livemath-v3-56e4602          # 本地 tag
git branch protect/livemath-v3-56e4602       # 本地 branch
git show protect-livemath-v3-56e4602:rl/train/verl1/skill_evolution/skill_evolver_math_e.py
```
> ⚠ 远端 `origin` push 在 2026-12-09 因 HTTPS 挂起未完成 (远端无该 branch); 远端不在时此目录副本 + 本地 tag/branch 是主要保障。

## 运行配置 (v3 实跑, 取自 evolver_log.args)
facet_tree, bootstrap, global_inherit, dynamic_registry, pool_filter, paired_rescore, rescue_on_reject,
veto_upper_bound, veto_skip_n1, facet_group_admit, subset_admit, expand(2), facet_adaptive, merge_prune;
**关闭**: strengthen=False, crossover=True 但 **xo_multiparent=0** (→crossover 无 donor, 未触发);
K=4, eval_k=3, train_n=18, n_parallel=4, iters=5, donor_topk=1, xo_pair_retries=0.

## 产物位置 (长存)
- v3: `outputs/livemath_runE_v3_warm_20261207_161243/` (tree/archive/best_skill/gate_trace/evolver_log/ledger)
- v2 保护全量: `outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/` (G0–G4 + csv/json)
- G₄ 终局 L2: `outputs/g4_L2_eval_20261207_175750/G4_L2_results.json` (复用, 不重测)

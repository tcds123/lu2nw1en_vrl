# 算法规范 → 代码 → 测试 对应表 (B7–B11 第三阶段, 2026-12-03)

语义依据: `docs/skill_evolver_algorithm_spec_v1.md` (v2 冻结规范) + `docs/b7_b11_design_freeze_20261201.md` §11.
真入口测试: `rl/train/verl1/skill_evolution/_cases_facet_tree_real_loop.py` (夹具 `_test_facet_tree_real_loop.py`).
**状态口径**: `真入口` = 经完整 `_run_facet_tree` 主循环; `函数级` = 直接调用真实函数 (非 helper 逻辑复刻);
`局部` = 仅测纯函数.

## 1. 不变量 (I01–I10)

| ID | 语义 | 代码 | 真入口测试 | 状态 |
|----|------|------|-----------|------|
| I03 | 无关局部编辑不得丢弃已晋升模块 | `facet_edit_guard` 段级校验 | `test_facet_edit_guard_integrity.py` (11) | 局部 |
| I04 | 全局晋升基于正确 incumbent 的配对评估 | `_op_compete` (每次竞争读 `best_skill` 重锁) / facet 批末 `_incumbent_locked_skill` | T_g_lock, T1, T3, T_overlay, T_crossover | 真入口 |
| I06 | 合法失败类别不被硬编码永久禁用 | `find_uncovered_type_for_expand` (meta-skip 属 v2 O02 未迁移范围) | 未覆盖 | 缺口 |
| I07 | 搜索反馈只来自优化数据 | `probe_items` / `diag_items` 传入路径 | 夹具以固定题集 | 真入口 |
| I08 | 可恢复可审计 | `evolver_log` / `gate_trace` / `archive_iter{t}.json` | 未覆盖 (resume 见缺口) | 缺口 |
| I09 | admission ≠ promotion | `archive.append` 与 `_op_compete` 分离 | T_overlay (admitted=Y, became_best=N 场景) | 真入口 |

## 2. 评估与晋升 (§5.1, B7–B11)

| 能力 | 语义 | 代码 | 真入口测试 | 状态 |
|------|------|------|-----------|------|
| 统一证据 | 候选/reference/协议/题集/状态绑定 | `build_report` / `_paired_diff_report` / `_interactive_report` | Q10, T8 | 局部+真入口 |
| 叶更新 | 只消费 vs 锁定 L 的 COMPLETE 证据 | facet_edit `leaf_rep` → `_report_passes` | T1(paired), T2 | 真入口 |
| 全局晋升 (facet) | 批末唯一赢家, 对锁定 G | `_incumbent_locked_skill` + `_cand_g` | T1, T3, T4 | 真入口 |
| G 锁定时机 | 每个竞争批次锁定当时最新已提交 G | `_op_compete` 重锁 + 每轮 `op_state.clear()` | T_g_lock (facet 60→64 / overlay vs 64 / expand 66 不覆盖 68) | 真入口 |
| Overlay | vs G 竞争 | `_op_compete("overlay")` | T_overlay (正/负) | 真入口 |
| Crossover 2p | vs G 竞争 (paired 不再读 S₀) | `_op_compete("crossover")` | T_crossover (G 64→68) | 真入口 |
| Crossover MP | 同上 | 同上 | 未覆盖 | 缺口 |
| Strengthen | 同上 | `compete=_op_compete` 注入 `_run_strengthen` | T_strengthen | 函数级 |
| Expand | 同上; 无跨参考饱和门 | `_op_compete("expand")` | T_expand, T_g_lock | 真入口 |
| E Prune | 同上 (删除 floor) | `_op_eval_report`+`_op_commit` (math_e) | T_prune (正/负) | 函数级 |
| 历史增量门槛 | 不得作为晋升条件 | 全部删除 (`>best_val_delta` / `-floor`) | T1 修复前后对照 | 真入口 |

## 3. 消费者迁移 (§9)

| 消费者 | 实现 | 测试 | 状态 |
|--------|------|------|------|
| donor 排序 | `select_section_donors`/`select_donors_directed` + `_donor_ref_ok` | 未覆盖 | 缺口 (见 §4) |
| 父本采样 | `sample_mutation_parent` 池限 `_donor_ref_ok` | 未覆盖 | 缺口 (见 §4) |
| archive admission | `admission_filter` 用 vs-L 决策口径 delta | 未覆盖 | 缺口 |
| type_best_delta | 键含 reference; 仅展示 | T_expand | 真入口 |
| rescue floor | 随算子迁移删除 | — | 完成 |
| 动态新叶/resume | 未改 | — | 缺口 |

## 4. Archive / Donor 遗留政策 (当前实现, 待 Codex 复审)

| 问题 | 当前实现 | 说明 |
|------|---------|------|
| 历史节点是否保存 | 是, 全部保留 (`archive` 只增不删, 含 evidence=None 的旧节点) | 未删除任何旧内容 |
| 历史节点是否具竞争证据 | 无 evidence 字段的节点不参与跨 reference 排序/采样 | 不伪造 evidence |
| 是否具父本采样资格 | 仅 `_donor_ref_ok` (evidence 完整) 的节点 | **收窄**: 旧节点/根叶不再被采样为父本 |
| 不同 reference 组如何选择 | 组内按 val_ci; 组间**未定义**, 当前退化为"evidence 自洽者都参与" | 需复审给出组间规则 |
| 搜索空间影响 | donor 池、父本采样池收窄; 晋升路径不受影响 | 如实记录 |

## 5. 剩余缺口汇总

1. Crossover MP 无真入口用例; Strengthen/Prune 为函数级用例.
2. donor/父本采样/admission 消费者无针对性测试; 组间规则未定义.
3. I06 (meta-skip) 与 O03/O06 (动态 facet / 合并淘汰) 属 v2 规范范围, 不在 B7–B11 内.
4. resume 未持久化 ComparisonReport 口径.

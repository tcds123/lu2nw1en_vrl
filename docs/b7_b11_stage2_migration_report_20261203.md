# B7–B11 第二阶段: 全部算子与消费者迁移报告 (2026-12-03)

依据: `docs/skill_evolver_algorithm_spec_v1.md` (v1 冻结规范) + `docs/b7_b11_design_freeze_20261201.md`
§11 Q1–Q7 (用户 2026-12-02 冻结). 基线: `e64aabd`; 工作树 `b11-impl-v2`; 零真实 API.

## 1. 统一竞争契约

每个候选的证据为 `ComparisonReport` (skill_evolver_math.py), 绑定 candidate / generation_parent /
actual_reference / locked_leaf / locked_global / protocol / score_kind / expected_qids / valid_qids /
coverage / delta / ci_lower / evaluation_status.

- `_report_passes(r)`: COMPLETE 且 delta>0 且 ci_lower>0. **不再比较历史增量** (删除 `>best_val_delta` 及 `- floor`).
- `report_for(reports, target)`: 只接受 `actual_reference_hash == 锁定身份` 的 COMPLETE 证据; 否则 MISSING/INCOMPLETE/MISMATCH.
- 证据来源:
  - paired: `_paired_diff_report` (同批配对, 逐题差重算 CI).
  - non-paired: `_interactive_report` (Q2=A, 候选与 reference 均对同一 S₀ 快照逐题评估, 差值重算 CI).
- G = 批次开始时**实际已提交**的全局最佳 Skill (`_incumbent_locked_skill` / `op_state["G"]`), 不是候选重组体.

## 2. 算子迁移 (7/7)

| 算子 | 原缺陷 | 现实现 |
|------|--------|--------|
| facet_edit 叶 (B8) | `val_delta > leaf.val_delta` 跨参考 | vs **锁定 L** 的 `leaf_rep` → `_report_passes` |
| facet_edit 全局 (B7/B9) | `>best_val_delta` + 循环内更新 (同批重复提交) | 批末对 **锁定 G** 唯一赢家 (`_cand_g`), 单次提交 |
| overlay (B7) | `od > best_val_delta` + rescue floor | `_op_compete("overlay")` → vs G |
| crossover 2p (B7/B11) | paired 仍读 S₀; `>best_val_delta` + floor | `_op_compete("crossover")` → vs G |
| crossover MP (B7/B11) | 同上 | 同上 |
| strengthen (B7/B11) | 同上 (独立函数) | `compete=_op_compete` 注入 → vs G |
| expand (B7/B10) | `>best_val_delta` + floor; 饱和门读异参考历史增量 | `_op_compete("expand")`; 饱和判据删除 (仅保留"所有合法类型已有段"入口) |
| E Prune (B7) | `_pd > best_val_delta - 0.05` | vs 本轮起始 G 的 `_op_commit` (skill_evolver_math_e.py) |

`_op_compete` 每次调用只提交一个候选 (逐候选 vs-G 评估); 同轮多个算子赢家按出现顺序各自重新评估
对**当时** G 的证据 (G 变化后重新比较, 符合 I04 "incumbent 变化后不用陈旧 CI").

## 3. 消费者迁移 (14 处, 见设计 §9)

| # | 消费者 | 迁移 |
|---|--------|------|
| 1 | facet_edit 叶替换 | vs-L report (P0) |
| 2 | facet_edit 全局 | vs-G report + 一批一赢家 (P0) |
| 3 | overlay 晋升 | vs-G report (P0) |
| 4 | crossover 2p | vs-G 评估 + report (P0) |
| 5 | crossover MP | 同上 (P0) |
| 6 | strengthen | 同上 (P0) |
| 7 | expand 晋升 | vs-G report (P0) |
| 8 | expand 饱和门 | 删除跨参考判据; `type_best_delta` 改键 `(target, ref_hash, proto, k)` 仅展示 (P0) |
| 9 | E Prune | vs-G report (P0) |
| 10 | donor 排序 | `_donor_ref_ok` 只允许 evidence 自洽节点; 组内按 val_ci, 组间不混排 (P1) |
| 11 | Archive admission | pool_filter 质量关改用决策口径 (vs-L) delta (P1) |
| 12 | 历史父本采样 | `sample_mutation_parent` 池限定 `_donor_ref_ok` (P1) |
| 13 | rescue floor | 已随算子迁移删除; 不新增负增益/绕过整体 CI 的晋升政策 (Q6) |
| 14 | 动态新叶/resume | 新叶 = G 快照 (L==G 合法复用); resume 持久化口径见 §5 遗留 |

`_ArchiveNode.evidence = {ref, proto, kind, delta, ci}` 由本轮起写入; evidence=None 的旧节点不参与
跨 reference 排序/采样 (只作 keep-losers 素材).

## 4. 真实入口回归 (T1–T10, 零 API, `_cases_facet_tree_real_loop.py`)

夹具: 100 题逐题确定性评分 (Skill 内容唯一决定 tag → 固定通过集合); 未登记 Skill 直接报错;
记录实际 evaluator reference (`rr.reflog`); 修复前后同一数据、同一断言.

| 用例 | 修复前 (旧代码) | 修复后 |
|------|----------------|--------|
| T1 paired 50→60→64 | 第 2 步 B-vs-A +4pp/CI+0.01 被历史门槛 KEEP-PARENT | 连续晋升到 64% |
| T1 non-paired | 通过 | 通过 |
| T2 L=55/G=68/C=66 | — | 叶关系按 vs-L, 全局保持 68 |
| T3 L≠G non-inherit C=64 | 无 vs-G 证据 | 对锁定 G 合法晋升 |
| T4 同批单赢家 | n_parallel=1 单候选 | 单次 TREE-BEST |
| T5 后续 facet 用新 G | — | G 更新为最新已提交 |
| No-op 分目标 | 整候选跳过 | cand==L 只跳过叶路 |
| L/G 两路独立 | — | vs-G 证据 → 叶路 MISSING, 全局路可用 |
| T8 non-paired 逐题 CI | — | 真实 eval_on → delta+0.10, CI>0 |
| Q10 证据状态 | — | 覆盖不足→INCOMPLETE; 参考不一致→MISSING |

结果: **22/22 通过** (new mode). 既有套件全绿: e_corrected 27/0, guard 11/0, global_inherit 13/0,
bc 18/0, f0 8/0, budget 31/0.

## 5. 剩余旧字段读取位置与实际用途

| 位置 | 字段 | 用途 |
|------|------|------|
| 各算子 eval (H2) | `sp/od/xd/ed/sd/_pd` | LOST 灾难门 (`pass >= base_pass-0.06`) 与日志展示; 不参与晋升 |
| `_ArchiveNode.val_delta/val_ci` | — | 日志/诊断/存档; donor/采样已改为 evidence 门 + 组内排序 |
| `type_best_delta` | — | 仅 expand_event 日志 (键含 reference) |
| `admission_filter` spike 关 | `per_item` | 题级尖峰 (与 reference 无关, 题级信号) |
| resume | `best_val_delta` | 旧口径恢复; 新 comparison 口径见遗留 #3 |
| `_facet_non_native_s0_ratio` | — | 诊断指标 (S₀ 段占比), 非竞争 |

## 6. 缺陷关闭清单

- [x] B7 跨参考全局晋升门槛 (全部 7 算子)
- [x] B8 叶替换用 vs-G/历史值 (facet_edit 改为 vs-L)
- [x] B9 同批循环内更新导致重复提交 (批末唯一赢家)
- [x] B10 expand 饱和门跨参考历史增量
- [x] B11 paired ON 时 crossover/strengthen 读 S₀ 证据
- [x] donor 排序 / 父本采样 / archive admission 跨参考
- [x] rescue floor 跨参考 (随算子晋升迁移删除)

## 7. 遗留 (需独立复审决定)

1. donor 组间选择规则 (当前: 组内按 val_ci, 组间不混排 — 未定义跨组优先时退化为"证据自洽即候选") 需 Codex 评审.
2. `sample_mutation_parent` 依赖 `nd.evidence`; 旧 archive 中大量 evidence=None 节点不再被采为父本 (可能收窄探索).
3. resume/checkpoint 未持久化 ComparisonReport 的 reference/score_kind (P2, 设计 §9 #14).
4. v2 规范 T01–T08 中的 O03 (动态 facet 涌现) / O06 (合并淘汰) 不在 B7–B11 范围内.

---

## 第三阶段补充 (2026-12-03): G 锁定时机修复 + 全算子真入口验收

**G 锁定时机 (用户裁决)**: 锁定 = 每个竞争批次开始时**已提交的最新 G**, 非迭代起始 G.
- `_op_compete` 每次竞争前读当前 `best_skill`, 变化即重锁 (旧 reference 缓存不复用);
- facet_edit 批末全局竞争前重新锁定 `_incumbent_locked_skill`;
- 每轮结束 `op_state.clear()`, 下一轮按当时已提交 G 重建.
- 真入口验证 (T_g_lock): facet 60→64; overlay 对 64 评估 (非 50); expand 候选 66 不覆盖 68.

**新发现并修复的实现缺陷**:
1. `skill_evolver_math_e.py` 未导入 `_RefCache/_s0_sample_id/_op_eval_report/_op_commit` → Prune 分支运行时 NameError.
2. 夹具 `run_real_loop` 未恢复 `ev.run_one` / `_LLM["scn"]` → 跨用例状态泄漏 (crossover 偶发使用旧表).
3. 测试用例 t_expand_op 在 dict 参数之后再 `scn.iters=` 赋值, 覆盖场景首个 iter 的计划.

**真入口测试总计**: `_cases_facet_tree_real_loop.py` **40/40 通过** (连续 3 次稳定),
覆盖 T1(paired/non-paired) / T2 / T3 / T4 / T5 / T6 / T8 / T9 / T10 / G-lock / Overlay /
Expand / Crossover 2p / Strengthen / Prune. 既有回归: 27 / 11 / 13 / 18 / 8 / 31 全绿.

**对应表**: `docs/b7_b11_capability_mapping_20261203.md` (能力 → 代码 → 测试 → 状态 → 缺口)。

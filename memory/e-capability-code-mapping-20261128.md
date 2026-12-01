# E 八项算法能力代码映射与验收证据 (2026-11-28)

> 审计 skill_evolver_math_e.py (hash b9dd45ec) 确认每项能力在代码层实现且路径正确.
> "代码已实现" ≠ "真实已观察"; 真实证据由 analyze_e_capability_matrix.py 从 E full run 提取.

## 能力矩阵 (代码层映射)

| ID | 能力 | 代码位置 | 实现确认 | Mock验收 | 真实待观察 |
|----|------|---------|---------|---------|-----------|
| O01 | 覆盖诊断 | collect_failures L900, partition_diag L2628, branch_failure_types | ✅ 分支诊断子集+失败类型计数 | ✅ | E full gate_trace |
| O02 | expand攻meta(I06解除) | find_uncovered_type_for_expand L747, legacy_meta_skip默认False L769 | ✅ 默认不跳meta, --legacy_meta_skip才跳(B/D路径) | ✅50/50 | E full expand target=meta? |
| O03 | facet涌现 | facet_adaptive L3004, t>=2, len(leaves)<10, branch_axes coverage检查 | ✅ gen>=2+高频未覆盖→新搜索轴 | ✅ | E full facet_emergence记录 |
| O04 | 多策略竞争 | n_parallel L3082, cand_list L3096, gen_facet_candidates L3142 | ✅ N并发生成+各过guard+eval | ✅ | E full 多候选批次 |
| O05 | 跨轴继承(I03) | _inherit_active L3102, _dyn_reg L3122, best_node新段继承 | ✅ global_inherit+dynamic_registry: 非目标轴继承best含新段 | ✅ | E full DYN-REGISTRY标记 |
| O06 | 合并淘汰 | merge_prune L3662, t>=3 AND best_node.slots>=5 | ✅ 段数>=5后合并低贡献段+重评 | ✅ | E full merge_prune记录 |
| O07 | 组合overlay | select_section_donors L2478, carry-forward L1536-1558 | ✅ donor含expand新段, overlay携带不丢 | ✅ | E full overlay n_sections>4 |
| O08 | 统计门控 | bootstrap_ci_lower, pool_filter L378, veto, subset/group_admit | ✅ CI>0+三关pool_filter+veto+子集/分组救援 | ✅ | E full pool_filter per-gate |
| O09 | 累积 | archive.append L3245, global_inherit跨轮, archive跨iter | ✅ archive累积+global_inherit继承 | — | E full archive增长轨迹 |
| O10 | 自主发现 | failure_driven L1185, test-blind L65 (select=train+val71), 不注入结论 L1135 | ✅ 失败驱动+test不参与搜索+不注入SkillOpt | ✅ | E full 全程无人工注入 |

## 关键代码细节

### O02 expand 攻 meta (I06 解除, E 核心差异)
- L747 `find_uncovered_type_for_expand(counts, section_keys, legacy_meta_skip=False)`
- L769 `if legacy_meta_skip and lbl == meta_lbl: continue` — **legacy_meta_skip=True才跳meta**
- E launch 不传 --legacy_meta_skip → 默认 False → **expand 对 meta 判覆盖并生成候选**
- B/D 传 --legacy_meta_skip → True → 跳 meta (I06 死循环)
- Mock验收: E选meta(50%失败), B/D选Quantifier(6%) — 行为可区分 (I10)

### O05 dynamic_registry (I03 修复, E 独有)
- L3102 `_inherit_active = global_inherit`
- L3117-3122: 旧行为(D)只继承leaf拥有的轴; **E(--dynamic_registry)把best_node独有的已晋升新段也继承**
- 修复I03: expand长出的第5段晋升后, 后续facet_edit非目标轴不回退S0(继承best含新段)

### O03 facet_adaptive (涌现, E full 才开)
- L3004: `facet_adaptive and t>=2 and len(leaves)<10`
- 检查 branch_axes 覆盖: 高频失败类型未被现有facet覆盖 → 创建新搜索轴
- **独立于 O02 expand 路径**: 即使expand从未CI>0晋升, facet_adaptive仍创建meta搜索轴

### O06 merge_prune (合并淘汰, E full 才开)
- L3662: `merge_prune and t>=3 and len(best_node.slots)>=5`
- 依赖 O02 成功 (best_node需>=5段) — 若结构未生长到5段, merge_prune不触发
- 合并低贡献段 + paired重评 + CI>0才保留

## 验收状态
- Mock层: 50/50 全过 (acceptance_test_e.py)
- 真实API: 待 E full run (PID 34946) 完成后用 analyze_e_capability_matrix.py 提取

**关联**: [[run_e_implementation_design_20261127]] / [[skill_evolver_algorithm_spec_v1]] / [[weekend-summary-20261128]]

## 动态 registry 不丢失审计 (I03, 4环节验证)

| 环节 | 代码 | 保障 |
|------|------|------|
| 1. expand 新段进 best_node | L1544 best_node_slots[expanded_key]=body | best_node 5段 |
| 2. facet_edit 非目标轴继承新段 | L3122 _dyn_reg: _inh_slots[expanded_key]=best_node.slots[expanded_key] | _excluded=best独有段被继承 |
| 3. overlay carry-forward | L1558 assert expanded_key in ov_chk + L1559 assert len==5 | 新段不丢+5段不变式 |
| 4. resume 恢复 | tree_iter*.json 含 best_node.slots, prior末轮best | 5段状态可恢复 |

**结论**: I03 修复完整 — expand 新段在编辑/组合/恢复全链路不丢失.

## D 冻结配置预检 (2026-11-28)

| 配置 | D (skill_evolver_math.py) | E (skill_evolver_math_e.py) |
|------|--------------------------|----------------------------|
| global_inherit | ON (launch --global_inherit) | ON |
| dynamic_registry | OFF (B代码无此参数) | ON (W04) |
| legacy_meta_skip | 硬编码跳meta (L760 continue) | 参数默认False=攻meta (W05) |
| facet_adaptive | OFF (B代码) | ON (W06, full才开) |
| merge_prune | OFF (B代码) | ON (W07, full才开) |
| n_parallel | 4 | 4 |
| iters/calls/wall | 6/38644/25h | 6/60000/36h |

**D = B + global_inherit** (累积基线, 不攻meta, 不结构生长). **E = 完整算法** (攻meta+结构生长+涌现+淘汰).
D launch 脚本就绪, 用 B 代码 (skill_evolver_math.py) → 行为冻结, 与 E 独立.

## checkpoint 恢复测试 (I08, 2026-11-28)

**resume 恢复机制** (skill_evolver_math_e.py):
- L4393: 从 `best_skill_iter{last_t}.md` 读 init_skill (prior 末轮 best 文本, 含新段)
- L2906: `root_slots = facet_decompose(init_skill)` → 从含新段文本解析 → root_slots N段
- L2929: `best_node = leaves[0]`, leaves[0].slots = dict(root_slots) → best_node 含新段
- L2925: `init_best_delta/ci` = prior 末轮 best (传入, 避免被 base_delta 覆盖降级)

**结论**: resume 通过文本解析等效恢复 registry — 若 prior 长到 5 段, resume 后 root_slots/best_node=5段.
新段已固化在 best_skill 文本里, 文本级恢复 = registry 恢复. I08 不变量满足.

**tree_iter*.json 结构**: list of leaves (每 leaf 含 facet/parent/hash/val_delta/val_ci/skill), 
不含 best_node 单独记录 (best_node 从 init_skill 文本恢复, 非从 tree_iter).

**BudgetExceeded 硬停专项测试结论** (见 phase2_issues #21 补充):
- is_exhausted() 正确识别超限 ✅
- E main handler 能 catch BudgetExceeded (deep defense) ✅
- iter 中途超限: tf_global run_one re-raise BudgetExceeded (新修复) → 逃逸到 E main → 优雅退出 ✅
- 正常 Exception 仍被 catch (零回归) ✅
- 运行时策略: smoke wall 5h 让 1 iter 完整, full 36h 让 6 iter 完整, 避免中途超限

## 零 API checkpoint 往返测试 (2026-11-28 16:50, 用户要求补的真实往返测试)

**测试方法**: 构造含新增模块的 5 段 skill (S₀ 4段 + "Meta-Option Decision Procedure" expand 新段),
模拟 evolver 保存 checkpoint (best_skill_iter2.md + evolver_log.json), 模拟 resume 重新加载,
用 facet_decompose 重建 root_slots, 比较恢复前后状态.

**Skill 文本层往返结果 (8/8 通过)**:
- ✅ best_skill 文本一致
- ✅ 段数恢复=5 (含新段)
- ✅ 新段 "Meta-Option Decision Procedure" 恢复 + 内容无损
- ✅ 原 4 段全在
- ✅ best_val_delta 恢复 (从 prior_iters[-1])
- ✅ best_val_ci 恢复
- ✅ resume_from=2 (续跑从 iter3)

**⚠️ 但 Skill 文本恢复 ≠ 完整算法状态恢复. 以下 6 项算法状态 resume 未恢复 (诚实披露)**:

| 状态对象 | 是否恢复 | 证据 | 影响 |
|---------|---------|------|------|
| best_skill 完整文本 | ✅ | L4393 best_skill_iter{t}.md | 核心产物不丢 |
| 新增 section (在文本中) | ✅ | L2906 facet_decompose 解析 | 结构生长保留 |
| best_val_delta/CI | ✅ | prior_iters[-1] 传入 L2925 | best 基准不退化 |
| **Archive 历史节点 (A)** | ❌ | resume 无 archive 加载代码 | 跨轮累积丢失, overlay/crossover donor 池从空重建 |
| **动态 facet 状态 (F)** | ❌ | --facet_axes 硬编码默认 3 轴 (L4130) | facet_adaptive 涌现的新轴不恢复, 退回原始 3 轴 |
| **gate_trace 血缘历史** | ❌ | gate_trace.init(out_dir) 新建 | 血缘断档, 新 run 无 prior 候选溯源 |
| **s0_cache** | ⚠️ | 用 --s0_cache 参数或重算, 不自动继承 | 若路径同则复用, 否则重算 (不丢但不自动继承) |
| **budget 账本** | ⚠️ | install(resume_from) 恢复 n_requests, wall 重算 | calls 计数续接, wall 从 0 重计 |
| **模块 ID/血缘映射** | ❌ | best_node 从文本重建 | 无历史节点的 ID 映射, overlay donor 选择退回文本相似度 |

**结论 (修正之前的"完全无损恢复"表述)**:
- resume 是**部分状态恢复**: 恢复 best_skill 文本 + 新段 + best delta/CI (核心产物), 但**不恢复 archive 历史节点、动态 facet 状态、gate_trace 血缘、模块 ID 映射**.
- 这意味着: 若 E 在 iter4 晋升了新段并 checkpoint, resume 后新段保留, 但 iter1-3 积累的 archive donor 池丢失, facet_adaptive 涌现的新轴退回默认, overlay/crossover 只能用 resume 后新产生的 donor.
- **适用场景**: resume 适合"预算中途耗尽需续跑"的工程续传, 不适合"完整复现实验状态". 论文报告 checkpoint 续传时需披露此限制.
- **改进方向 (未来)**: 序列化 archive + facet 状态 + gate_trace 到 evolver_log.json, resume 时反序列化恢复 — 列入下一步, 本周末不动 (不影响 E full run).

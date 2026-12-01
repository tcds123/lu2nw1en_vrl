# E 原始设计 → 代码映射 + 论文方法章节初稿 (2026-11-28)

## 1. 设计→代码逐项映射 (全部已实现)

伪代码 22 行, E 代码 (skill_evolver_math_e.py, hash b9dd45ec) 全部对应:
- 状态对象 G/A/R/F → best_skill/archive/dynamic_registry/facet_tree
- 发现 gaps → find_uncovered_type_for_expand (E: legacy_meta_skip=False, 攻 meta)
- 涌现 F → facet_adaptive (t>=2, 高频未覆盖→新搜索轴)
- 候选生成 → gen_facet_candidates (N-parallel) + expand (新段)
- paired 评估 → eval_paired (cand vs locked incumbent, bootstrap CI)
- 晋升 → delta > best_val_delta AND CI > 0 (全局竞争)
- 组合 → overlay (section donors) + crossover (2-parent recombine)
- 淘汰 → merge_prune (t>=3, slots>=5, 合并低贡献段)
- 恢复 → checkpoint tree_iter*.json + best_skill_iter

详见 [[e-capability-code-mapping-20261128]].

## 2. 论文方法章节初稿 (Skill Evolver 算法)

### 2.1 问题定义

给定冻结的推理模型 M 和初始系统提示词 S₀, 在不更新 M 参数的前提下, 通过优化上下文空间
(S 的结构化模块组合) 引导 M 行为. 评测在定理级 MCQ (LiveMathBench) 上, 目标是最大化
held-out test pass@k.

### 2.2 Skill Evolver 框架

Skill S 表示为 section 结构: S = {sec₁: body₁, ..., sec_n: body_n}. Evolver 维护:
- **Global Incumbent G**: 当前最优 skill (paired delta vs S₀)
- **Archive A**: 所有 CI>0 候选 (可继承/可组合的模块池)
- **Dynamic Slot Registry R**: 已晋升模块的注册表 (跨轴编辑不回退)
- **Search Facets F**: 搜索方向 (facet tree, 每轴独立 leaf)

每轮: diagnose(G) → discover gaps → manage facets → generate candidates → paired evaluate →
select global winner → commit (G, R, A 更新) → checkpoint.

### 2.3 核心算子

1. **facet_edit (O04 多策略竞争)**: 每 facet 并发生 N 个候选 (变体角度注入), 各过 guard + paired eval,
   取 delta 最优晋级, 其余入 archive.
2. **expand (O02 自主发现, I06 解除)**: 对最高频未覆盖失败类型生成新 section 候选.
   E 解除 meta-skip: 对所有合法失败类型 (含 meta-option, LiveMath 50% 失败) 判覆盖,
   非硬编码类别预禁. 质量由 paired/CI/veto/pool_filter 门控保障.
3. **overlay (O07 组合)**: 从 archive 选 section-level donors (CI>0 的已变异段),
   嫁接到 best_node 的对应轴. 多轴 donor → n_axes>1 组合.
4. **crossover (O07 组合)**: 2-parent recombine (跨 facet 重组段).
5. **merge_prune (O06 淘汰)**: 结构生长到 ≥5 段后 (t≥3), 合并低贡献段 + paired 重评.
6. **facet_adaptive (O03 涌现)**: 高频失败类型未被现有 facet 覆盖 → 创建新搜索 facet.

### 2.4 评估与门控 (O08)

- **paired_rescore**: 候选与 locked incumbent 同批配对评估, delta = cand_pass − parent_pass,
  消除共享采样噪声.
- **bootstrap CI**: delta 的 95% CI 下界 > 0 才准入 archive; delta > best_val_delta AND CI > 0 才夺 global best.
- **pool_filter**: 三关 (quality/spike/diverse) 准入 archive, 拒 70-91% 噪声候选.
- **veto/subset/group admit**: 防退步 + 子集/分组救援 (小样本信号不被整体淹没).

### 2.5 关键不变量 (I-series)

- I03: dynamic_registry 保证已晋升新模块在后续编辑/组合/恢复中不丢失 (4环节验证).
- I06: 不硬编码预禁合法失败类别 (E 解除 meta-skip, B 保留为 ablation).
- I08: checkpoint 可恢复 (tree_iter*.json + best_skill_iter).
- I10: E 独立代码, 不影响 B/D 冻结版.

### 2.6 实验协议

- test-blind: evolver 只用 select=train+val=71 搜索, test=106 不参与候选选择.
- 三边界: 预算 60k/36h, L2 test=106 不参与选择, 成功标准不临时改.
- 对照: B (搜索宽度) / D (累积) / E (完整算法) / SkillOpt (独立强基线).

## 3. 待填 (E full run 后)

- E best_n_sec 轨迹 (结构是否生长 >4?)
- E expand target (是否攻 meta?)
- E L2 test=106 增益
- E vs B 对比表填实

**关联**: [[skill_evolver_algorithm_spec_v1]] / [[run_e_implementation_design_20261127]] / [[weekend-summary-20261128]]

## 4. 完整算法伪代码 (E 实现, 含门控)

```
ALGORITHM: Training-Free Skill Self-Evolution (Skill Evolver, Run E)
INPUT:  S₀ (frozen initial skill), D_select (train+val, test-blind),
        M (frozen inference model), T (iterations), budget (calls/wall)
OUTPUT: S* (evolved skill), lineage (gate_trace, archive, tree)

INIT:
  G ← S₀;  A ← ∅;  (title, root_slots) ← decompose(S₀)
  F ← {leaf_ax : ax ∈ branch_axes}   # facet tree, one leaf per axis
  best_val_delta ← 0                  # paired baseline (cand vs G)

FOR t = 1..T:
  IF budget_exhausted(): BREAK (checkpoint)
  # O01 覆盖诊断
  FOR leaf_ax ∈ F: failures_ax ← collect_failures(D_select, G, diag_subset_ax)
  # O03 facet 涌现 (t≥2)
  IF facet_adaptive AND t≥2: F ← F ∪ {new_leaf} for high_freq_uncovered types
  # O04 多策略竞争 (facet_edit)
  FOR leaf_ax ∈ F:
    locked ← snapshot(G)  # I02 血缘
    FOR cand ∈ gen_facet_candidates(leaf_ax, N_parallel):
      IF guard_reject OR md5(cand)==md5(leaf_ax): CONTINUE
      IF dynamic_registry: cand.slots ← inherit(cand, G.excluded_slots)  # O05/I03
      (delta, CI) ← paired_eval(cand, locked, D_select)  # O08
      log_lineage(cand, delta, CI, locked)
      IF CI>0: A ← A ∪ {cand}
      IF delta>best_val_delta AND CI>0: G←cand; R←register(cand)  # T04/O05
  # O02 expand (I06 解除, 攻 meta)
  uncovered ← find_uncovered_type(branch_failure_types, root_slots, legacy_meta_skip=False)
  IF uncovered: new_sec ← gen_expand(uncovered, G)
    (delta, CI) ← paired_eval(G+new_sec, G); IF CI>0 AND delta>best: G←G+new_sec; root_slots∪={new_sec}
  # O07 组合
  donors ← select_section_donors(A, CI>0, md5≠root); overlay←graft(G, donors)
    (delta, CI) ← paired_eval(overlay, G); IF delta>best AND CI>0: G←overlay
  IF t≥2 AND |A|≥2: xo←recombine(2parents); IF paired(xo)>best AND CI>0: G←xo
  # O06 合并淘汰 (t≥3, |G|≥5)
  IF merge_prune AND t≥3 AND |G.slots|≥5: pruned←G−low_contrib; IF paired(pruned)>best: G←pruned
  checkpoint(G, A, F, t)  # I08
RETURN G, lineage
```

关键门控: paired_eval (cand vs locked incumbent, bootstrap CI), CI>0 准入 archive,
delta>best_val_delta AND CI>0 夺全局 best. pool_filter 三关 (quality/spike/diverse) 拒 70-91%.

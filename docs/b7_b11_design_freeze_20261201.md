# B7–B11 核心竞争机制: 设计纠偏与实现冻结 (2026-12-01)

**状态: 设计阶段, 暂停实现.** 用户 2026-12-01 指示暂停 B7–B11 代码修改,
因简化修复存在算法语义偏差. 本文档记录源码核查证据、P/L/G/S0 数据流、
comparator 矩阵、三方案比较、ComparisonReport 设计、消费者修改计划,
待用户和 Codex 确认后再实施.

**用户 2026-12-01 方案确认**: 选择方案 A (完整 L/G 双重比较).
- 所有合法候选保留局部和全局竞争机会
- L==G 且协议一致时合法复用; L≠G 时分别取得合法证据
- 不为节省预算限制其他分支参与全局竞争; 暂不引入有限送审政策
- 共享采样优化作为后续独立事项; 保留 non-paired 合法逐题缓存比较能力

**2026-12-02 用户正式冻结**: Q1–Q7 全部裁决完成 (见 §11 首部), 并裁定将
`facet_edit_guard` 等长修改放行缺陷纳入本轮修复但**独立于 B7–B11** (独立 commit, 先记录旧版真实失败).
实现阶段开始, 基线 `e64aabd`, 工作树 `.claude/worktrees/b11-impl-v2`.

**依据**: Codex 审计报告 §1 字段依赖 / §2 竞争语义 / §3 评估契约 / §8 真实入口回归.

---

## 1. 当前代码修改状态与 commit

### 已提交 (origin/e-corrected, 已推送)
| commit | 内容 | 状态 |
|--------|------|------|
| 85d13c6 | F0 Candidate Validity Gate | ✅ 已验证 |
| 32ca8bf | A1 配对通过率分子分母同口径 | ✅ 已验证 |
| d66ee2a | A2/A5/A6/C16 qid+覆盖门+ci_upper+Expand禁令 | ✅ 已验证 |
| 8998632 | A5 终局两入口控制台+JSON共用verdict+向上取整 | ✅ 已验证 |
| eece58e | test(Step3) B7-B9 行为回归 (helper, 27/0/1) | ✅ 已验证 |

### 未提交 (工作树, **已暂停, 不 reset 不回退**)
`skill_evolver_math_e.py` + `skill_evolver_math.py` 的 B7/B8/B9/B10/B11 尝试性修复.
**这些修改存在本文档 §3-§5 记录的语义偏差, 不得作为最终实现.** 保留在工作树供设计参考.
完整 diff 已独立归档: `docs/codex_review/b7_b11_paused_attempt_20261201.patch` (339 行) +
说明 `docs/codex_review/b7_b11_paused_attempt_20261201.README.md`.
后续正式修复从干净已审查版本 (eece58e) 开始, 不继承本尝试.

### 测试结果
- test_e_corrected_regression: 27 passed / 0 failed / 1 skipped (helper, **不代替真实主循环**)
- test_bc_integration: 18/0
- test_f0_gate: 8/0
- **真实主循环 _run_facet_tree 回归: 未完成** (需 mock llm + 完整 args + fixture)

---

## 2. P / L / G / S0 完整数据流 (源码核查, 基线 eece58e)

### 四种 Skill 身份定义

| 身份 | 变量 | 含义 | 何时与 L/G 不同 |
|------|------|------|----------------|
| **S0** | `init_skill` / `s0_cache` | 冻结初始 Skill (基线) | 始终冻结 |
| **P** | `sampled_parent` | 实际生成候选的父本 | pop_mutation on → archive 精英 (≠leaf); inherit on → 非目标轴被 G 覆盖 → P 是新合成 Skill (≠L, ≠G) |
| **L** | `leaf` | 当前 facet 待替换叶节点 | 该分支活跃叶 |
| **G** | `best_skill` / `best_node` | 当前全局 incumbent | 跨分支最优 |

### facet_edit 生成 + 评估数据流 (源码 L3140-3260)

```
sampled_parent = leaf                         # pop_mutation off
sampled_parent = sample_mutation_parent(...)  # pop_mutation on → 可能 ≠ leaf

if _inherit_active:                           # global_inherit on 且 best_node ≠ leaf
    _inh_slots = copy(sampled_parent.slots)
    for k != ax: _inh_slots[k] = best_node.slots[k]   # 非目标轴 → G 版本
    # dynamic_registry: 还继承 G 独有的 expand 新段
    sampled_parent = ArchiveNode(compose(_inh_slots))  # P = 合成 Skill, ≠L ≠G

cand = llm_edit(sampled_parent, ax)           # 候选 = P 的 ax 轴变体

# 评估 reference (comparator):
if paired_rescore:
    _paired_parent = best_skill if _inherit_active else leaf.skill
    delta = cand_pass − _paired_parent_pass   # vs G (inherit) 或 vs L (非 inherit)
else:
    delta = cand_pass − s0_cache_pass         # vs S0

child.val_delta = delta   # ⚠ 这个 delta 绑定的 reference 取决于开关, 不是候选固有属性
```

### 关键事实 (源码确认)
1. **P ≠ L ≠ G**: inherit + pop_mutation 时, P 是合成 Skill (L 的 ax 轴 + G 的非目标轴), 三者全不同.
2. **评估 reference ≠ 生成父本 P**: 评估用 `_paired_parent` (G 或 L), 生成用 `sampled_parent` (P).
3. **child.val_delta 的 reference 随开关变化**: paired+inherit→vs G; paired+非inherit→vs L; non-paired→vs S0.
4. **leaf.val_delta 口径**: 初始 = `base_delta` (vs S0, cache-anchored). paired 模式下 **leaf.val_delta 不重置** (只有 best_val_delta 重置为 0). 涌现新叶 = `best_val_delta` (vs G 或 0). resume = prior log 值 (口径取决于 prior 运行模式).
5. **best_val_delta 口径**: fresh non-paired = `base_delta` (vs S0); fresh paired = 0.0 (重置); resume = prior 末轮值.

---

## 3. 暂停的 B8 修复为何不完整 (用户 §3)

我的尝试: paired 模式下 `promoted_node.val_delta > 0` 替代 `> leaf.val_delta`.

**偏差**:
- **inherit 激活时**: paired_parent=G, val_delta = cand vs G. 用 `>0` 判 "cand 优于 G".
  但叶替换需要 "cand 优于 L". cand 继承了 G 的非目标轴, 优于 G **不代表**优于 L
  (L 的非目标轴是 S0 版本, cand 在 ax 轴的改进可能被非目标轴差异抵消).
  → **用 vs-G 证据提交 leaf replacement 是跨参考的, 与旧 bug 同类.**
- **非 inherit 时**: paired_parent=L, val_delta = cand vs L. 用 `>0` 正确.
  但 leaf.val_delta 是 vs-S0 的 cache-anchored 标量, 旧 `> leaf.val_delta` 也是跨参考.

**正确原则 (用户 §3)**: 叶更新必须用 **cand vs 锁定 L** 的合法证据.
- reference_hash == locked_leaf_hash
- 协议匹配, 覆盖率满足, 门控通过, delta>0, ci_lower>0
- 不再要求超过 leaf 的历史增量
- 仅有 cand vs G 证据 → 不能提交 leaf replacement, 须获取合法 L 证据或标记未执行叶竞争
- inherit 模式重新定义 leaf → 独立算法提案, 不混入正确性修复

---

## 4. 暂停的 B7/B9 修复为何不完整 (用户 §4)

我的尝试: `_has_G_evidence = _inherit_active or _leaf_is_G`; 合格 = delta>0 & ci>0; 一批一赢家.

**偏差**:
- **L≠G 且非 inherit 时**: `_has_G_evidence = False` → 该分支候选 **永久失去全局竞争资格**.
  这破坏多分支搜索 (其他分支应有产生新 global best 的机会).
  用户 §4: "不能因为缺少当前证据, 就永久排除该分支的全局竞争机会."
- **T3 场景破坏**: G=60%, L=55%, cand=64%, global_inherit=False, L≠G.
  我的修复: cand 无 G 证据 → 不晋升. 但 cand (64%) 确实优于 G (60%), 应有机会成为全局最佳.

**正确原则 (用户 §4)**:
- L==G 且协议/样本匹配 → 复用已有证据
- L≠G → 需取得合法 G 比较证据 (评估 cand vs G)
- 无 G 证据 → 不直接晋升, 但不永久排除
- delta>0, ci_lower>0, reference_hash==locked_global_hash, 协议/题集合法
- 不用历史 best_val_delta 作增量门槛

---

## 5. Non-paired 模式 (用户 §5)

我的尝试: non-paired 保留旧 `> best_val_delta` / `> leaf.val_delta` (假设都是 vs S0 同参考).

**未核查的假设** (用户 §5 要求确认):
- cand.val_delta 和 leaf.val_delta 是否同一份 S0 样本?
- 题集及题目内容是否一致?
- 生成参数及评分器是否一致?
- 有效题集和采样预算是否兼容?
- 历史字段是否被其他评估路径覆盖?

**风险**: 即使都 vs S0, 若 S0 样本批次不同 (跨 iter 重新采样), 仍不可直接比较.
不能将 cand vs S0 的 CI 直接当 cand vs L/G 的 CI. 不能简单相减两个 CI 下界.

**正确方向**: 若证据兼容, 用逐题绝对成绩构造 cand vs L 或 cand vs G 差值, 在题级差值上算 CI.
缺逐题记录 → 标记证据不足或设计合法评估路径. 不强行全改 fresh paired.

---

## 6. Comparator 矩阵 (源码核查, 基线 eece58e)

| 算子 | paired ON | paired OFF | eval ref 正确? | 晋升门槛缺陷 |
|------|-----------|------------|----------------|-------------|
| facet_edit | `best_skill`(G) if inherit, else `leaf.skill`(L) | `s0_cache`(S0) | 随 inherit 切换 (叶需 vs-L, 全局需 vs-G, 二者不同) | `> best_val_delta` 跨参考 + 旧门槛 + 循环内更新 (B7/B9) |
| overlay | `best_skill`(G) — 始终 | `s0_cache`(S0) | 全局正确 | `> best_val_delta` 跨参考 (B7) |
| crossover 2p | **`s0_cache`(S0)** | `s0_cache`(S0) | **B11**: paired ON 仍读 S0 | `> best_val_delta` 跨参考 (B7) |
| crossover MP | **`s0_cache`(S0)** | `s0_cache`(S0) | **B11** | `> best_val_delta` 跨参考 (B7) |
| strengthen | **`s0_cache`(S0)** | `s0_cache`(S0) | **B11** | `> best_val_delta` 跨参考 (B7) |
| expand | `best_skill`(G) — 始终 | `s0_cache`(S0) | 全局正确 | `> best_val_delta` 跨参考 (B7) + 饱和门跨参考 (B10) |
| **E Prune** | `best_skill`(G) — 始终 | `s0_cache`(S0) | 全局正确 | `> best_val_delta - 0.05` 跨参考 (floor guard, B7 同类) |

**结论** (7 算子全覆盖):
- **eval ref = S0 的 B11 bug**: crossover 2p / crossover MP / strengthen (paired ON 仍读 S0)
- **eval ref 正确但晋升门槛跨参考 (B7)**: 全部 7 算子 (`> best_val_delta` 或 `> best_val_delta - floor`)
- **eval ref 随 inherit 在 L/G 间切换**: facet_edit (叶用需 vs-L, 全局用需 vs-G, 单次评估只能满足一个)
- **饱和门跨参考 (B10)**: expand (`type_best_delta[target]` 存异参考历史增量)
- overlay/expand/prune 在 paired 下已 vs G, 方案 A 下仅需补 vs-L 证据供叶竞争 (但这些算子无叶概念, 叶竞争不适用 — 见 §9 注)

### 证据兼容条件 (用户 §2: 旧分数/不同 score_kind/不同 reference)

两条历史 ComparisonReport 可合法用于同一决策, 当且仅当:

| 条件 | 要求 |
|------|------|
| actual_reference_hash | 相同 (都 vs 同一 Skill) |
| evaluation_protocol_id | 相同 (都 paired 或都 s0_cache; lcb 与 bootstrap 不可混) |
| probe_id + expected_qids | 相同 (同一 probe 题集) |
| valid_qids | 兼容 (取交集; 覆盖率重新计算) |
| sampling_batch_id | paired: 候选与参考须同批采样 (对消共享噪声); non-paired: S0 缓存须同一批次 |
| score_kind | 相同 (paired_delta 不可与 cache_delta 直接比; abs_pass 不可与 delta 比) |
| evaluation_status | 都 COMPLETE (INCOMPLETE/MISMATCH/MISSING 不参与晋升决策) |

**不可操作**:
- 不能从 cand vs S0 的 CI 推断 cand vs L/G 的 CI (不同 reference, 不同分布)
- 不能简单相减两个 CI 下界获得新比较区间
- 不同 score_kind 的 delta 不可数值排序
- Archive 历史证据不自动当作针对当前 incumbent 的证据 (actual_reference_hash 须重新校验)

---

## 7. 统一 ComparisonReport 设计 (用户 §6)

评估分数不再脱离 reference. 每次评估产出:

```python
ComparisonReport = {
    # 身份绑定
    "candidate_hash": str,           # 候选 Skill md5
    "generation_parent_hash": str,   # P (sampled_parent) hash
    "actual_reference_hash": str,    # 实际 comparator hash (L / G / S0)
    "locked_leaf_hash": str,         # 批开始锁定的 L hash
    "locked_global_hash": str,       # 批开始锁定的 G hash
    # 协议绑定
    "evaluation_protocol_id": str,   # "paired" | "s0_cache" | "lcb"
    "probe_id": str,                 # probe 题集标识
    "expected_qids": list[str],      # 计划题集
    "valid_qids": list[str],         # 有效题集 (排除异常后)
    "sampling_batch_id": str,        # 采样批次标识
    "candidate_sample_id": str,      # 候选样本批次
    "reference_sample_id": str,      # 参考样本批次
    # 分数
    "score_kind": str,               # "paired_delta" | "cache_delta" | "abs_pass"
    "candidate_pass_rate": float,
    "reference_pass_rate": float,
    "per_item_delta": dict,          # {qid: [delta]} 题级差值
    "delta": float,
    "ci_lower": float,
    "ci_upper": float,
    "coverage": float,               # valid_qids / expected_qids
    # 状态
    "evaluation_status": str,        # "COMPLETE" | "INCOMPLETE" | "MISMATCH" | "MISSING"
}
```

**核心要求**:
- Archive 保存历史 ComparisonReport, 但不自动当作针对当前 incumbent 的证据.
- 无实际评估的数据保持缺失, 不从其他参考历史分数推断填充.
- 叶更新消费 `actual_reference_hash == locked_leaf_hash` 的 report.
- 全局晋升消费 `actual_reference_hash == locked_global_hash` 的 report.
- 未核实 leaf 初始化/动态新叶/resume 的 val_delta 口径前, 不假定已清零 (见 §2 事实 4-5).

---

## 8. 三种 L/G 评估实现方案 (用户 §7)

### 方案 A: 完整双重比较
每个合法候选取得 vs L **和** vs G 的比较证据. L==G 时复用.

| 维度 | 评估 |
|------|------|
| 正确性 | 最直接: 叶用 vs-L, 全局用 vs-G, 各自合法 |
| 搜索覆盖 | 完整: 所有候选都有 L 和 G 竞争资格 |
| 调用量 | paired: 每候选 2 次 eval_paired (vs L + vs G); L==G 时 1 次. 每批 C 候选 → ≤2C 次 (去重后). non-paired: 需逐题 rollout vs L 和 vs G |
| 实现复杂度 | 中: 在 eval 处分支, L==G 复用, 结果分别存 ComparisonReport |
| 统计依赖 | vs-L 和 vs-G 用独立采样 (不共享), 无统计依赖问题 |
| 语义变化 | 无退化: 保留完整多分支搜索 |

### 方案 B: 共享候选逐题采样
同一候选生成一份逐题 rollout, 分别与 L 和 G 的兼容样本构造比较.

| 维度 | 评估 |
|------|------|
| 正确性 | 需核查: 样本身份/协议/有效题集/k/rollout 数/共享样本统计依赖 |
| 搜索覆盖 | 完整 (同 A) |
| 调用量 | 每候选 1 次候选 rollout + L 和 G 各 1 次参考 rollout (若缓存兼容可复用). 比 A 省 1×候选采样 |
| 实现复杂度 | 高: 需构造逐题绝对成绩 → 差值, 核查样本兼容性, 处理共享样本统计依赖 |
| 统计依赖 | 候选样本共享 → vs-L 和 vs-G 的 delta 不独立 (同一 rollout 两次比较). bootstrap CI 需调整 |
| 语义变化 | 共享基准设计, 各候选结果不完全独立. 需明确是否影响 paired_rescore 语义 |

### 方案 C: 有限全局送审
先初评, 按冻结规则选部分候选获取 G 证据.

| 维度 | 评估 |
|------|------|
| 正确性 | 需明确送审资格/数量/筛选依据/未送审后续机会/搜索覆盖影响/是否系统性排除 facet |
| 搜索覆盖 | **受限**: 未送审候选无 G 证据 → 无全局竞争资格. 不得以 L≠G 作永久淘汰 |
| 调用量 | 最低: 每批送审 ≤M (M<C) 候选做 vs-G, 其余仅 vs-L |
| 实现复杂度 | 中: 需送审规则 + 未送审候选的后续轮次机会保障 |
| 统计依赖 | 送审候选独立评估, 无共享依赖 |
| 语义变化 | **引入新选择政策** (送审规则), 需独立算法提案, 不混入正确性修复 |

### 推荐
**用户优先方向: 完整保留 L/G 竞争能力 → 方案 A.**
其次考虑合法样本复用 (方案 B). 方案 C 引入新选择政策, 本阶段不擅自采用.
**本轮只设计, 不擅自选择预算限制政策.**

---

## 9. 所有历史分数消费者修改计划 (用户 §10)

| 消费者 | 当前行为 | 需修 | 优先 |
|--------|---------|------|------|
| facet_edit 叶替换 | `promoted_node.val_delta > leaf.val_delta` (跨参考) | 改为消费 vs-L ComparisonReport, delta>0 & ci>0, reference==locked_L | P0 |
| facet_edit 全局 | `child.val_delta > best_val_delta` (跨参考+旧门槛+循环内更新) | 改为消费 vs-G report, 一批一赢家, delta>0 & ci>0, reference==locked_G | P0 |
| overlay 晋升 | `od > best_val_delta` (paired 下 od=vsG, 门槛跨参考) | 改为 vs-G report, delta>0 & ci>0 (无叶竞争: overlay 替换整 Skill, 非 facet 叶) | P0 |
| crossover 2p | `xd > best_val_delta` + **eval vs S0** (B11) | 先修 eval → vs-G (paired), 再修门槛 (无叶竞争: crossover 产新组合, 非替某叶) | P0 |
| crossover MP | 同 2p | 同 | P0 |
| strengthen | `sd > best_val_delta` + **eval vs S0** (B11) | 同 (无叶竞争: strengthen 改 best_node 段, 非替叶) | P0 |
| expand 晋升 | `ed > best_val_delta` (paired 下 ed=vsG, 门槛跨参考) | 改为 vs-G report (无叶竞争: expand 加段到 best, 非替叶) | P0 |
| expand 饱和门 | `ed < type_best_delta[target]` (跨参考历史增量) | type_best_delta 键增 (target, ref_id, proto_id), 仅同参考同协议比较 | P0 |
| **E Prune 晋升** | `_pd > best_val_delta - 0.05` (paired 下 _pd=vsG, 门槛跨参考 floor) | 改为 vs-G report, delta>0 & ci>0 (无叶竞争: prune 删段于 best, 非替叶) | P0 |
| donor 排序 | `val_ci` 排序 (select_section_donors L2578 / select_donors_directed L2428) | 已核查: 按 `nd.val_ci` 降序选段 donor. val_ci 是整份 Skill CI (vs 各自评估 reference), 跨段跨参考排序. 不冒充单段贡献但跨参考排序影响 donor 选择公平性. 修: donor 排序需在同一 reference 下比较 (或按各自 reference 分组), 本阶段不放宽政策, 记为 P1 待方案 A 落地后统一 | P1 |
| Archive admission | `admission_filter(child_skill, parent_skill, child_delta, per_item, ...)` L377 | 已核查: ① 质量关 `child_delta >= -eps` (child_delta 跨参考); ② 尖峰关 per_item CI; ③ 多样性关. child_delta 的 reference 取决于评估时 paired/inherit. 修: admission 用 ComparisonReport.delta, 校验 reference 一致 | P1 |
| 历史父本采样 | `sample_mutation_parent(archive, ...)` L2699 | 已核查: 从 archive 按节点 val_delta/val_ci 加权采样. archive 节点 val_delta 口径异构 (facet=vs L/G, crossover/strengthen=vs S0). 修: 采样需校验 val_delta 口径, 或按 reference 分组采样 | P1 |
| subset/group rescue floor | `ed >= best_val_delta - _eps_floor` (expand/crossover/prune 共用) | 救援政策, 本阶段不放宽, 但需核查跨参考; rescue 自身需合法 vs-G 证据 | P2 |
| 动态新叶初始化 | `val_delta = best_val_delta` (vs G 或 0) | 需明确新叶的 L 证据来源 (新叶 skill=best_skill, L==G 时复用; L≠G 时需补 vs-L) | P1 |
| checkpoint/resume | 从 log 恢复 best_val_delta (口径取决于 prior 模式) | 需随 ComparisonReport 一起持久化 reference/score_kind | P2 |

**叶竞争适用性说明**: 只有 facet_edit 有叶替换 (每分支活跃叶 L).
overlay/crossover/strengthen/expand/prune 产出的候选替换的是全局 G (整 Skill 级),
不替换某分支叶 → 方案 A 下这些算子只需 vs-G 证据, 不需 vs-L. facet_edit 是唯一
需要双证据 (vs-L 叶 + vs-G 全局) 的算子. L==G 时 vs-L 即 vs-G, 复用一条证据.

**本阶段不擅自放宽 donor / Rescue / Veto 政策.**

---

## 10. 真实主循环回归测试需求 (用户 §11)

### 已完成 (helper, 不代替真实入口)
- test_e_corrected_regression 场景 7-9: _global_promote_corrected 逻辑验证 (27/0/1)
- **局限**: 用 mock 节点测决策逻辑, 不调用真实 _run_facet_tree / eval_paired / main

### 待完成 (真实主循环, 用户 T1-T10)

| 场景 | 描述 | 需要的 fixture |
|------|------|---------------|
| T1 | 50→60→64 连续小幅晋升, 两次真实晋升, 最终 64% | mock llm (gen) + mock eval_paired/run_one, 完整 _run_facet_tree args |
| T2 | G=68%, L=55%, cand=66%: 叶更新到 66%, 全局保持 68% | 同上 + 双分支 (L≠G) |
| T3 | G=60%, L=55%, cand=64%, inherit=False, L≠G: cand 须有机会取得 G 证据并成为全局最佳 | 同上 + **cand vs G 评估** (方案 A/B/C 决定如何获取) |
| T4 | 同批 +4/+6, 正序逆序均只提交一次 +6 | mock eval 返回固定 delta, 真实 facet 批循环 |
| T5 | 前一 facet 晋升后, 下一 facet 锁定新 G | 真实 iter 内多 facet 顺序执行 |
| T6 | L≠G, inherit 激活, 仅有 cand vs G 证据: 不得自动更新 L | inherit 模式 + 检查 leaf replacement 是否被阻止 |
| T7 | P≠L≠G: 检查生成输入与评估 reference 不混用 | pop_mutation + inherit 同时 on |
| T8 | non-paired: 候选和节点都 vs S0, 验证真实逐题比较及 CI | non-paired 模式, 逐题 per_item_delta |
| T9 | no-op 分目标: candidate==L / ==G / ==P 不同情况 | F0 gate 参数化 |
| T10 | 证据不匹配/协议不匹配/题集不一致/覆盖不足: 不提交 | ComparisonReport evaluation_status 检查 |

**参数化**: paired ON/OFF × inherit ON/OFF × inherit 实际激活/未激活 × L==G/L≠G

**需要 Codex 提供的 fixture** (若本项目缺少):
- mock llm 生成夹具 (gen_facet_candidates / recombine / expand 的 LLM 替身)
- 完整 _run_facet_tree args 构造 (所有 argparse 字段的默认值)
- Codex 报告 §8 的两版树循环模拟夹具 (test_livemath_revision_offline.py 若有)

**验收标准**: 实际 evaluator reference / 最终 leaf/global Skill / 真实晋升次数 / Archive 和状态事件.
删除把旧错误条件存在视为通过的断言. 不通过 skip 核心测试宣布修复完成.

---

## 11. 待用户/Codex 确认的具体问题 (完整决策格式)

> **2026-12-02 用户正式冻结 (以下 7 条为最终裁决, 取代下方各 Q 的"推荐"状态;
> 下方原文保留作论证记录. 实施以本处裁决为准.)**
>
> - **Q1 = A (完整 L/G 双重比较)**: 所有合法 facet 候选保留两路竞争机会; L==G 合法复用;
>   L≠G 分别取得比较证据; 一路不通过不影响另一路竞争; 分目标 no-op 跳过对应比较;
>   不采用有限送审.
> - **Q2 = A (保留 non-paired 合法缓存路径)**: 一次运行中固定 S0 身份及共享 S0 缓存, 允许跨
>   iteration 复用. 使用兼容的逐题绝对成绩直接构造 C−L / C−G, 或在共享同一 S0 样本的前提下
>   逐题相减. 重新计算对应 CI. 不直接比较历史汇总 delta 或 CI. 缓存身份不兼容/缺失/不完整时
>   不得冒充有效证据, 不得静默回退为 0.
> - **Q3 = A (保持原 leaf 定义)**: inherit 候选 vs L 评估合法; 不重新定义叶.
> - **Q4 = C (旧字段与 ComparisonReport 双轨过渡)**: 旧 val_delta 等字段仅作展示/诊断,
>   不得继续驱动跨参考决策.
> - **Q5 = A (新叶继承 Skill 快照)**: L==G 时合法复用比较证据; 不复制历史增量作为新叶竞争分数.
> - **Q6 = 本轮修复 rescue floor 跨参考依赖**: 不保留已确认错误的历史门槛; 不新增负增益或
>   绕过整体 CI 的晋升政策; 冗余救援路径如实记录.
> - **Q7 = 使用本项目已打通的真实入口夹具** (`_test_facet_tree_real_loop.py`), 不再等待 Codex fixture.

### Q1. 方案 A 的 L≠G 双评估触发条件

**需要决定**: 方案 A 下, facet_edit 候选在 L≠G 时需要 vs-L 和 vs-G 两次 eval_paired.
何时触发双评估? 是对所有候选无条件双评估, 还是先评 vs-L (叶竞争) 再对叶赢家评 vs-G (全局竞争)?

**可选方案**:
- (a) 无条件双评估: 每候选 vs-L + vs-G, L==G 复用. 调用量最高, 语义最直接.
- (b) 先 vs-L 选叶赢家, 再对叶赢家评 vs-G: 调用量低, 但非叶赢家永久失去全局竞争资格 (退化为方案 C 的送审, 破坏多分支搜索 — T3 场景).
- (c) 先 vs-G 选全局赢家, 再对该赢家评 vs-L (若需叶更新): 调用量低, 但非全局赢家失去叶竞争资格.

**推荐**: (a) 无条件双评估. 理由: 用户明确"所有合法候选保留局部和全局竞争机会", (b)(c) 都会排除部分候选的某路竞争. L==G 时复用降为单评估, 实际双评估仅在 L≠G 的分支发生 (通常 <50% 分支). 调用量: paired 每批 C 候选, L≠G 分支 2C 次, L==G 分支 C 次.

**是否改变原始算法语义**: 否. 原始多分支搜索保留完整, 仅修正确评估证据绑定. (b)(c) 会改变 (引入送审政策).

---

### Q2. non-paired 模式 vs-S0 逐题比较的合法路径

**需要决定**: non-paired 模式下, cand 和 leaf/best 的 val_delta 都 vs S0 (cache-anchored).
如何合法构造 cand vs L 或 cand vs G 的逐题差值?

**可选方案**:
- (a) 假定同 iter 内 S0 缓存固定 (s0_cache 不跨 iter 重采), cand vs S0 的 per_item 与 leaf vs S0 的 per_item 题级相减 = cand vs leaf 的逐题差值. 需核查 s0_cache 是否跨 iter 复用.
- (b) non-paired 也强制 fresh eval_paired vs L/G (放弃 S0 缓存). 调用量翻倍, 丢弃缓存价值.
- (c) 标记 non-paired 模式证据不足 (INCOMPLETE), 不参与叶/全局竞争决策, 仅入 archive. 退化 non-paired 搜索能力.

**推荐**: (a) 核查 s0_cache 跨 iter 一致性后采用. 理由: 保留 non-paired 缓存利用价值 (用户要求), 题级绝对成绩相减构造合法差值. 需先核查: s0_cache 是否在 _run_facet_tree 内固定 (不跨 iter 重采)、题集/评分器/k 一致. 若核查发现 s0_cache 跨 iter 变化 → 退回 (c) 标记不足.

**是否改变原始算法语义**: (a) 否 (保留缓存比较); (b) 是 (强制 fresh, 改变 non-paired 语义); (c) 是 (退化 non-paired).

---

### Q3. inherit 模式的叶定义

**需要决定**: inherit 激活时, 候选非目标轴 = G 的版本. 候选不再是 L 的纯 ax 变体.
叶替换 "cand 优于 L" 的语义是否需要重新定义?

**可选方案**:
- (a) 叶 = "当前分支活跃 Skill" (不变). inherit 候选 vs L 评估: cand 含 G 非目标轴, delta 衡量 "G 非目标轴 + cand ax 轴" vs "L 全轴 (S0 非目标轴 + L ax 轴)". 合法但语义混合 (非目标轴差异也进 delta).
- (b) inherit 模式重新定义叶 = "G 的 ax 变体" (叶的非目标轴也 = G). cand vs L 评估变成 "cand ax 轴" vs "G ax 轴" (同非目标轴对消). 但这改变叶的语义 (叶不再是分支独立, 而是绑定 G).
- (c) inherit 模式下不执行叶替换 (仅全局竞争), 候选入 archive. 叶保持 L. 简化但失去 inherit 的叶更新能力.

**推荐**: (a) 保持叶定义不变, inherit 候选 vs L 评估含非目标轴差异. 理由: 不改叶语义 (避免独立算法提案混入), delta 虽含非目标轴差异但仍是合法的 cand vs L 比较. inherit 的设计目的 (跨轴继承解叶隔离) 通过生成实现, 不通过改叶定义实现. 记录 (b) 为独立算法提案.

**是否改变原始算法语义**: (a) 否; (b) 是 (重新定义叶); (c) 是 (失去 inherit 叶更新).

---

### Q4. leaf.val_delta 字段的去留

**需要决定**: 初始 leaf.val_delta = base_delta (vs S0), 涌现叶 = best_val_delta (vs G), resume = prior log.
口径异构. 是否废弃 leaf.val_delta 字段, 改为从 ComparisonReport 获取?

**可选方案**:
- (a) 废弃 leaf.val_delta, 叶节点只存 skill + slots, 所有 delta 从绑定的 ComparisonReport 查询. 最干净但改动面大 (所有 leaf.val_delta 消费者).
- (b) 保留 leaf.val_delta 但统一口径为 "叶对自己最近一次合法评估的 delta" (vs 自己的 reference). 初始化时 vs S0, 晋升后 vs 旧叶. 仍需校验口径.
- (c) 保留 leaf.val_delta 作为展示字段, 决策处改用 ComparisonReport. 双轨过渡.

**推荐**: (c) 双轨过渡. 理由: 最小改动, leaf.val_delta 保留供日志/诊断, 决策处 (叶替换/全局晋升) 改用 ComparisonReport 的 actual_reference_hash 校验 + delta/ci. 后续可逐步清理 leaf.val_delta. 不强行一次性废弃 (避免大改动引入新 bug).

**是否改变原始算法语义**: 否 (决策逻辑改用绑定的合法证据, leaf.val_delta 仅展示).

---

### Q5. 涌现新叶的 vs-L 证据来源

**需要决定**: 动态新叶 (L3081) skill = best_skill, val_delta = best_val_delta (vs G).
新叶加入某分支后, 其 vs-L 证据 (叶竞争) 从何获取? 新叶的 L = 自己, G = best_skill.

**可选方案**:
- (a) 涌现新叶 skill = best_skill = G, 故 L==G, vs-L 即 vs-G, 复用 best_val_delta 的 ComparisonReport. 新叶首轮不参与叶竞争 (无 cand vs 新叶的评估), 仅作分支起点.
- (b) 涌现新叶初始化时额外做一次 eval vs S0 (cache-anchored), 作为叶基线. 调用量 +1.
- (c) 涌现新叶标记 evidence=MISSING, 首轮候选评估时同时产出 vs 新叶的 ComparisonReport.

**推荐**: (a) 涌现新叶 L==G (skill=best_skill), 复用 vs-G 证据. 理由: 新叶 skill 就是 G, 无需额外评估. 首轮候选 vs 新叶 = vs G, 一条评估满足叶+全局. 后续轮次新叶有了独立 val_delta (候选晋升) 后自然分化. 零额外调用.

**是否改变原始算法语义**: 否 (新叶本就 = G, 复用合法).

---

### Q6. rescue floor 的跨参考处理

**需要决定**: subset/group rescue 的 floor guard `ed >= best_val_delta - _eps_floor`
在 paired 下是 vs-G delta 比 0-floor. 救援政策本阶段不动, 但是否记录为待修?

**可选方案**:
- (a) 本阶段不动 rescue, 记录为 P2 待修 (rescue 自身需合法 vs-G 证据 + floor 改为 vs-G delta > -eps). 不扩大审计范围.
- (b) 本阶段一并修 rescue floor (改为 `_pd > -_eps_floor` 配合 vs-G report). 但 rescue 是独立政策, 用户指示不放宽/不改 rescue.
- (c) rescue 完全禁用 (标记不触发). 退化救援能力.

**推荐**: (a) 记录为 P2 待修, 本阶段不动. 理由: 用户明确"不擅自放宽 donor/Rescue/Veto 政策""本阶段不新增绕过整体 CI 救援". rescue floor 的跨参考是已知问题, 但修 rescue 需独立设计 (允许损失/检验端点/Veto 范围), 不混入本次正确性修复. 方案 A 落地后 rescue 的 vs-G 证据会自然合法 (rescue 消费 ComparisonReport), floor 届时一并修.

**是否改变原始算法语义**: (a) 否 (不动 rescue); (b) 是 (改 rescue 政策); (c) 是 (禁用 rescue).

---

### Q7. Codex fixture 获取

**需要决定**: 真实主循环 T1-T10 需要 mock llm + 完整 _run_facet_tree args + 两版树循环模拟夹具.
Codex 审计报告 §8 提到"已执行 17 项离线回归"和"两版真实树循环模拟". 是否可获取这些 fixture?

**可选方案**:
- (a) 向 Codex 请求 test_livemath_revision_offline.py 或等效夹具 (mock llm + args 构造 + 两版树循环). 直接复用已验证的夹具.
- (b) 本项目自行构建 mock llm (gen_facet_candidates/recombine/expand 的 LLM 替身) + args 默认值. 工作量大但自包含.
- (c) 用 helper 测试 (_global_promote_corrected) 代替, 降低验收要求. 用户已明确不允许.

**推荐**: (a) 优先请求 Codex fixture, (b) 作为备选自行构建. 理由: Codex 已实际模拟两版 _run_facet_tree, 复用其夹具最可靠且节省工作. 若 Codex 无法提供, 本项目按 (b) 自行构建 (mock llm 返回固定 skill 文本 + mock eval_paired 返回固定 per_item). (c) 不可接受 (用户 §11 明确 helper 不代替真实入口).

**是否改变原始算法语义**: 否 (测试夹具不影响算法).

---

## 12. 本轮交付边界

- ✅ 已记录当前代码修改状态与 commit (§1)
- ✅ 已完成 helper 测试 (§1, 但不代替真实入口)
- ⏳ 真实入口测试: 未完成, 列出 T1-T10 + fixture 需求 (§10)
- ✅ P/L/G/S0 完整数据流 (§2, 源码核查)
- ✅ paired/inherit 开关下 comparator 矩阵 (§6, 7 算子全覆盖, 含 E Prune)
- ✅ 三方案比较 + 方案 A 确认 (§8)
- ✅ ComparisonReport 设计 (§7)
- ✅ 14 处消费者修改计划 (§9, 全部有处理方案)
- ✅ 证据兼容条件 (§6)
- ✅ 7 项待确认问题完整决策格式 (§11)
- ✅ 暂停尝试独立归档 (docs/codex_review/b7_b11_paused_attempt_20261201.patch)
- ✅ E Prune 纳入 comparator 矩阵 (§6)

**不运行真实 API. 不启动新实验. 不将 helper 测试通过视为核心修复完成.**
**不扩大审计范围. 不重复已确认的代码问题.**
**待用户和 Codex 最终确认设计后, 再进入实际实现阶段.**

## 12. 本轮交付边界

- ✅ 已记录当前代码修改状态与 commit (§1)
- ✅ 已完成 helper 测试 (§1, 但不代替真实入口)
- ⏳ 真实入口测试: 未完成, 列出 T1-T10 + fixture 需求 (§10)
- ✅ P/L/G/S0 完整数据流 (§2, 源码核查)
- ✅ paired/inherit 开关下 comparator 矩阵 (§6, 源码核查)
- ✅ 三方案比较与推荐 (§8)
- ✅ ComparisonReport 设计 (§7)
- ✅ 消费者修改计划 (§9)
- ✅ 待确认问题 (§11)

**不运行真实 API. 不启动新实验. 不将 helper 测试通过视为核心修复完成.**
**待用户和 Codex 确认设计后, 再进入实际实现阶段.**

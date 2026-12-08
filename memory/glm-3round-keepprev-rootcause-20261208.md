# GLM net_gate Evolver 三轮全部 KEEP PREV 根因分析 (2026-12-08, 离线 0 API)

> 产物: `outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501/`
> 日志: `outputs/rq3/xmodel_evolver_glm_netgate_20261206.launch.log`
> 用户请求: 离线分析为何 iter1/2/3 全 KEEP PREV，判断: 候选质量 / 经验在合成中丢失 / 负迁移 / 门控问题。

## 配置 (launch log L1-13)
model=glm-5.2, train_n=70, iters=3, g=4(每题4 skill 变体), covering=1, net_gate=1, max_pool=12(默认)。
失败池契约过滤 326→326 (0 infra)。S₀=1796 chars。train 覆盖式轮换 785 题/池=326。
val cache 394; **D5 重建后 val hard=207/394** (s0_cache_val_d5)，有效测定 337 (s0_infra=57 恒定排除)。

## 每轮逐一数据

| iter | S_new chars (Δ vs S₀) | rescue | regress | net | valid | cand_infra | event 分布 | 决议 |
|------|----------------------|--------|---------|-----|-------|-----------|-----------|------|
| 1 | 2213 (+417) | 33 | 40 | **−7** | 337 | 0 | neither167 both_fail97 rescue33 regress40 s0_infra57 | KEEP PREV (net↓) |
| 2 | 2827 (+1031) | 38 | 39 | **−1** | 337 | 0 | neither168 both_fail92 rescue38 regress39 s0_infra57 | KEEP PREV (net↓) |
| 3 | 2188 (+392) | 34 | 34 | **0** | 337 | 0 | neither173 both_fail96 rescue34 regress34 s0_infra57 | KEEP PREV (net= 且非更短→平) |

注: cand_infra=0 全轮 (数据干净，**非 Pro 那种网关风暴**)；net_matched==net (无 infra 污染)。
门控规则: net>best(+0) 或 (net==best 且更短) 才 ACCEPT，否则 KEEP PREV。三轮 net≤0，正确拒绝。
最终 `tf_global_skill.md` = 1796B = S₀ 本身；best_skill=1796(Δ0)。**本版本未实现 Skill 更新**。

## 训练阶段收益 (forward，健康)
- 每轮 70 题×4 变体，逐题 best_delta 大量 +1.000 (不少题某变体达全通过)，distill failed=0 (无 distiller 崩溃)。
- **训练阶段是有增益的** (在训练子集上)。

## 经验池变化 — 核心证据 (FROZEN)
```
experience_iter1.md 9905B sha 7c13f35695d3
experience_iter2.md 9905B sha 7c13f35695d3   ← 与 iter1 逐字节 IDENTICAL
experience_iter3.md 9914B sha c2e8121c277f   ← 仅 9 字节差: G0 标题 "Hand-Trace of Sample I/O"→"Hand-Trace Gate"; 正文第69行截断在 "closed"
```
- G-tag 主题集合三轮完全相同: **[G0]Hand-Trace, [G1]Complexity Bounds, [G2]I/O Paradigm, [G3]Output Format, [G4]Int Overflow, [G5]Boundary/Inequality, [G6]Degenerate Firewall, [G7]Invariants/Reductions, [G8]Math Derivation** —— 抽象主题在 Iter1 即定型，Iter2/3 **零新主题、零新技巧**。
- launch log: iter1 池 0→9895；**iter2 池=9895、iter3 池=9895 —— 训练轮次的新经验没有进入池子**。
- 三份候选 skill (2213/2827/2188B) 是**同一组 G0-G8 经验的不同排版渲染** (iter1 编号+要点, iter2 分节, iter3 精简)，实质内容一致；tf_global_skill(1796B)≈S₀。

## 为何 net 在 0 附近抖动
同一组 G0-G8 经验换措辞 → 对 val 上那批 S₀-fail 题的边际效果**近似对称**: 措辞偏好救活一些 (rescue 33-38)、同时破坏另一些已通过题 (regress 34-40)，净≈0。rescue/regress 高度相关于 phrasing 噪声，不是真实能力迁移。

## 诊断结论 (用户四选一)
- **候选生成质量不足?** 否。(a) 排除。训练 forward 大量 best_delta=+1.0, 候选 skill 在训练子集上确实有增益。
- **门控存在问题?** 否。(d) 排除。cand_infra=0 数据干净；net_gate 数学正确 (net≤0 正确 KEEP)；gate 如实反映了弱信号。
- **负迁移?** 部分。(c) 真实存在但**是对称的** (救≈破)，净效应≈0；单独不足以解释"零新经验"。
- **有效经验在合成中丢失?** **是，主因。(b) 成立。** 训练每轮产出的 per-problem 好经验，经 `merge_experiences(all_exp, current_pool)` → `CROSS_PROBLEM_MERGE` (temp0.3, max_exp=12) 后收敛回溯到**同一组 9 条抽象通用竞赛编程通则**，Iter2/3 的 330 题新训练产出**全部被合并压回 Iter1 的 9 条**，没有累积任何具体新经验。
  - 机制: merge 是把"326+ 候选"蒸馏回 ≤12 条**最泛化通则**的 LLM 压缩步骤；竞争编程域下，最泛化的 9 条几乎必然是 Hand-Trace/Complexity/I-O/Overflow/Boundary/Degenerate/Invariant/Derivation 这些"教科书常识"。因此每轮 merge 的**不动点**就是这 9 条 → 池冻结 → 候选 skill 永远是它们的重排 → net≈0。
  - 深层: 这 9 条本身就是 S₀ 已覆盖的常识层，evolver 没挖出**超 S₀ 的可迁移特化经验**;且 merge 的 max_pool=12 上限 + 强泛化提示 = 主动抹掉题特异信号。

## 一句话
不是门控坏、不是候选差，而是**经验合成 (merge) 把每轮训练增益压缩回同一组 ≤9 条泛化常识，池子冻结、无新知识累积，导致候选只是措辞变体、net 在 0 附近对称抖动，门控正确地把它们全部拒掉**。失效点在"合成/合并层"而非"生成层/门控层"。

## 不修改 (遵用户: 暂不改算法/不加轮次/不启动额外 API)
- 这是离线诊断。修复方向 (留待决策, 本文不执行): 让 merge 保留题特异经验/引入经验分层(通用+特化)/提高 max_pool/换更细粒度合成, 并用 held-out 验证新经验可迁移。相关: 任务 #46 (max_pool=12 生成/淘汰核实)。
- 下游: evolved≡S₀ → #58 三方法对比中 evolved 臂 0 请求复用 S₀ 结果, 明确报告本版本未实现 Skill 更新。GLM SkillOpt 臂独立显著 (+0.0888 CI[0.0722,0.1045])。

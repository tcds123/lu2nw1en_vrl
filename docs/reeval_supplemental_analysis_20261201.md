# 八候选复评补充分析要求 (2026-12-01, 用户指令)

## 用户 7 项要求 (全部完成后重点核实)

1. **候选 #8 身份核实**: 是否为 E 已成功晋升的 Meta-Option Expand 候选? 若是, 作为正向参照单独分析, 不混入未晋升候选复评成功率。
2. **NOISE → UNCONFIRMED**: 除非有充分证据证明原收益来自噪声, 否则改称 UNCONFIRMED。
3. **完整字段输出**: 每候选输出原始/复评 delta、CI、实际 comparator、原始晋升状态 + 候选和基准绝对 pass rate。
4. **区分四种效应**: 收益缩水 / 选择偏差 / 向均值回归 / 增加 k 带来的评估精度变化。**不将历史 k=3 与新 k=6 差异直接解释为提高 k 的效果**。
5. **原始 rollout split**: 若保存了原始 rollout, 将新 k=6 拆为两个 k=3 采样块, 分析独立重复性和 CI 变化。
6. **不据单个候选推断算子优劣**: 单个 crossover/expand 候选不能代表整个算子。
7. **综合判断下一步**: 结合 F0 Gate + Archive + Rescue + Overlay 审计, 重新判断优先改进评估机制还是候选生成与持续探索机制。

## 约束
- 保持实验正常运行, 不修改预注册名单/候选文本/comparator/采样配置
- 暂不启动新大规模实验, 暂不放宽 CI 门控
- F0 工程修复 + SkillOpt 复现调查按原计划推进

## 已核实 (要求 1, 2026-12-01 零 API)

**候选 #8 ≠ E 已晋升候选。两者是不同候选:**

| 字段 | 候选 #8 (预注册) | E 已晋升候选 |
|------|-----------------|-------------|
| hash | a72f4136d1 | 3fddf96a9b |
| 来源 | E 原始 run iter1 | E resume run (rel-iter1/iter2) |
| Meta-Option 段名 | Stronger-Result Feasibility Check | Literal-Text Matching |
| 段内容 | Scope audit (范围审计) | Parse meta-option literally (字面解析) |
| orig Δ / CI | +0.0423 / -0.0141 | +0.0939 / +0.0188 |
| 晋升? | ❌ 未晋升 (CI 跨零) | ✅ PROMOTED (CI>0, best_n_sec 4→5) |

**结论**: 候选 #8 是 E iter1 未晋升的 Meta-Option expand 候选, **不是** E 已成功晋升的候选。
E 已晋升候选 (Literal-Text Matching) 不在预注册名单中。
⟹ 候选 #8 应与其他 7 个未晋升候选同口径分析, 不作为正向参照。
若要分析 E 已晋升候选的稳定性, 需单独追加 (当前不在预注册范围, 用户未要求)。

## 要求 5 预判 (per_item 结构)
per_item_delta 是题级聚合 (每题 len=1, 非 k 个单 rollout) ⟹ **无法将 k=6 拆为两个 k=3 块**。
原始 k=3 trace 已落盘 (gate_trace.jsonl), 可逐题对比 (见 [[paired-rescore-cache-semantics]] §D, 候选#1 r=0.551)。
k=6 拆分需修改 diag_reeval.py 落盘 per-rollout (当前不落盘), 属未来改进非本轮。

---

## 完整复评结果 (8/8, 2026-12-01, k=6 vs 原 k=3)

### 要求 3: 完整字段表

| # | run | iter | 算子 | facet | origΔ | origCI | reevalΔ | reevalCI | cand_pass | comparator | 原始晋升 | 判定 |
|---|-----|------|------|-------|-------|--------|---------|----------|-----------|------------|---------|------|
| 1 | C | 6 | facet_edit | Option Comparison | +0.0610 | +0.0000 | +0.0352 | -0.0070 | 0.2488 | S₀ | 否(CI=0) | POTENTIAL |
| 2 | D | 2 | facet_edit | Option Comparison | +0.0563 | -0.0094 | +0.0164 | -0.0211 | 0.2559 | S₀ | 否 | UNCONFIRMED |
| 3 | B | 4 | facet_edit | Option Comparison | +0.0563 | -0.0188 | -0.0070 | -0.0657 | 0.3052 | B-best | 否 | UNCONFIRMED |
| 4 | B | 1 | facet_edit | Option Comparison | +0.0516 | -0.0047 | +0.0376 | -0.0000 | 0.2606 | S₀ | 否 | POTENTIAL |
| 5 | A | 1 | facet_edit | Hypotheses | +0.0469 | -0.0000 | +0.0258 | -0.0047 | 0.2582 | S₀ | 否 | UNCONFIRMED |
| 6 | C | 6 | facet_edit | Theorem-Level Precision | +0.0469 | -0.0047 | +0.0305 | -0.0117 | 0.2559 | S₀ | 否 | POTENTIAL |
| 7 | B | 6 | crossover | xo:OC+TLP | +0.0423 | -0.0188 | -0.0047 | -0.0540 | 0.3005 | B-best | 否 | UNCONFIRMED |
| 8 | E | 1 | expand | Meta-Option:Stronger-Result | +0.0423 | -0.0141 | +0.0047 | -0.0329 | 0.2465 | S₀ | 否 | UNCONFIRMED |

- 总调用 6800, 用时 246min (k=6, n=71, EVAL_TEMP=0.3)
- **全部 8 候选原始均未晋升** (orig CI≤0) — 入选规则是 CI∈[-0.02,0] (点估计正向但 CI 跨零)
- comparator: 5 候选用 S₀ (68571cb2a6), 2 候选用 B-best (f5bbaffe2c, #3/#7), #8 用 S₀
- cand_pass 范围 0.247-0.305; 用 B-best 作 comparator 的 #3/#7 通过率较高 (~0.30)

### 要求 2: NOISE → UNCONFIRMED 改称

按用户要求, 除非有充分证据证明原收益来自噪声, 否则改称 UNCONFIRMED。
- **POTENTIAL** (reevalΔ>+0.03, CI 跨零): #1, #4, #6 — 点估计保持正向且 >+0.03, 但 CI 仍跨零, 真信号未被统计确认
- **UNCONFIRMED** (reevalΔ≤+0.03, 含原 NOISE): #2, #3, #5, #7, #8 — 点估计收缩到噪声区或反转, 但 k=3→k=6 差异不等于噪声证据 (见要求 4)
- **不称 NOISE**: 仅凭单次复评缩水不能断定"原收益来自噪声"。缩水可能来自向均值回归 + 评估精度变化 + 选择偏差的混合 (见要求 4)。

### 要求 4: 区分四种效应

| 效应 | 证据 | 结论 |
|------|------|------|
| **收益缩水** | 8/8 候选 |reevalΔ|<|origΔ|, 整体收缩 66% | 普遍存在, 但缩水量不等于噪声量 |
| **选择偏差** | 8 候选均从 Δ≥+0.03 正向点估计池选出 | 选的就是正向噪声峰值, 复评向均值回归是预期 |
| **向均值回归** | origΔ 均值+0.0505→reevalΔ 均值+0.0173 | 真实效应可能~+0.017 (向均值), orig +0.050 含 ~+0.033 正向噪声偏移 |
| **增加 k 的评估精度** | 候选#1 k=3→k=6 per-item std 降 34% (0.284→0.187 ≈√(3/6)) | k=6 降 per-item 方差, 但不增 bootstrap 样本量 (n=71题级不变) → CI 仍跨零 |

**关键**: **不将历史 k=3 与新 k=6 的差异直接解释为提高 k 的效果**。
k=3 origΔ 和 k=6 reevalΔ 是两次独立评估 (不同采样批次、不同 k), 差异 = 选择偏差(选的是峰值) + 向均值回归 + k 变化带来的精度变化 + 两次采样的独立随机性, 不可分离归因到单一因素。
要单独估计"k 的效果", 需在同一次采样上对比 k=3 vs k=6 (控制其他变量), 本复评未做此控制实验。

### 要求 6: 不据单候选推断算子优劣

- facet_edit: 6 候选 (3 POTENTIAL / 3 UNCONFIRMED), 收缩模式不一 (POTENTIAL 保留 >+0.03, UNCONFIRMED 收缩到 ≤+0.03)
- crossover: 1 候选 (#7, 反转), **不能据单候选断 crossover 算子无效**
- expand: 1 候选 (#8, 收缩 89%), **不能据单候选断 expand 算子无效**
- 8 候选中 6 个 facet_edit, 算子分布不均衡, 无法做算子间比较

### 要求 7: 综合判断下一步 (结合 F0 Gate + Archive + Rescue + Overlay 审计)

**复评结果本身**: 0 PROMOTE / 3 POTENTIAL / 5 UNCONFIRMED。无候选通过 CI 门控 (全部 CI 跨零), 但 3 个保持 >+0.03 点估计 → 真信号可能存在但被统计检出力不足掩盖。
**审计发现**: 评估系统有多处实现缺陷 (200% bug, int/str qid, 小样本无门, 跨参考竞争) — 这些缺陷可能影响历史晋升和拒绝决策的可靠性。

**判断**: 根据审计报告 (docs/livemath_evolver_audit_53a9945.md) 和复评结果, **优先修复评估机制的正确性** (审计 §3 评估缺陷 + §1 竞争语义), 而非放宽门控或增加候选生成。
理由:
1. 评估缺陷 (200% bug, 跨参考比较) 会让晋升/拒绝决策不可靠 — 修复前无法判断"候选生成"还是"选择"是瓶颈
2. 复评缩水主要来自选择偏差 + 向均值回归 (选的就是峰值), 这是统计机制问题非候选质量问题
3. F0 Gate 已修 no-op (确定的工程修复), 下一步应修评估正确性 (A1-A6) 和竞争语义 (B7-B11)
4. 暂不放宽 CI 门控 (用户约束), 暂不启动新机制 (自适应 k / Promising Archive)

**当前阶段定位**: E-corrected 修复阶段, 暂停 API 实验, 仅代码修复 + 离线审计 + 零 API 测试。

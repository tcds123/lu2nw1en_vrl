# 候选有效性专项审计 (2026-12-01, 零 API)

## 触发
用户指令: overlay no-op 发现具研究价值, 全面审计 A/B/C/D/E 所有算子的真实文本变化率、no-op 率、重复率、API 消耗, 设计 Candidate Validity Gate.

## 核心发现

### 1. overlay 算子系统性失效 (83-100% no-op)
- B 5/6, C 6/6, D 6/6, E 1/1 候选为 no-op (cand 文本==parent 文本)
- 根因: donor 池枯竭 (archive CI>0 节点: C=0, D=1, B=3; select_section_donors `val_ci>0` 硬门)
- 即使 n_donors≥1, donor section 与 best 一致 → 重组=best → no-op
- B iter6 唯一有效 overlay (n_donors=2, cand≠parent) 但 Δ=-0.0047 负向
- **正 delta overlay 全是 no-op** — 其 "增益" 是 A/A 噪声

### 2. A/A 噪声分布 (18 个 no-op overlay)
- mean=+0.0023, std=0.0280, range=[-0.061, +0.056]
- **56% 正 delta (假阳性)**, 最大假增益 +0.0563
- 重复评估验证: D best-vs-best 5 iter range 0.080; C S₀-vs-S₀ 6 iter range 0.047
- **n=71/k=3 评估噪声 σ≈0.028, 单次可产生 ±5-8pp 假增益**
- CI 门控在 no-op 上未误判 (0/18 通过 CI>0)

### 3. 其他算子有效
- facet_edit: 202 个候选, 0% no-op (全部文本变化), 1 个重复文本 (B iter4/iter6 同 Hypotheses 文本, delta 不同→A/A 噪声)
- expand: 20 个候选, 0% no-op
- crossover: 1 个候选 (B), 0% no-op

### 4. 评估口径 (五 run 一致)
- eval_k=3, split=1-3-6_seed42, shuffle=0, n=71, EVAL_TEMP=0.3
- val_delta = cand_pass − parent(incumbent)_pass, 逐题聚合
- per_item_delta {qid:[单值]} len=1 (非k次采样)
- bootstrap_ci_lower: 2.5th percentile, n_boot=1000, seed=42, 题级(n=71)bootstrap

### 5. 名义 vs 有效候选
| run | 名义 | no-op | 重复 | 有效 |
|-----|------|-------|------|------|
| A | 18 | 0 | 0 | 18 |
| B | 84 | 5 | 4 | 75 |
| C | 30 | 6 | 5 | 19 |
| D | 83 | 6 | 4 | 73 |
| E | 27 | 1 | 0 | 26 |
- no-op 浪费 ~7668 API 调用 (18×71×3×2), 占 60000 预算的 ~13%

## Candidate Validity Gate (统一前置, 零 API)
- V1 文本变化: hash(cand.strip()) != hash(parent.strip()) → 失败=NOOP 跳过API
- V2 历史重复: hash(cand) 未在本run出现过 → 失败=DUP 复用历史结果
- V3 (可选) 结构完整性
- 与 Run F 自适应追加评估**分开验证** (用户指令第9条): Gate 先, F 后

## 对潜力候选复评的修正
A/A 噪声 σ≈0.028 → 预注册候选 (Δ+0.042~+0.061) 部分增益可能是噪声. k=6 (vs k=3) 预期噪声降 √(3/6)≈0.71 → σ≈0.020. 若 k=6 下仍 Δ>0.03 且 CI>0 → 真实信号; 若 Δ 收缩至噪声范围 → 部分噪声.

## 产出文件
- `rl/train/verl1/outputs/diag_reeval_20261201/candidate_validity_audit_20261201.md` (完整审计报告)
- `rl/train/verl1/outputs/diag_reeval_20261201/prereg_candidates.json` (修正后8候选)
- `rl/train/verl1/outputs/diag_reeval_20261201/prereg_candidates.json.orig` (原8候选含no-op)
- `rl/train/verl1/outputs/diag_reeval_20261201/prereg_amendment_log.md` (修正记录)
- `docs/phase2_issues.md` Issue #27 (rescue_on_reject 死标志)

## 下一步
1. 零API审计完成 → 设计 Candidate Validity Gate 代码 (待 F 验证)
2. 真实潜力候选复评 (k=6, 8 候选, 需 API) — 待 API 释放或与 C L2/L3 排队
3. Run F: Adaptive Evaluation Evolver 设计 (以 E 为基础, Gate 前置 + 潜力追加)

## Run F 四模块重构 (用户 2026-12-01)

### 五个问题框架
| 问题 | 当前证据 | 性质 |
|------|----------|------|
| Overlay 大量 no-op | 83-100% 无文本变化 | 已确认工程缺陷 |
| Rescue 未实现 | 参数存在但 math 线无逻辑 | 已报告的实现缺失 |
| Donor 池缺乏有效策略 | val_ci>0 限制潜力候选参与组合 | 搜索机制限制 |
| 评估噪声较大 | A/A σ≈2.8pp, 最大表观收益 +5.63pp | 已观察到的统计问题 |
| 持续进化困难 | B/D 后期停滞, C 全程零晋升 | 多因素共同作用, 根因待验证 |

### 核心洞察 (用户)
此前研究"如何让候选通过门控", 未充分检查"未通过门控的候选是否还有机会参与后续进化"。这很可能是突破口。当前 Archive 在部分搜索路径上更接近历史记录库, 而非活跃进化种群。

### F0-F3 模块
- **F0** Candidate Validity Gate (确定实施, V2需细化: 区分完全相同无效操作/可复用缓存/有目的重新验证)
- **F1** 噪声感知候选评估 (等待复评, 不提前认定 k↑一定解决)
- **F2** 探索与晋升分离 (**重点设计**, Promising→Exploration Pool→refine/combine→Confirmation Gate, 正式晋升门槛不再限制搜索空间)
- **F3** Rescue/Archive/Overlay 协同 (不照搬 AIME v2, 让潜力候选有有限探索资格, 组合产物仍过严格门)

### 术语修正
- 56% 是"零效应下正向点估计比例", 非"假阳性率"
- 0/18 A/A 通过 CI 门 → 支持保留严格门控

### ETA 修正
- 28 RPM × 6816 calls = ~4.1h 纯发起 (非 2h)
- 实测 28.0 calls/min, ETA ~3.7h

### 研究优先级 (两条线同步)
- P0: 复评(运行中) + 审计(完成) + SkillOpt复现/原生重跑/GEPA (保留, 不推迟)
- P1: F0(可准备) + F1(等复评) + F2(重点) + F3(待设计)
- P2: Flash跨模型(保留) + 多seed(暂缓)

### 总研究方向: Noise-Aware Skill Evolution
回答三问题: 如何避免无效搜索? 如何识别真实有效但证据不足的策略? 如何让这些策略继续进化形成可靠全局改进? → 突破"首次晋升后长期停滞"。

## paired_rescore 缓存语义分析 (2026-12-01, 零 API)

### 关键发现
1. **candidate 重新采样**: ✅ 每次独立采样 k 次, 无 HTTP 响应缓存
2. **comparator(base) 重新采样**: ✅ 每次独立采样, 不复用 s0_cache (eval_paired 无 s0_cache 参数)
3. **无 HTTP 响应级缓存**: _chat_messages_impl / _post_chat_completion 每次真实 API
4. **不同候选不共享基准缓存**: base 各自重新采样, 无共享基准误差 (统计干净但费 API)
5. **base 重复采样浪费**: S₀ 在 D 中被作为 base 重新采样 58 次, 可缓存节省 ~17253 calls/run (但引入共享偏差)
6. **胜者诅咒已证实**: D iter2 晋升 best_val_delta=+0.0704 (含~0.028噪声), iter3-6 的 55 候选 0 个超过, 最高 +0.0563 差 -0.014。晋升条件 `>best_val_delta` (非 >0) 导致噪声峰值压制后续晋升

### Bootstrap 稳定性 (任务2.4)
- 候选#1 原始 CI=+0.0000 **非真实零值**: n_boot=10000 时 CI=-0.0047, 5 seed 波动 [-0.0047, 0.0000]
- CI 精度 ≈ ±0.005, "CI=0" 候选实际可能略低于零
- k=6 复评 CI 更稳定 (1000 vs 10000 一致 -0.007), 但 5 seed 仍有 ~0.007 题级波动

### 统计口径修正
- "56% 假阳性" → "56% 正向点估计比例" (零效应下正delta比例)
- sigma=0.028: 18 个 A/A delta 的样本标准差; 极差=0.117; 最大绝对误差=0.061
- 7668 (no-op浪费) vs 8094 (Gate节省含重复): 口径统一, 7668=no-op子集, 8094=全部blocked
- base 重复采样浪费 ~17253 calls/run (D) > no-op浪费 7668, 但缓存引入共享偏差

### 增 k 的实际作用
- 降 per-item pass_rate 方差 (σ_single 降 0.71 倍)
- 不增 bootstrap 样本量 (n=71 题级不变)
- 不消题目异质性
- 不消胜者诅咒 (只是峰值更接近真实效应)
- base 仍独立采样

### 产出
- docs/paired_rescore_cache_semantics_20261201.md (完整缓存语义分析)

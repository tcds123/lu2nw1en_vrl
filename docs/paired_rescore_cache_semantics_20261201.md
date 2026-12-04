# paired_rescore 缓存语义分析 (2026-12-01, 零 API)

## 用户关注问题 (任务 2.2)
1. candidate 是否重新采样?
2. comparator 是否重新采样?
3. 是否复用历史 incumbent cache?
4. 不同候选是否共享基准缓存?
5. 晋升后基准统计量如何更新?
6. 是否可能存在胜者诅咒, 导致后续晋升困难?

## 核心结论

### 1. candidate 重新采样: ✅ 是
eval_paired(items, cand_skill, base_skill, stage, k) → _run_batch(cand_skill, stage+"_cand") → run_one(item, cand_skill, stage+"_cand", k) → chat_target → _post_chat_completion (真实 HTTP, 无缓存)。每次 eval_paired 调用, candidate 独立采样 k 次。

### 2. comparator (base/parent) 重新采样: ✅ 是
eval_paired → _run_batch(base_skill, stage+"_base") → run_one(item, base_skill, stage+"_base", k) → 真实 HTTP。base 每次 eval_paired 调用独立重新采样 k 次, **不复用 s0_cache** (eval_paired 无 s0_cache 参数, 与 eval_on 不同)。

### 3. 是否复用历史 incumbent cache: ❌ 否
`_chat_messages_impl` 和 `_post_chat_completion` **无 HTTP 响应级缓存**。每次调用都是真实 API 请求。唯一的 "缓存" 是:
- `s0_cache.json`: S₀ baseline 的预计算 pass_rate 快照 (仅 eval_on 路径使用, paired_rescore 路径不用)
- `budget_guard`: monkey-patch _post_chat_completion 做预算计数, 不缓存响应

### 4. 不同候选是否共享基准缓存: ❌ 否 (独立采样)
同轮同 parent 的多个候选, 各自独立调 eval_paired → base 各自重新采样。**无共享基准误差** (delta = cand_pass - base_pass 的 base 噪声独立于其他候选)。

**但**: 同一 parent skill 被作为 base 重复采样多次 (S₀ 在 D 中被评估 58 次), 每次独立采样。这是 API 浪费但统计上更干净 (无共享偏差)。

### 5. 晋升后基准统计量如何更新
best_node 更新条件 (skill_evolver_math.py:3184):
```python
if child.val_delta > best_val_delta and child.val_ci > 0:
    best_val_delta, best_val_ci, best_skill = child.val_delta, child.val_ci, child.skill
```
晋升后, `best_val_delta` 更新为晋升候选的 delta, 后续候选需超过此值才晋升。**基准统计量不缓存** — 每个候选的 base (parent) 独立重新采样, 晋升只更新 best_val_delta 阈值, 不更新 base 评估缓存。

### 6. 胜者诅咒: ✅ 已证实
**机制**: 晋升条件是 `child.val_delta > best_val_delta` (非 >0)。首次晋升确立 best_val_delta, 若该值被正向噪声抬高, 后续候选需超过此噪声峰值才能晋升 → 晋升越来越难。

**D run 实证**:
- iter2 晋升: OC Δ=+0.0704 CI=+0.0235 → best_val_delta=+0.0704
- iter3-6: 55 候选, 23 个正向, **0 个超过 +0.0704**
- 最高潜力候选 Δ=+0.0563 (差 -0.014 未达 best_val_delta)
- +0.0704 本身可能含 ~0.028 A/A 噪声 (σ≈0.028), 真实效应可能 ~+0.042

**胜者诅咒的统计本质**: k=3 下 A/A σ≈0.028, 晋升取的是正向噪声峰值。后续候选需击败此峰值, 但它们的 delta 也有独立噪声 → 概率上越来越难超过。这不是门控"过严", 而是晋升标准被噪声膨胀。

## 补充发现

### A. base 重复采样的 API 浪费 (重大)
| run | 候选数 | 唯一parent | base重复采样 | 可缓存节省 |
|-----|--------|-----------|-------------|-----------|
| A | 18 | 2 | 18 | ~3408 calls |
| B | 84 | 3 | 84 | ~17253 calls |
| C | 30 | 1 | 30 | ~6177 calls |
| D | 83 | 2 | 83 | ~17253 calls |
- S₀ 在 D 中作为 base 被重新采样 58 次 (每次 71×3=213 calls)
- 若 base 可缓存 (同 parent+同 items+同 k+同 temp), 节省 ~17k calls/run
- **但缓存 base 会引入共享基准误差** (delta 间相关性) — 需权衡

### B. delta 噪声结构
- paired delta = cand_pass - base_pass, 两项独立采样
- σ_delta ≈ √(σ_cand² + σ_base²) ≈ √2 × σ_single ≈ 1.41 × 0.028 ≈ 0.040
- (A/A 测得的 σ≈0.028 是 cand==base 时的 delta, 此时 σ_delta=√2×σ_single 但两项完全相关 → 实测 0.028)
- 增 k 降低 σ_single → σ_delta 降低, 但 bootstrap 单位是 n=71 题 (不增)

### C. CI 精度与 seed 敏感性 (任务 2.4)
- bootstrap_ci_lower: 2.5th percentile, n_boot=1000, seed=42
- **候选#1 原始 CI=+0.0000 不是真实零值**: n_boot=10000 时 CI=-0.0047, 5 seed 波动 [-0.0047, 0.0000]
- CI 精度 ≈ ±0.005, "CI=0" 的候选实际可能略低于零
- k=6 复评 CI 更稳定 (1000 vs 10000 一致), 但 5 seed 仍有 ~0.007 波动 (题级 bootstrap 固有)

## 对增加 eval_k 的实际作用 (用户关注)
1. **降低 per-item pass_rate 方差**: k=6 vs k=3, σ_single 降 √(3/6)≈0.71 → per-item delta 更精确
2. **不增加 bootstrap 样本量**: bootstrap 在 n=71 题级, k 不影响题数
3. **不消除题目异质性**: 同批题加 k 降模型生成随机性, 但题间收益差异不变
4. **不消除胜者诅咒**: 增 k 降噪, 但晋升仍取 best_val_delta 峰值, 只是峰值更接近真实效应
5. **base 独立采样不变**: k=6 下 base 仍每次独立采样, 无共享基准误差

## 统计口径修正 (任务 2.1, 2.3)
- "56% 假阳性" → **"56% 正向点估计比例"** (零效应下正delta比例, 非假阳性率)
- 0/18 通过 CI 门: 18 个 A/A (cand==parent overlay) 的 bootstrap CI 均 ≤0
- ~7668 (no-op浪费) vs ~8094 (Gate节省): 7668 = 18 no-op × 71×3×2; 8094 含重复候选, 需统一范围
- sigma=0.028: 18 个 A/A delta 的样本标准差 (非方差/极差); 极差=0.117 (-0.061~+0.056); 最大绝对误差=0.061

### D. k=3 vs k=6 逐题稳定性 (候选#1 实测, 回答用户"原始rollout可否split")

**前提**: per_item_delta 是题级聚合 (每题 len=1, 非 k 个单 rollout), **无法 split 成两个 k=3 块**。
但原始 k=3 trace 已落盘 (gate_trace.jsonl), 可与 k=6 复评逐题对比:

| 候选#1 (C iter6 OC) | k=3 原始 | k=6 复评 | 变化 |
|---------------------|---------|---------|------|
| 点估计 Δ | +0.0610 | +0.0352 | -42% (噪声峰值削平) |
| per-item std | 0.2835 | 0.1867 | -34% (≈√(3/6)=0.71 预期) |
| 题级 Pearson r | — | 0.551 | 中等相关, 同向不完全一致 |
| 正向题数 | 16/71 | 17/71 | 基本稳定 |

**逐题方向分析 (top-15 k=3 正向题)**: 8/15 同向保持, 7/15 反转到 0 或负。
k=3 的极端正向题 (+1.000/+0.667) 在 k=6 下被拉回 (+0.833/+0.167), 证实 k=3 峰值含采样噪声。
**结论**: k=6 降噪有效 (std 降 34%, 峰值削平), 但题级方向仅中等稳定 (r=0.55), 部分 k=3 正向是单次采样侥幸。增 k 降的是 per-item 方差不是题间异质性 → CI 仍跨零因 n=71 题级 bootstrap 不受 k 影响 (与 §"对增加 eval_k 的实际作用" 一致)。

## 产出
- 本文档: `docs/paired_rescore_cache_semantics_20261201.md`
- 更新审计报告: `docs/candidate_validity_audit_summary_20261201.md`

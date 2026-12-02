# D4 门控证据层 — 预注册 (0 API, 设计阶段)

日期: 2026-12-01 · 状态: **预注册，未实施** · 不改冻结算法 · 不降低门控标准 · 不发起任何付费请求
前置: `memory/d4-gating-mechanism-audit-20261201.md` (机制现状), `docs/p0_3_train_val_expansion_recommendation.md` (数据侧), `docs/phase2_issues.md` #146 系列

> 目标: **提高门控所依赖的证据质量**，不是放宽门控。所有机制只作用于 val 选择阶段；test 仍只做最终报告。

---

## 0. 现状 (为什么需要证据层)

```python
new_pass, new_delta, _, _ = eval_on_routed(val_items, S_new, s0_cache_val)   # 每题 1 次 temp-0
accepted = new_delta >= best_val_delta                                       # 单点比较, 无 CI, 无重采样
```

三重问题叠在一起：
1. **噪声**: val 门控只在 S₀-fail 的 100 道 val cache 上做，delta 以"题数"计 → 1 题 = 1 pp；门控 sd ≈ 5 pp（见 P0-3 §4），与要检测的效应（~2.7 pp）同量级。
2. **路由偏差**: routed 只在 S₀ 失败题上跑候选，使回归结构性为 0，真实回归要到 test retention 才看到，**从不阻止晋升**。
3. **分母污染**: infra 失败（`agent_ok=False`）不查，S₀ 侧恒输；GLM 当前 train80 中 26/80、val100 中 34/100 是 infra —— 这样的 cache 直接进门控等于用网络故障做选择。

## 1. 预注册机制 (四项，均可独立开关，各自报告)

### M1. Paired rescore（同题重复采样）
- **目的**: 分离"候选真实更好"与"temp-0 单样本运气"。
- **做法**: 对门控 delta 改变的题（|Δ_i| ≠ 0 的题）额外跑 R 次候选（temp 0），S₀ 侧视为已知（hard 二进制，不做重采）。
- **统计量**: 每股取重复样本的多数票（R=3 → ≥2 票）；报告 paired McNemar 精确 p（rescue vs regression，仅计数题）。
- **预算**: 额外 ≤ |Δ 改变的题| × R 次候选调用；R 默认 3。
- **晋升条件**: M1 生效时，`accepted` 改为 `new_delta > best_val_delta`（严格改善）**且** McNemar p < 0.05（双尾）。即：**门控更严，不是更松。**

### M2. Adaptive re-eval（基于二分置信上界）
- **目的**: 在"明显赢"与"明显输"之间不做无谓采样，只在边界上花预算。
- **触发**: 对 delta 改变的题逐题做 1-sample UCB：`ucb_i = hard̄_i + sqrt(2 ln(1/δ)/n_i)`，δ=0.1。Δ_total 的区间 = [Σ lower, Σ upper]。
- **规则**: 区间整体 > 0 → 接受；区间整体 ≤ 0 → 拒绝；跨 0 → 对该题再采 R_add=2 次，最多 M_max=2 轮（每题总轮 ≤ 3×原来的 1 次）。仍跨 0 → **视为不改善（拒绝）**（保守，宁可不晋升）。
- **预算上限**: 每题 ≤ 6 次候选调用；整轮 ≤ 600 次（val 395 全量时），超限的题按当前多数票定。
- **与 M1 的关系**: M2 ⊃ M1，二选一，不能同时开。

### M3. Success preservation（成功行为保护，从诊断升为门）
- **目的**: 防止"routed 里救援多了，但真实回归也多了"的候选被晋升。
- **做法**: 在 S₀-pass 的 val 题（val cache 内 ~68% 的题）上跑候选 1 次，计算 `regress_count`。
- **门控**: `accepted` 还需 `regress_count / n_s0_pass ≤ ρ`，ρ = 3%（val 100 → 2 题；val 395 → 12 题）。
- **预算**: +n_s0_pass 次候选（val100 → ~68；val395 → ~270）。
- **注意**: 只做阻塞，"净收益"仍由 routed delta 决定；regress 不被 delta 抵消。

### M4. Stratified evaluation（子集门控，不替代总门控）
- **目的**: 防止整体 delta 被一个题型吃掉、另一题型净负（D1′ 49 道回归 = 某类题型的系统性退化）。
- **分层**: 路由类型（stdin / fncall_def / fncall_cls）× 难度（interview / competition）。路由类型用 `appsplus_contract_oracle.route`（与 P0-2 runner 同一实现），不用 legacy `isinstance(list)` 猜测。
- **门控**: 总门控保留；**新增**两个子集门：每个有 ≥ 15 道 S₀-fail 题的路由类型不得净负（delta_sub ≥ 0）；fncall 子集至少不得比 S₀ 更差 3 题。
- **预算**: 0 额外（复用 M1~M3 的调用结果）。
- **报告**: 每个子集的 n、delta、McNemar p。

### M5 (候选, 未预注册). Conditional experience
- 经验池按题型分区注入（fncall 题只注入 fncall 经验）。实现面大（改 `compose_global_skill` 签名），且 D2′ 未结论"经验通道是否有效"，**本轮不预注册**，留作 D2′ 之后。

## 2. 组合与预算 (每 iter, val 侧增量)

| 组合 | 额外调用/iter | 说明 |
|---|---|---|
| 现状 | 0 (val 门控已含 ~100) | 单样本 |
| 现状 + M3 | +~68 (val100) / +~270 (val395) | 最便宜的回归保护 |
| 现状 + M1 (R=3, 仅 Δ 改变的题) | +~2×|Δ改变题|×1 … 最多 ~200 | 与 M3 可叠加 |
| 现状 + M2 | 边界题重采，≤ 600 | 与 M3 可叠加 |
| 全开 (M1+M3+M4) | ≤ 100 + 200 + 270 ≈ 570/iter (val395) | +M2 则封顶 600 |

**下轮 API 预算（只做一次对照实验，不做网格搜索）**:
- 基线重跑（新数据配置: Train790 + Val395 全量 S₀）: S₀ val 评测 395 次 + 3 iter × (1997 + 门控) ≈ 6000 次 / 模型 / 轮
- 门控实验: 两个组合（`M3` 与 `M3+M1`），各 1 轮 × 3 iter ≈ 2 × 6500 = 13000 次
- 合计约 **19000 次请求 / 模型**；Flash 先做，Pro 视 Flag 结果，GLM 的 S₀ 必须先修 infra（34/100 → 目标 <5%）。
- **前置门槛（不满足不开跑）**: val S₀ cache 无 infra；train790 新增 710 题契约审计通过；train_n 截断告警上线；`max_pool` 分层合并方案批准。

## 3. 统计控制

- **判据不变**: 对照组 = 同数据配置下的单样本门控基线；两组各自 1 轮，报告 accepted 轮的 val delta 与最终 test delta。
- **多重比较**: M4 子集报告 3~6 个 p 值 → Holm 校正；晋升仍只用总门控 + 子集门，不看 p 的"最小者"。
- **不做**: 不做迭代次数/温度/g 的网格搜索；不在 test 上选任何参数。
- **失败即结论**: 若门控证据层让 accepted 轮数减少但 test delta 不升（甚至降），结论为"门控噪声不是瓶颈" → 转回 D2′（信号侧）。

## 4. 不变项

- 冻结算法 `tf_skill_optimizer_appsplus.py` 本轮不改一行；M1~M4 以新 runner/实验配置实现（`runner_v2_contract_route` + `gate_evidence_v1`），版本哈希写入每条记录。
- test 2765 只在最终报告；不据 test 具体失败挑 val 题或调参。
- 不降低门控标准：M1/M2 让接受**更难**；M3/M4 是新增必要门。

## 5. 决策点 (需用户裁决)

1. M1 vs M2 二选一（M1 解释性强、预算可控；M2 更省但随机化更复杂） — 推荐 **M1**。
2. M3 阈值 ρ=3% 是否合适（当前 D1′ 观测回归约 1.8%，ρ 略松于历史）。
3. 子集门强度：只"不得净负"，还是"不得净负 3 题以上"。
4. GLM 的 infra 修复是否作为 D4 启动前提（推荐: 是）。

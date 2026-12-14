# 下一阶段实验方案与预算测算 (2026-12-14, Stage 4 收官)

依据: Stage 4 三份 memory (formal-test-routed-beats / resguard-gate-and-regression /
train-val-synergy) 的新发现。**原则不变**: 不依据 test 结果推进阶段; test 仅最终一次性确认;
每阶段有可追溯产物 + 独立 k 省; 阶段间人工确认; token 计 (无内置单价表, 费用按实际账单, 不编造单价)。

Token 基线 (实测, 沿用 `docs/next_round_api_budget.md`): rollout 平均 prompt 1624 / completion 1571 ≈ 3195 tok/call;
截断/重试 ≤1.1x 余量。

---

## 0. Stage 4 研究发现 → 方案约束 (为什么这样设计)

| 发现 | 来源 | 对方案的约束 |
|------|------|-------------|
| 胜负在 **救回率** (routed 0.306 vs soft 0.242), 回归率两臂相近 (12.9% vs 16.9%) | formal-test | 门控主序 = rescue_frac; 回归作硬约束非主序 |
| val 回归率真实显著 (11-18%, CI 下界>0) | resguard | tau=0 误杀全部救回型候选 → tau 取相对上限 (~0.13-0.15) |
| **多候选 OR 组合 net=+40 是评测支点假象** (回归腰斩靠"任一没回归"); 真实需 2x API + oracle | train-val | **不为组合花 2x API**; 单候选才是真实上限 |
| 候选高度冗余 (独特贡献 3-5/44, 18-21%) | train-val | 候选生成多样性是真瓶颈 → 改 rewriter diversity 约束 |
| 39% 救回是"孤证" (仅 1 候选救回) | train-val | 孤证救回降权, 一致救回 tie-break |

**净结论**: 下阶段**先修"救回驱动+回归保护门控 (A_resguard)"与"候选多样性"两个 0-API 改进**,
再花 API 实测; 不碰组合 (假象)。

---

## 1. 阶段 P1 — A_resguard 门控接入 (0 API 可行性验证 + 小 API 实测)

### P1a (0 API) — 把 A_resguard 接入 evolver gate, 离线 mock 已就绪
- 产物: `scripts/resguard_gate.py` 已实现 (`compute_resguard_stats` / `resguard_decision` / `combo_stats`),
  5 边界 mock 全过; valc2 4 候选离线重判完成。
- 待做: 在 `tf_skill_optimizer_appsplus.py` 加 `gate_mode="resguard"` 分支 (复用 eval_net per_item),
  tau 参数化, 默认 0.13; **只在 val 上判, 不引入 test**。0 API, 纯代码 + 单测。
- 产出: 单测 (mock per_item 表) + gate 对照日志 (valc2 上 resguard vs routed vs soft 的选择轨迹)。

### P1b (小 API) — 单候选 vs A_resguard 单轮受控对照
- 在 **val395** 上跑一条 A_resguard 单轮进化 (T=1) vs 同种子 routed 单轮, 配对 val395 delta。
- calls: 2 线 × (train S0) + 2 线 × (val395 eval)。train S0 可复用 (若有), val395 eval ≈ 2×395×k。
  - **推荐 k=3**: 2 × 395 × 3 = **2370 calls ≈ 7.6 M tok**。
- 判据 (预注册): A_resguard 的 val395 rescue_frac ≥ routed 且 regress_frac ≤ routed → 进入 P2; 否则记录并停 (S2 算法否决需 ≥3 独立 fp, 单轮不否决)。

## 2. 阶段 P2 — 候选生成多样性改进 (0 API 设计 + 小 API 实测)

### P2a (0 API) — rewriter diversity 约束
- 改 `rollout_group` 的 variant hint: 从"take a different angle"升级为**显式互补约束**
  ("不要重复前序变体已覆盖的 fail_reason 桶; 优先攻击尚未被 G 变体覆盖的失败模式")。
- 离线验证: 用 valc2 现有 4 候选算 diversity(独特贡献) 作基线 (18-21%), 新方案期望 >30%。
- 产出: 改后的 hint 文本 + 单测 (确保不破坏既有 G 变体生成) + 基线记录。

### P2b (小 API) — G 变体 diversity 对照
- 同一 train 失败池, 同 G=4, 旧 hint vs 新 hint, 各跑 1 轮, 量 union 救回 / 独特贡献。
- calls: train 失败池 n_fail × G × 2 (旧/新)。n_fail 若是 88 (val) 或 train 失败池 (预注册 <40) → G=4:
  - 若 n_fail≈40: 40×4×2 = **320 rollout calls ≈ 1.0 M tok**; + val eval 2×395×3=2370。
  - 合计 ≈ **2690 calls ≈ 8.6 M tok**。
- 判据: 新 hint 的候选 union 救回 ≥ 旧 + 5 题 且 regress 不升 → 采纳。

## 3. 阶段 P3 — 失败学习规模扩容 (train 80 → 790, 条件性)

- 保留 `next_round_api_budget.md` 阶段 3b 的 47 M tok 粗估; **仅当 P1/P2 显示算法改进有效后才申请**
  (停止规则 S1 不变: 不显著不否决扩容, 但算法负向也无需先扩规模再修算法)。
- 若 P1b/P2b 显著正 → 可直接在扩容前先固定改进算法, 扩容只是放大已验证增益, 降低 47 M 的打水漂风险。

## 4. 阶段 P4 — 跨模型横向 (GLM/Pro 各一次)

- 已有 GLM routed 正式 test (+4.7pp SIG) / Pro Evolver vs SkillOpt (+2.7pp SIG) 作历史锚。
- 改进算法 (A_resguard + diversity) 在 GLM/Pro 各跑 1 条 val395 受控对照确认一致性。
- 各模型独立预算 (不可复用 S₀): 每模型 ≥ 395×k + 训练 rollout; 量级同 P1b。

---

## 5. 预算汇总 (token, 不含单价)

| 阶段 | 性质 | calls | est. tokens | 前置/判据 |
|------|------|-------|-----------|-----------|
| P1a | 0 API | 0 | 0 | 立即 (代码+单测) |
| P1b (k=3) | 小 API | ~2370 | ~7.6 M | P1a 单测过 |
| P2a | 0 API | 0 | 0 | 立即 (设计+单测) |
| P2b | 小 API | ~2690 | ~8.6 M | P2a, n_fail 校准后 |
| P3 | 扩容 | ~9600 | ~47 M | PS1 停止规则 + P1/P2 正向 |
| P4 (每模型) | 横向 | ≥1200 | ≥3.8 M | P1b 通过 |

**首阶段 (可立即申请)**: P1a + P2a 全 0 API (代码 + mock), 0 成本, 先完成, 不依赖任何付费。
**首批付费**: P1b 7.6 M tok (需人工确认后启动; 不在本指令范围内擅启)。

## 6. 预注册判据 (在看任何结果前锁定)
- **门控胜出**: A_resguard val395 rescue_frac ≥ routed 且 regress_frac ≤ routed + 0.05 (容差)。
- **多样性胜出**: 新 hint union 救回 ≥ 旧 + 5 且 regress 不升。
- **不否决规则**: 单轮"不显著"不否决算法 (沿用 S2, 需 ≥3 独立 fp 且明显有害)。
- **禁用 Test 调参**: 所有 tau / hint / 门控选择只在 val 或 train 上定; test 仅最终一次确认。

## 关联
[[resguard-gate-and-regression-finding-20261214]] · [[train-val-synergy-research-20261214]] ·
[[formal-test-routed-beats-s0-20261212]] · docs/next_round_api_budget.md · docs/d4_gate_evidence_preregistration.md

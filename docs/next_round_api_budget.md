# 下一轮 API 预算 · 分阶段 (2026-12-01, 设计; 本阶段 0 API)

依据: 交接指令 "当前阶段 0 API; 新版协议和预算确定后继续实际实验"。
原则: 每阶段结束有**可追溯产物 + 独立 k 省**; 阶段间须人工确认后才进入下一阶段; 不依据 test 结果决定是否继续。

价格: `configs/models_aimp*.yaml` / `qwen_backend.py` **无内置计价表** → 本预算只报 token 与 call 数, 费用按实际账单核算, 不编造单价。
Token 基线来源: `appsplus-skillopt-flash-20261111-v2/train/summary.json` 的 `token_summary` (实测):
rollout 平均 prompt 1624 / completion 1571; analyst prompt 24379 / completion 568; merge/ranking/meta 同类小量级。

## 阶段 0 — 缓存复用 (0 API) ✅ 已完成

| 项 | 内容 | 产物 |
|----|------|------|
| 710 新增 train 契约审计 | 参考解跑契约, 0 API | `outputs/rq3/p0_2_contract/new710_summary.json` |
| val395 S₀ 复用 100 道 | 复用 arm1 缓存 response, 运行时形态重判 | `rejudge_20261201_183452/` = **65/99 PASS (0.657)** |
| 待重做项 | 见 `docs/p0_3_expansion_contract_audit.md` §6 / `memory/p0-baseline-reliability-20261201.md` | 0 API |

## 阶段 1 — val395 S₀ 补齐 (≈295 calls, 最优先)

- 需新跑: **295 道** (有效 394 − 99 有效缓存; 坏题 3011 不进分母 → 单列 `contract_bad`)。E6 (S₀), temp 0, k=1, cap=16384, 重试 5。
  - 缓存 99 道必须经 v2 evaluator 重判 (Issue #153) 后才能计入基线; 5 道 backend fncall (3571, 4870, 5473, 6775, 6992) + 2 道假失败 (3606, 1843) 单列复核。
- 预计 token: 295 × (1624 + 1571) ≈ **0.94 M tokens**; 截断/重试按 ≤1.1 M 预留。
- 门控: 295 道中 infra 失败 (agent_ok=False) 必须重跑补齐, **不得进入失败池**; 契约坏题 (3011) 不进分母。
- 产出: val395 S₀ 完整基线 (逐题 response + pass) → 之后一切 delta 门控的锚点。
- 脚本: `scripts/p0_val395_s0_runner.py --run`。

## 阶段 2 — 单代 Delta 门控对照 (KEEP PREV vs 接受候选)

先决条件: 阶段 1 完成 + P0-4 D4 证据层预注册 (`docs/d4_gate_evidence_preregistration.md`) 定稿。

- 一组对照 = **2 次完整 val395 评测 (基础 S₀ 与候选 S)** = 2 × 395 × k。
  - k=1: 790 calls ≈ 2.5 M tokens; k=3 (降噪声): 2370 calls ≈ 7.5 M tokens。
  - **推荐 k=3** (val 395 题量大, k=1 单题硬币翻转主导 delta 噪声; 参考闭合)。
- 若需重采样 (rejection/多候选), 每多一个候选 +1 次评测 (395×k)。

## 阶段 3a — Train790 S₀ 全量评测 (2026-12-02 准备完成, 0 API, 待批准)

> 交接第 5 项。详见 `docs/p0_train790_s0_prep_20261202.md` + `outputs/rq3/p0_train790_s0/`。**与下方"训练扩容"分开**——此项仅是 S₀ 全量评测, 不改 Evolver。

- 有效题 **785** (full train 790 − 5 坏题 1333/5199/5743/6090/7413); **无可复用 response** → **live 784** (仅坏题 5743 除外)。
- 实测 per-call 2790 tok (Val394 实测) → **~2.19 M tokens**; **申请 cap=776** (784×~1.1 retry 余量)。
- 提案 `budget_train790_s0.json` status=`PROPOSED_AWAITING_APPROVAL`; 未改 APPROVED 前 runner 拒启。
- 跨集近重复: train–val 仅 3953↔3011(坏题) 同题族 → val 无污染; test 未泄漏。
- evaluator `appsplus_eval_v2` sha `6c3e5744…` (同冻结 Val394), 评测路径 0 网络。

## 阶段 3b — 失败学习规模扩容 (train 80 → 790); 可选

- 参照 SkillOpt 实测调用结构: rollout 2240 calls (observed), 其余 ~85 calls。
- TF Evolver 口径 (G=4, iters=3): train 题数 × G × iters:
  - train 80: 960 calls ≈ 4.8 M tokens (rollout 平均)
  - train 790: 9480 calls ≈ 47 M tokens — **按 §停止规则 S1 的扩容判据申请** (数据规模假说, 不要求阶段 2 已显著)。
- 同 g/temp 下 round 间比较须同口径; 该 token 量远超现有实测, 属粗估, 申请前应先用小样本校准单题 token。

## 阶段 4 — 模型横向验证 (Flash 最终 / Pro / GLM)

- 各模型独立预算, **不共享**阶段 1–3 的 S₀ 缓存 (模型不同 → 不可复用)。
- 每个模型至少: val395 S₀ (395×k) + 一条已确认算法线的单次门控对照。
- Pro/GLM 研究线保持开放; 不在本轮因历史负向结果否定。

## 预算汇总 (token, 不含单价)

| 阶段 | calls | est. tokens | 前置 |
|------|-------|-----------|------|
| 0 | 0 | 0 | — |
| 1 | 295 | 0.94 M | 无 (可立即申请) |
| 2 (k=3) | 2370 | 7.5 M | 阶段 1 + D4 定稿 |
| 3 (train790, 若批准) | ~9600 | ~47 M | 停止规则 S1 (b)/(c) |
| 4 (每模型) | ≥790×k | ≥2.5 M | 阶段 2 |

## 停止规则 (2026-12-02 修订, 预注册于阶段 2 结果前)

> 修订理由 (用户指令): 训练数据不足本身是当前待验证的研究假设, 不能仅因小规模实验不显著而否决扩大规模。
> 停止规则与最终统计标准分离: **统计标准不降低**, 只定义何时扩容/何时停。

- 任一阶段 infra 失败率 >5% → 暂停, 先查基础设施 (见 Issue #152)。
- 不以 test 表现决定阶段推进; test 只用于最终一次性确认。
- **S1 (阶段 2 → 阶段 3 扩容判据, 必须在看阶段 2 结果前写入日志)**
  1. infra 失败率 ≤5% 且 有效 val 题数 ≥387 (≥98%);
  2. 以下任一成立即进入阶段 3 (train 80 → 790):
     a. delta 点估计 ≥ 0.02;
     b. **数据规模假说检验未否定**: 阶段 2 中"train 失败池 (修正口径) 有效样本 n_eff" < 训练收敛所需
        (预注册阈值 n_eff < 40, 由 arm1 观测: 80 题池中仅 6 道可信真失败), 且 **没有任何内部信号显示**
        train_n=80 下已饱和 (留出 train 子集 S₀→S 的 delta 仍 >0 或训练后仍存在未利用的 S-fail 题);
     c. 阶段 2 不显著 (CI 跨零) 且点估计 ∈ [−0.01, 0.02) 且 (b) 成立 → **扩容, 而不是停止**。
  3. 只有当 (a)/(b)/(c) 全部不成立, 或 infra 持续异常, 才停止阶段 3; 停/进必须在日志中记录依据项。
- **S2 (算法否决判据, 独立于扩容)**: 仅在 e 系列 ≥3 个独立 fp 的 val395 delta CI 整体 <0 且效应量 ≥0.02 (明显有害),
  或某算法在受控 A/B 中间接造成 Evolver 退化机制被复现 ≥2 次时, 才否决该算法; **"不显著"永不构成否决**。
- 统计标准不变: val395 (S₀ vs S) 配对 bootstrap 95% CI; 最终算法版本只在 val 上选, test 见一次。

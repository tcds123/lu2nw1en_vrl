# Pro / GLM 合并预算 (2026-12-02, 0 API, 提交待批准)

> 对应交接任务 7: 分模型列 S₀ / SkillOpt / Evolver / 正式 Test 评测及重试预算; 相同配置 S₀ 共享复用。
> **原定双模型 2594 次累计 cap 仅覆盖 S₀, 不含新增 SkillOpt/Evolver/Test 成本**。
> 单位: call (1 call = 1 次 `chat_target` 生成)。token 仅折算参考, 价格按账单, 不编造单价。

**计价口径**: 实测 per-call **2790 tok** (Flash Val394 live 295 求和) 作校准单位; SkillOpt rollout 按 flash 实测 3195 tok/rollout 单独估。Pro/GLM 真实 per-call 可能更高 (thinking), 故下方 cap 留足余量, 实际 ≤ cap 由 BudgetGuard 硬封顶。

---

## 1. 每模型分阶段预算

| 阶段 | 配置 | live calls | est. tokens | 申请 cap (含重试) | 复用 |
|------|------|-----------|------------|------------------|------|
| **S₀** | Train785 live + Val394 live | 785 + 394 = **1179** | ~3.29 M | **1296** (×1.1) | Val394 S₀ 同时供 Evolver/SkillOpt 作 S₀ 锚, 不重复 |
| **SkillOpt 完整流程** | 8 steps, 不循环内测试 | ≈**1192** (149/step×8) | ~3.46 M | **1320** | — |
| **Evolver (各模型自身失败池)** | G=4 iters=3 train_n=21 + val 门控 394×3 | ≈**1434** | ~4.00 M | **1580** | S₀ Val394 复用为 iter0 门控基准 |
| **正式 Test 2765** | 冻结后一次全量 | **2765** | ~7.71 M | **3318** (×1.2) | — |
| **单模型小计** | | **≈6570** | ~18.5 M | **≈7514** | |
| **两模型合计** | Pro + GLM 并行 | **≈13140** | ~37 M | **≈15028** | |

- **S₀ 复用**: 同模型同配置 S₀ 只生成一次 (Train785/Val394), Evolver 的 iter0 门控基准与 SkillOpt 的 S₀ 对照都复用它, 不重复调 API。跨模型**不共享**。
- **2594 cap 纠正**: 旧双模型 2594 ≈ 1296×2 只够两模型 S₀; SkillOpt/Evolver/Test 需额外预算 (上表其余行)。
- Evolver 数字按 arm1 历史配置 (G=4, iters=3, train_n=21, val 394×3 门控) 校准; 若本轮改 train_n/iters, 须先 0 API 重算并再提案。

## 2. 分阶段执行 + 门控 (不据 test 决定推进)

1. **Phase A — S₀ (两模型并行)**: 1179×2 ≈ 2.4k calls。完成即冻结 Pro/GLM Val394 S₀ 基线 (三方法锚)。
2. **Phase B — SkillOpt + Evolver (两模型并行)**: 各 ~1192+1434 calls。两者都不循环内碰 Test。
3. **Phase C — 三方法冻结 → 正式 Test2765 一次**: 每模型 2765 calls, Test 反馈封存。
- infra 失败率 >5% → 暂停查基础设施; BudgetExceeded = infra abort 非模型失败。
- **"不显著" 不解释为等价, 不构成否决**; Test 仅最终一次性确认。

## 3. 提案文件 (已生成, status `PROPOSED_AWAITING_APPROVAL`)
均位于 `outputs/rq3/xmodel_budget_20261202/`, 经 `p0_budget_guard propose` 写入:

| 阶段 | 提案文件 | cap |
|------|---------|-----|
| Phase A | `budget_xmodel_pro_s0.json` / `budget_xmodel_glm_s0.json` | 1296 / 1296 |
| Phase B | `budget_xmodel_{pro,glm}_skillopt.json` | 1320 / 1320 |
| Phase B | `budget_xmodel_{pro,glm}_evolver.json` | 1580 / 1580 |
| Phase C | `budget_xmodel_{pro,glm}_test.json` | 3318 / 3318 |

- **总计 15028 calls cap** (8 stage 求和); live 计划 ~13140 calls。
- 通过 `--budget-proposal` 传入 runner; 未改 APPROVED 前 runner/训练器拒启 (#20 守卫)。
- 本文 0 API; 待用户批准后才发请求。

## 4. 并发控制 (任务 8)
- 两模型共用网关: 各自限流对象 + 共享网关; workers 受控 (S₀ 每模型 workers≤8, rpm≤20; SkillOpt rollout 内 workers 8; 两模型并行时下调至各 workers≤4)。
- evaluator 本地串行 (stdin 3-majority 串行执行)。
- 每模型/方法独立目录 `outputs/rq3/<model>/<method>/` 与 `_budget/<stage>.jsonl` 账本, 跨运行累计。

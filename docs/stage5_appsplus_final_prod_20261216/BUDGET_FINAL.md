# Stage 5 最终预算表（2026-12-16，离线，0 API）

依据：`scripts/stage5_52_budget.py`（数据源：GLM S0 历史 usage `calls_s0.jsonl` 785 / `calls_val_s0.jsonl` 394；冻结 Train 785 / 历史 Val 337；本地 Qwen3 tokenizer 作代理）。完整 JSON：`docs/stage5_appsplus_stage52_20261216/budget_recalc.json`。

计划：2 轮 × 70 道 Train（每轮，g=4）、G=337 历史 Val（**历史使用，无独立 Audit**）、两臂 A0/A1、solver cap 16384、**无自动重试**（上界另列）。

## 1. 各角色调用次数

| 角色 | 每臂/轮 | 每臂 2 轮 | 两臂 2 轮 | 单项输出 cap 上界（两臂） |
|---|---:|---:|---:|---:|
| rewrite (g=4 × 70) | 280 | 560 | 1,120 | 1,120×4096 = 4.59M |
| train solver (g=4 × 70) | 280 | 560 | 1,120 | 1,120×16384 = 18.35M |
| parent 诊断 (70) | 70 | 140 | 280 | 280×16384 = 4.59M |
| distill (70) | 70 | 140 | 280 | 280×1500 = 0.42M |
| merge | 1 | 2 | 4 | 4×2000 = 0.008M |
| compose | 1 | 2 | 4 | 4×4096 = 0.016M |
| gate（仅候选≠父本；上界按每轮都门控） | 337 | 674 | 1,348 | 1,348×16384 = 22.09M |
| **主计划合计** | **1,039** | **2,078** | **4,156** | **61.10M** |
| 历史 Val bundle 消融（full 337 + ablated 337） | — | — | 674 | 11.04M |
| **含消融合计** | — | — | **4,830** | **72.14M** |

## 2. 重试上限（solver-only，最多 1 次/逻辑调用）

可行性要求：transport 内部重试计入同一 attempts 限额，且停止于每阶段硬止损；当前 runner **未实现**自动重试，`retry_policy=none`（`frozen_config.json`）。

**“3,422 次”的来源（按角色）**：

| 角色 | solver 逻辑调用（两臂 2 轮） | 占比 |
|---|---:|---:|
| train solver | 1,120 | 32.7% |
| parent 诊断 | 280 | 8.2% |
| gate | 1,348 | 39.4% |
| ablation（full + ablated，各 337） | 674 | 19.7% |
| **合计** | **3,422** | 100% |

- 重试仅限 Solver 类角色（train/parent/gate/ablation）；rewrite/distill/merge/compose（共 1,408 次主计划 + 0 消融）**不重试**。
- attempts 上界 = 基计划 4,830 + 3,422 = **8,252 attempts**；如只做主计划不含消融：4,156 + 2,722（1120+280+1348）= **6,878 attempts**。
- 重试输出 cap 上界 = 3,422 × 16384 = **56.07M tokens**（额外）；含重试总输出 cap 上界 = 72.14M + 56.07M = **128.21M**。
- 若重试策略被否决（推荐先按无重试 8,252 上限预留），主计划+消融为 4,830 attempts / 72.14M 输出 cap。

## 3. Token 上界与输入估计

| 项 | 值 | 性质 |
|---|---:|---|
| 输入 tokens（两臂主计划） | 约 6.26M | **代理**：Qwen2TokenizerFast 量测（均题面 490.6 train / 514.3 val；system+skill 482）；非 GLM tokenizer |
| 输入 tokens（含消融，估） | 约 6.9M | 代理估算，+674×约 1,000 |
| 输出 tokens cap 上界（主计划） | 61.10M | 按 cap 精确计算（不是实耗） |
| 输出 tokens cap 上界（含消融） | 72.14M | 同上 |
| 输出 tokens cap 上界（含一次重试） | 128.21M | 同上 |
| 历史 S0 实耗参考 | Train 1.33M / Val 0.69M tokens | **真实 GLM 账单值**，仅 S0 solver（785+394 条） |
| 历史 S0 均值 | prompt 1,250.8 / completion 442.5（Train）；1,250.6 / 496.3（Val） | 真实 |
| 历史 finish=length | 5/1,179 条（0.42%） | 真实 |

注意：rewrite/distill/merge/compose **无历史 usage 落盘**；输入用代理 tokenizer（与 GLM 可能偏差）；输出 cap 是“请求允许上限”，历史实耗通常远低于 cap（S0 均值 442 vs cap 16384）。

## 4. 金额敏感性（无单价，不编造）

公式：`cost = in_tokens × price_in/1M + out_tokens × price_out/1M`。仓库无 GLM-5.2 单价——**批准方需提供实际单价或账单口径**。

按输出 tokens cap 上界（主计划+消融 = 72.14M；仅用作上界，不是预期账单）：

| price_out（元/1M） | 输出上界成本（元） |
|---:|---:|
| 1 | 72.14 |
| 2 | 144.28 |
| 5 | 360.70 |
| 10 | 721.40 |

主计划不含消融（61.10M）：1/2/5/10 元各为 61.1 / 122.2 / 305.5 / 611.0 元。加上输入（代理 6.26M × price_in）与重试（必要时 56.07M × price_out）。

**更现实的历史参照**：若所有 solver 调用（train/parent/gate/ablation）按历史 S0 实耗均值（prompt 1,250 + completion ~470）估算，4,830 次中 solver 类 3,422 次 → ~5.9M tokens 实际（~1,250+470 ≈ 1,720/次 × 3,422）；再加上 rewrite 等低 cap 角色，实际 token 量级可能约为 cap 上界的 1/8 以下。**这是量级估计，不作报价**，实耗以授权后 usage 为准。

## 5. 预算结论

- 建议 `max_attempts` 设 4,830（无重试）；若批准一次 solver 重试设 8,252。
- `max_reserved_tokens`：当前 runner 用保守字节级 envelope + cap 计，主计划需 ≥ 约 1.2×10^8 量级（含输入端保守包络）——具体值在 live 绑定前用真实 manifest 计算并冻结。
- 金额：待单价；按任一常见输出单价 2 元/1M，输出上界成本约 144 元（主计划+消融上界，非预期实耗）。

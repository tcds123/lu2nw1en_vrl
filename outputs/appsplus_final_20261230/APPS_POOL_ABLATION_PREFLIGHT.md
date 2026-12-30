# APPS-Pool-Ablation 离线预检（0 API）

> 生成日期: 2026-12-30 ｜ 数据源: `outputs/flash_appsplus_c0_20261227/`（`evolve/rounds.json`、`state/ledger_EVO.sqlite` 全部请求/回执、`freeze/P_skill.md`、`state/quota.json`）｜ 复现: `python3 ablation_preflight.py` → `ablation_preflight.json`。
> 本预检**未发起任何模型请求**；下述全部为源码/Prompt/journal 实证。**尚未执行**任何 Pool 消融臂，需要授权。

## 0. 结论摘要

1. **历史经验池在真实 Flash A0fix 中的作用面**：池在 **R2 rewrite（280/280 prompt 含池）、R1/R2 merge（`current_pool`）、R1/R2 compose（`## DISTILLED EXPERIENCE`）** 被消费；R1 的 parent/rewrite/train/merge（池为空）、gate 与所有 solver 调用**没有池**。R1 天然是一个 **No-Pool 轮**：它写出的 25 条池完全来自 R1 自身的 70 条蒸馏。
2. **最终 P 来自第 1 轮**（R1 accepted net 36；R2 rejected net 17 < best 36；`committed` 保持 R1 的 `979b1229…`）。**R2 完整候选 `63d00157…`（8502 chars）只有 337 条 Gate 回执，没有任何 Test2765 回执。**
3. **固定其他输入、仅移除历史池不可行（对 R2 全部轨迹）**：R2 的 rewrite prompt 已内嵌 R1 池（280/280），R2 的 train 程序由这些 rewrite 产生 → 无法从 R2 现有轨迹中「剥掉池」。可做的「固定其他输入」只有一种：**在 R2 上用同一 70 题、同一 4 模板（温度/槽位/hint 相同）、同一父本 P、同一 S0-distill 模板，把 `pool_text` 置空重跑一轮**（No-Pool-R2），这样才有严格对照。
4. **父本 P 本身隐含历史知识**：P = compose(S0, R1 pool)，P 的 14 个 section 中约 9 个标题与 R1 池 25 条标题同义对应（见 `EXPERIENCE_POOL_LINEAGE.md` §3）。同时 R2 的 70 条 parent 解答是「P 无池环境」下产生的，可原样复用（池不影响 parent）。
5. **最低成本与完整对照成本**（2026-12-30 修正：按 R2 逐阶段实测 usage 与 controller.log 实测吞吐；旧版数字作废）：
   - **No-Pool-R2（复用 R2 的 70 条 parent 解答）**：**969 次**新请求（rewrite 280 + train 280 + distill 70 + merge 1 + compose 1 + gate 337）/ **~5.0M tokens**（上限 7.75M = R2 实测去掉 parent 0.50M；无池 rewrite prompt 变短）/ **~1.7–2.5 h**（6.4–9.4 req/min 实测吞吐）。
   - **No-Pool-R2 含 parent 重算**（连 parent 也重算）：1,039 次 / ~5.5–8.25M tokens / ~1.8–2.7 h。（2,078 = 两轮全量，不是 R2。）
   - **仅 merge+compose+gate 的「池→候选」探针**（复用 R2 的 70 条 distill 文本，merge 时 `current_pool` 置空，compose 用 P + 新池，再 gate 337）：**339 次** / ~1.83M tokens（R2 merge 0.077M + compose 0.012M + gate 1.741M 实测）/ 约 0.6–0.9 h。**但这不隔离 R2 rewrite 里的池影响**，且需要新 run_id（不得改动已冻结的 R2）。
6. **论文支撑价值**：能回答「A0fix 的收益里有多少来自『跨轮经验池继承』而非『单轮蒸馏』」——目前所有证据（R1 无池 → P 2266/2765=0.8195；R2 带池但未晋升）只能说明 R1 的收益不依赖池，**不能**说明池的独立贡献。建议**只在拿到授权后做 No-Pool-R2（min 版）**，理由见 §5。

---

## 1. 历史池在 A0fix 各环节的实际作用（实证）

来源：`state/ledger_EVO.sqlite` 的 `calls.request.body.messages`（逐条 `[G\d+]` 标记计数）；脚本 `ablation_preflight.py` §1–2。

| 轮 | 角色 | 样本 key | prompt chars | 池标记（`[G#]`） | 结论 |
|---|---|---|---|---|---|
| R1 | parent | `EVO/1/parent/1052/-` | 4,203 | 0 | 无池 |
| R1 | rewrite | `EVO/1/rewrite/1052/0` | 4,356 | 0 | 无池（280/280 全部 0） |
| R1 | train | `EVO/1/train/1052/0` | 7,588 | 0 | 无池 |
| R1 | distill | `EVO/1/distill/1052/-` | 18,600 | 1（模板占位 `[G#]` 字样） | 无池输入 |
| R1 | merge | `EVO/1/merge/-/-` | 266,821 | 205（候选 203 条）| `current_pool` 0 条（空） |
| R1 | compose | `EVO/1/compose/-/-` | 38,885 | 25（R1 池 25 条）| 池首次进入 compose |
| R1 | gate | `EVO/1/gate/1023/-` | 10,410 | 0 | gate 只读 candidate skill |
| R2 | parent | `EVO/2/parent/1080/-` | 10,120 | 0 | **无池**（父本 P 已含 R1 知识） |
| R2 | rewrite | `EVO/2/rewrite/1080/0` | 47,306 | 25（R1 池）| **280/280 含池** |
| R2 | train | `EVO/2/train/1080/0` | 13,361 | 0 | 变体 skill 自带改写内容 |
| R2 | distill | `EVO/2/distill/1080/-` | 18,245 | 1（占位） | 无池输入 |
| R2 | merge | `EVO/2/merge/-/-` | 322,876 | 234 | `current_pool` 25 条（R1 池）+ 候选 207 |
| R2 | compose | `EVO/2/compose/-/-` | 46,552 | 25（R2 池）| 池进入 compose |
| R2 | gate | `EVO/2/gate/1023/-` | 10,931 | 0 | — |

- **R1 rewrite 280/280 无池**，R2 rewrite 280/280 有池（计数 `r1_rewrite_calls_with_pool=0/280`, `r2=280/280`）。
- **merge 的 `current_pool` 条目**：R1 = 0，R2 = 25（`r1_merge_current_pool_entries=0`, `r2=25`）。
- **pool 的写入点**：每轮 merge 产物经 `pool = stored['pool']` 无条件进入下一轮（`fc_engine.py` 末尾）；被拒的 R2 池未被 P 使用（P 来自 R1）。

## 2. 最终 P 来自哪一轮、R2 完整候选有哪些合法回执

- `evolve/rounds.json`：R1 `accepted=true, net=36, best=36, committed=979b1229…`（= P）；R2 `accepted=false, net=17, best=36, committed=979b1229…`（仍为 P），`candidate_sha256=63d00157…`，candidate 8,502 chars。
- **最终 P = R1**（`final_P_round=1`）。
- **R2 完整候选 `63d00157…` 的合法评价回执**：仅 `EVO/2/gate/*` 337 条（Gate337），`r2_candidate_gate_receipts=337`，**Test2765 回执 0**（`r2_candidate_test2765_receipts=0`；formal eval 只评了 S/K/P/R 四臂）。
- 其余 R2 合法回执：EVO/2 的 parent 70、rewrite 280、train 280、distill 70、merge 1、compose 1、gate 337（共 1,039 条，全部可复用为 No-Pool-R2 的输入/对照参考，但不含池剥离后的新轨迹）。

## 3. 固定其他输入、仅移除历史池是否可行

| 设想 | 可行性 | 说明 |
|---|---|---|
| 直接删除 R2 rewrite prompt 中的 `## DISTILLED EXPERIENCE` 段后重跑 R2 rewrite/train | **可行（=No-Pool-R2 核心臂）** | 需 280 次 rewrite + 280 次 train 新请求；输入为同一 P、同一 question、同一 hint、同温度/槽位。 |
| 复用 R2 现有 train 程序作为 No-Pool 条件 | **不可行** | R2 变体 skill 是带池 rewrite 的产物（280/280），输入不同。 |
| 复用 R2 的 70 条 parent 解答 | **可行** | parent 调用无池（0 标记），结果与池无关；No-Pool-R2 可直接继承（70 次调用省去）。 |
| 复用 R2 的 distill 文本 | **可行** | distill 输入是 parent + 4 variants 的摘要，**不含池**；No-Pool-R2 产生新 variants 后不能直接复用 R2 的 variants，需重跑 distill（70 次）。 |
| 复用 R1 的 25 条池作为「历史」 | 不适用 | R1 池即「本轮蒸馏」，No-Pool 定义是本轮也不带历史池；R1 本身就是无历史池轮，故 No-Pool-R2 是唯一能单独考察「历史池」的对照。 |

## 4. 父本 Skill 与已有轨迹中隐含的历史知识 & 消融范围

- **P 隐含 R1 池知识**：`P = compose(S0, R1 pool)`，P 的 14 个 `## ` section 中约 9 个标题与 R1 池 25 条标题同义匹配（标题级匹配，非逐字）。→ **No-Pool-R2 的父本不能再拆「R1 池贡献」**：No-Pool-R2 测的是「第二轮是否从**上一轮**池受益」，不是「从零无池」。
- **已有轨迹**：R2 的 rewrite/train 轨迹全是带池产物，不能用于 No-Pool；R1 轨迹（无池）是唯一现成的 No-Pool 轨迹，但 R1 的 compose 接受 R1 池（= 本轮蒸馏，非历史）。
- **因此消融范围被限定为**：
  - **A. No-Pool-R2（严格可执行）**：固定 P、70 题、4 变体/题、同一模板与采样、同一 S0-distill、同一 merge/compose/gate → 仅令 rewrite 的 `experiences=''` 且 merge 的 `current_pool=''`（即「本轮蒸馏之外不带任何历史池」）。对照 = 已冻结的 R2（带 R1 池，net 17，被拒）。差值 = 历史池对 R2 候选质量的贡献（若 No-Pool-R2 的 net > 17 或 < 17）。
  - **B. Pool-as-history-only 探针（便宜但弱）**：保留 R2 的 70 条 distill 文本，仅 merge 的 `current_pool` 置空、compose 从 P 出发、gate 337。测的是「R2 蒸馏文本合并时是否依赖历史池去重/保留」——样本量 1 个 merge，噪声大，且不覆盖 rewrite 侧。
  - **C. 无法做**：从零（S0 父本）无池两轮的全对照（需要新跑 2 轮 × 70 题 + 2×gate，约 4k 次调用，且会引入「第二轮父本也不同」的混淆；且已有 R1 证明单轮无池可晋升，价值低）。

## 5. 成本估算（**2026-12-30 修正版**：按 R2 逐阶段实测 usage；旧版 1,938/2,078/676/12.76M/15rpm 已作废——其调用数由两轮混算得，见 `CORE_ABLATION_PREFLIGHT.md` §2.5 核对）

EVO ledger 各角色实际 usage 均值（`ablation_preflight.json` `evo_ledger_tokens_by_role`）：

| 角色 | n | 均值 tokens | 合计 |
|---|---|---|---|
| parent | 140 | 6,979 | 977,087 |
| rewrite | 560 | 7,773 | 4,353,400 |
| train | 560 | 6,938 | 3,885,514 |
| distill | 140 | 5,640 | 789,724 |
| merge | 2 | 70,154 | 140,308 |
| compose | 2 | 11,174 | 22,348 |
| gate | 674 | 5,290 | 3,565,557 |

| 方案 | 调用数 | 估算 tokens | 估算时间（6.4–9.4 req/min） | 备注 |
|---|---|---|---|---|
| **No-Pool-R2 最小版**（复用 R2 parent） | **969** | 约 5.0M（上限 7.75M） | 约 1.7–2.5 h | rewrite 280 + train 280 + distill 70 + merge 1 + compose 1 + gate 337 |
| No-Pool-R2 含 parent 重算 | **1,039** | 约 5.5–8.25M | 约 1.8–2.7 h | 再加 parent 70 |
| 仅 merge+compose+gate 探针（B） | **339** | 约 1.83M | 约 0.6–0.9 h | 复用 R2 distill 文本；仅测 merge/compose 侧 |
| （参考）Flash 全程已用 | 15,727 | 80,978,573 | — | `state/quota.json`，t0=2026-12-28T08:32:07Z |
| （参考）R1 实测 / R2 实测 | 1,039 / 1,039 | 5.48M / 8.25M | — | ledger_EVO usage 合计 |

- 说明：tokens 为 prompt+completion 合计；不含可能的新 gate/mini/Test 评估（若要做 No-Pool-R2 → 决策需要 gate337（已含），若还想评 Test2765 则额外 2765 次 solve ≈ 全文对照的 0.4M tokens 量级，需单独授权）。
- 吞吐口径（controller.log 实测）：evolve 2,078 次 / 19,559 s = 6.37 req/min；gate_r 337 / 45.4 min = 7.4/min；eval 11,060 / 70,147 s = 9.46 req/min；mini 559 / 1h54m = 4.9/min。估算用时按 6.4–9.4 req/min 区间。

## 6. 与最终选版收益的区分（不混淆）

- **最终选版收益**（P vs S0：+181 题，+6.55 pp；P vs K：+129）来自 **R1 单轮、无历史池** 的 A0fix → **不是池的贡献**。
- **历史池的独立贡献**在现有数据中**没有可识别的估计**：R2（唯一带池轮）被拒，且其 gate net 17 与 R1 的 36 不可直接拆解为「池的因果效应」（R2 的父本已变、题单不同、gate 是相对 S0 而非 P）。
- No-Pool-R2 若执行，必须报告为「第二轮候选在有无上一轮池条件下的 gate net 差」与「候选相对 P 的逐题变化」，**不能**写成「Pool 对最终选版 P 的贡献」（P 不来自 R2）。

## 7. 论文支撑价值与执行建议

**支撑价值（中—高）**：
- 当前论文的「经验池」机制主张（池的跨轮继承、被拒仍更新）目前只有**过程证据**（Prompt/ledger 里池确实进入 R2、被拒轮 pool 仍更新），没有**因果证据**。
- No-Pool-R2 是唯一低成本、控制变量严格、可复用现成 checkpoint/父本/协议设计的对照：直接回答「历史池是否让第二轮候选更好/更差」。若 No-Pool-R2 net 显著低于 17 → 支持「历史池有正贡献」；若 ≥17 → 说明在 P 已足够强时历史池是噪声甚至负贡献（也很有信息量；可解释 R2 被拒）。
- 局限：n=1 个被拒轮、单模型（Flash），门控噪声（337 题 gate 的 net 差 ~±10 量级）下可能只得到方向性结论；需在写作中明确「仅 1 个额外轮次的配对对照」。

**建议**：
1. **推荐**：仅做 **No-Pool-R2 最小版**（969 次 / ~5M tokens / ~1.7–2.5 h），在独立新 run_id 下（不得改动 `flash_appsplus_c0_20261227` 的冻结产物与 ledger）；仅做 gate337 决策，不触发 Test2765 与 AR/选版（不新增分支）。若总控要求更低成本，先做方案 A 探针（339 次 / 0.6–0.9 h）作为信号，再决定是否做最小版。
2. **不推荐**：从零无池两轮全对照（成本高、混淆多、R1 已给单轮无池结论）。
3. **前置条件**：需要总控授权（新 API 预算与 run 目录）；当前产出仅为离线预检，**尚未执行**。

---

*复现：`python3 ablation_preflight.py`（0 API，仅读 `ledger_EVO.sqlite` / `rounds.json` / `freeze/P_skill.md` / `quota.json`）。*

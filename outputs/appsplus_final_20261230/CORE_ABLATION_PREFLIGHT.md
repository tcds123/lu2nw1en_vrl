# CORE_ABLATION_PREFLIGHT — 最终算法核心模块消融的离线可行性、合法分叉点、成本与证据范围（0 API）

> 2026-12-30 ｜ 全部为离线设计与估算，**未启动任何正式消融**，**未改任何冻结产物**。
> 依据：Flash C0 `outputs/flash_appsplus_c0_20261227/`（rounds.json、ledger_EVO/S0/CTRL/FORM、quota.json、controller.log）的
> **真实每阶段 usage 与耗时**；GLM `outputs/stage5_a2_main_v1/A0fix/`。复现：`python3 ablation_preflight.py`（更新后内含本文件
> 表格的数值来源 `core_ablation_preflight.json`）。

## 0. 一页结论

1. **统一消融设计原则**：共享父本（P）、共享 R1 的 70 题 / 4 变体探索轨迹与 70 条逐题蒸馏经验、共享经验池中间产物；
   每个消融只在一个**最早合法分叉点**改一个变量。区分「固定检查点机制消融」（候选质量）与「完整算法消融」（最终返回技能 + 整体性能）。
2. **四项消融可行性（均只做候选级；是否做完整轮次见 §7）**：

| 消融 | 分叉点 | 变更 | 最低有效成本（1 个候选） | 值不值得进论文 |
|---|---|---|---|---|
| **No-Distill**（移除显式逐题蒸馏） | R1 distill 之前 | 70 条原始轨迹证据直接进 merge（不经逐题 distill） | 2 个调用：1 merge(无蒸馏版) + 1 compose + 337 gate = **339 次**；补 Mini559 再 +559 | **中**：仅当论文要论证「逐题蒸馏」必要性；结构简单但证据链弱（No-Distill 仍需 LLM 做整合） |
| **No-Aggregation**（移除显式跨题 Merge） | R1 merge 之前 | 70 条逐题蒸馏经验直接 concatenate 进 compose | 1 compose + 337 gate = **338 次**（超长 prompt，见 §3） | **中高**：便宜、干净、R1 无历史池干扰；直接回答「显式 Merge 值不值」 |
| **No-Historical-Pool**（移除跨轮历史池） | R2 rewrite 之前 | R2 的 `pool` 置空（方案 B 完整版），或仅去掉 merge current_pool（方案 A 弱版） | **方案 B**：**969 次**（R2 复用 parent；含 parent 重算 1,039）；方案 A：**339 次** | **高**：唯一直接检验 M3b 的消融；但论文主结果 P 来自 R1（无池），见 §4 |
| **Local Update vs Global Synthesis** | R1 compose 之前 | 用「局部条款 patch」替代「全量重写」 | 1 local-compose + 337 gate = **338 次**（+可选 Mini559） | **中高**：可复用 R1 证据；与历史 A1 不同——固定相同经验池 |

3. **最值得做的（若授权）**：**No-Aggregation（338 次）+ Local Update（338 次）+ No-Historical-Pool 方案 B（969 次）**，总计
   ≈ **1,645 次请求、约 8.5M tokens、约 3.5–4 h**（8 并发；按 6.4–9.4 req/min）；加 Mini559 验证各 +559。**No-Distill 可选**（见 §2.1）。
4. **现有 Flash P 已承担的角色**：R1 = Full（无 Memories/无历史池）= 与 No-Historical-Pool 的「R1 版本」相同；因此「No-Historical-Pool」
   完整消融的差异只能在 **R2** 上测（R2 Full = 带 R1 池，net 17 被拒；No-Pool-R2 ≈ Full-R2 减去池）。最终返回技能若两者都拒 R2 → 都返回 P → **最终返回性能相同**，
   只能报告「候选质量差」而不能报告「最终技能改善」。
5. **No-AR**：已有 GLM/Flash 的 P/R 对照，0 新请求。**No-Selection**：仅离线分析晋升/回退日志（0 请求）。**No-Exploration**：选择性，不预检、不启动。

---

## 1. 统一预检表（§7 要求字段）

| 消融模块 | 科研问题 | 分叉点 | 固定条件 | 干预变量 | 可复用资产 | 下游必须重跑 | Full 对照 | 最低成本 | 完整成本 | 请求量 | Token 估算 | 运行时间 | 证据范围 | 局限 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **No-Distill** | 显式逐题经验蒸馏是否优于直接把原始执行反馈喂给后续知识处理？ | R1 distill 之前（70 题 parent + 4 变体 的原始轨迹已有） | 同 P（S0 父本）、同 70 题、同 4 变体（温度/槽位/hint）、同 merge 模板、同 compose、同 gate337、同 C0 | 无逐题 `<Experiences>` 蒸馏 → 直接以结构化原始证据（见 §2）进入 merge（或直接 compose，若 no-aggregation 同做） | R1 的 70×（parent + 4 变体）轨迹 + 代码 + fail_reason；R1 的 gate337、compose 结果（作为 Full 对照） | merge 1（无蒸馏版，prompt 需改写）+ compose 1 + gate 337 | R1 Full（候选 979b1229，gate +36 → 晋升 P） | **339 次**（1 merge + 1 compose + 337 gate），~1.90M tok（R1 merge 0.064M + compose 0.010M + gate 1.825M），~0.7 h | + Mini559 559 → 898；若再做 R2 传播再加 ~969 | 339（约 2 个编辑调用 + 337 求解） | ~1.90M | 8 并发约 0.6–0.9 h | 候选质量（gate net、逐题对 Full 候选）；Mini559 可复用做配对验证 | 需要设计「原始证据如何结构化」新 prompt（可能被指「人为设计较差的替代」）；不含信息压缩的对比 → 需控预算（见 §2.2） |
| **No-Aggregation** | 显式跨题 Merge 是否有助于从零散经验形成更有效的可复用知识？ | R1 merge 之前（70 条逐题 distill 文本已有） | 同 P、同 70 题、同 70 条 distill 文本、同 compose 模板（同一 legacy-v2 函数）、同 gate337、同 C0 | 去掉 merge 调用，把 70 条 distill 文本直接传入 compose 的 `DISTILLED EXPERIENCE`（简单拼接 + 标题；可能超长 → 需配额，见 §2.4） | R1 的 70 条 distill 输出（`EVO/1/distill/*` artifact，70 条），R1 compose 的输入、R1 gate337 | compose 1（prompt 换成 70 条拼接）+ gate 337 | R1 Full（先 merge 12/25 条 → compose） | **338 次**（1 compose + 337 gate），~1.9M tok（R1 compose 0.010M + gate 1.825M），约 0.7 h | + Mini559 559 → 897 | 338 | ~1.9M | 8 并发约 0.6–0.9 h | 候选质量（gate net vs Full R1 候选；配对） | prompt 超长导致 compose 信息稀释/截断；无法完全排除「compose 自己做了整合」 |
| **No-Historical-Pool（方案 B：完整）** | 保留跨轮显式历史经验池是否给第二轮带来额外收益？ | R2 rewrite 之前（最早受影响的位置；R2 parent 解答无池可复用） | 同 P、同 70 题（R2 题单）、同 4 变体、同模板、同 distill/merge/compose、同 gate337；仅 R2 的 rewrite `experiences=''` 与 merge `current_pool=''` | 删除 R1 池输入（R2 rewrite + R2 merge current_pool） | R2 的 70 条 parent 解答（无池，复用）；R2 的题单；R1 的 P；R2 Full 候选（63d00157）的 gate337 结果作对照 | rewrite 280 + train 280 + distill 70 + merge 1 + compose 1 + gate 337 = 969 次（+70 parent 若不复用 = 1,039） | R2 Full（带 R1 池，net 17 → 拒绝） | **969 次**（复用 parent；含 parent = 1,039） | 再加 Test2765 2765 次（若授权评 test）| 969（复用 parent） | ~5.0M（R2 带池实测 8.25M，去掉 parent 0.50M = 7.75M 为上限；无池 rewrite prompt 更短 → 预计 ~5.0M） | 约 1.7–2.5 h（969 ÷ 9.4–6.4 req/min） | 候选质量（No-Pool-R2 vs Full-R2 的 gate net 差）、晋升/回退、是否仍拒绝；**若两者都拒 R2 → 最终返回技能相同 = P** | 父本 P 自带 R1 池知识 → 只能测「显式历史池的额外作用」；单轮 n=1；无 historical pool 的因果归因受限 |
| **No-Historical-Pool（方案 A：弱，仅下游）** | 固定 R2 轨迹，只测 merge/compose 使用历史池的边际 | R2 merge 之前 | 同 R2 的 70 条 distill 文本、同 P、同 compose | merge 的 `current_pool` 置空 | R2 的 70 条 distill 文本；R2 compose/gate 的 Full 结果 | merge 1 + compose 1 + gate 337 | R2 Full | **339 次** | + Mini559 559 → 898 | 339 | ~1.83M（R2 merge 0.077M + compose 0.012M + gate 1.741M 实测） | 约 0.6–0.9 h | 只测「固定轨迹下 merge/compose 用历史池的去重/参考价值」；**不能称为 No-Historical-Pool 消融** | 轨迹本身已受池影响（不能剥离） |
| **Local Update vs Global Synthesis** | 基于相同经验的「局部条款更新」是否优于「全量重写 Compose」？ | R1 compose 之前 | 同 P（S0）、同 R1 的 25 条池（或 12 条 GLM 池）、同 gate337、同 C0 | 用「局部编辑」替代 compose：输入 = P + pooled 经验，要求只产出 patch（add/modify clauses），由确定性应用器合成候选（类似 A1 的 compose intent + patch apply，但用 A0fix 的同一池） | R1 池、R1 gate337、R1 compose 结果作 Full 对照 | local-compose 1 + patch apply（0 调用）+ gate 337 = 338 | Full = R1 compose 的 979b1229（gate +36） | **338 次** | + Mini559 559 → 897 | 338 | ~1.9M（local-compose 1 次 + gate 1.83M） | 约 0.6–0.9 h | 候选质量（同池下两合成的 gate net、逐题配对）；可选 Mini559 配对 | **不是历史 A1**（A1 的经验池结构/选择/规模不同）；需要新 prompt（局部编辑规则），设计空间大 |

> **注**：上表「最低成本」只含「候选生成 + gate337」；「完整成本」还要：Mini559 验证（559 次）、若候选被接受（net>best）则要做 R2 传播（+969/1,038 次）与 Test2765（2765 次）才算是完整算法消融。完整算法消融 ≈ 候选生成 338–339 + Mini559 559 + R2 969 + Test 2765 ≈ **4,631–4,632 次**（No-Historical-Pool 除外，本身就是 R2）。见 §7。

---

## 2. 四项消融的细节

### 2.1 What is No-Distill (per §6.1)

- **Full**：raw trajectories → per-question distill (70 次 LLM 调用，每 quest 一条 `<Experiences>` 文本) → merge → compose。
- **No-Distill design (two variants)**：
  - **(a) Direct raw evidence to merge**：对每题，把「parent/4 变体 的 hard/pass/delta + fail_reason + 代码 + skill 摘要」作为一段结构化文本
    （无 LLM 压缩），70 段一起送入 merge prompt（`{candidate_experiences}` = 70 段 raw 证据，**替代**原 70 条 distill 文本）。
    这仍需要一个 merge LLM 调用（1 次），之后 compose 同。总 = 339 次。**风险**：merge prompt 长度 ≈ 原的 2–3 倍
    （distill 文本 70×4377 chars ≈ 306K chars vs raw 70×18.9K chars ≈ 1.3M chars → 超上下文，必须截断/抽样，否则不同预算）。见 §2.2。
  - **(b) No-distill + no-merge（直接 compose）**：raw 证据直接进 compose（prompt 必然巨大，同样需截断）。
  - **建议**：用 (a)，并对 raw 证据做**固定规则**的瘦身：每题只保留 parent summary + 4 变体的 (hard/pass/delta/fail_reason) +
    每变体 skill 前 800 字符（与合法 A0fix distill prompt 的 2200 上限对齐）——即**等价于** A0fix distill 的输入摘要，只是不做 LLM 蒸馏。
    这样与 Full 的输入预算量级可比（70×~5K 字符 ≈ 350K chars → 与 70×4.4K ≈ 306K 相当）。
  - **不可做成「明显更差的替代」**：避免太短/丢 fail_reason；保持 merge prompt 模板与 Full 相同（只是输入不同）。
  - **不变的地方**：merge 仍做「跨题整合」（因此 No-Distill 测的是「逐题蒸馏这一步 LLM 调用是否会改进证据」），
    若同时想测 No-Aggregation 需另一臂。

### 2.2 Budget / truncation comparison for No-Distill（per §6.1「输入预算可比」）

| 项 | Full distill | No-Distill raw summary |
|---|---|---|
| 每 quest 文本 | 4377 chars 均值（70 条总 ~306K） | 设计 ~4–5K chars（对齐）：parent 摘要 + 4×(硬/软/delta/reason/skill[:800])；70 条总 ~300–350K |
| merge prompt | R1 实测 270,362 chars / 63,599 tokens | 预计 ≈ 同量级（~300K chars） |
| 截断 | 无（merge cap 8192 输出） | 需要：raw 文本若超阈值，按**固定规则**截断（先截 skill，保留 fail_reason） |

### 2.3 真实 token 与耗时（来自 Flash R1 实测，ledger usage）

| 角色 | R1 calls | R1 tokens（均值） | R2 calls | R2 tokens（均值） |
|---|---|---|---|---|
| parent | 70 | 477,406（6,820） | 70 | 499,681（7,138） |
| rewrite | 280 | 662,743（2,366） | 280 | 3,690,657（13,180） |
| train | 280 | 2,050,477（7,323） | 280 | 1,835,037（6,553） |
| distill | 70 | 391,238（5,589） | 70 | 398,486（5,692） |
| merge | 1 | 63,599 | 1 | 76,709 |
| compose | 1 | 10,211 | 1 | 12,137 |
| gate | 337 | 1,825,049（5,415） | 337 | 1,740,508（5,164） |
| **合计** | **1,039** | **5.48M** | **1,039** | **8.25M** |

- **实际吞吐**（controller.log）：evolve 整阶段 2,078 calls / 20,759 s ≈ **6.0 req/min**（含 12-29 01:05→06:31 的墙钟；期间 8 workers，p50 延迟 20–25 s，
  但受 rate limit × 长尾影响实际 ~6/min）；（注：R2 含重试/停机后的恢复；gate_r 337 题 / 45.4 min = 7.4/min；mini 559 / 1h54m = 4.9/min；
  正式 eval 11,060 / 19.5 h = 9.4/min）。**估算用时用 6–7 req/min 而非 15 rpm（上一版 ablation preflight 的 15 过乐观）**。
- 用 6.4 req/min：**339 次 ≈ 0.9 h**；**969 次 ≈ 2.5 h**；**338 次 ≈ 0.9 h**。用 9.4 req/min（eval 最好吞吐）：0.6 h / 1.7 h。

### 2.4 No-Aggregation（per §6.2）

- **干预**：R1 的 70 条 distill 文本（`EVO/1/distill` artifact 的 `legacy_text`）**不做 merge**，直接按 `[G#]` 顺序拼接成一个字符串 →
  作为 `DISTILLED EXPERIENCE` 送 compose（`compose_global_skill(S0, concat, v2=False)`）。
- **拼接长度**：70 条 distill × ~4.4K chars ≈ **~306K chars**（vs R1 pool 25 条 36.6K chars）。→ compose 上下文（约 4K tokens 输出 + 1M 输入？）
  Flash 网关在 Flash C0 中实测最大 prompt 约 47K chars（R2 rewrite），因此 306K chars ≈ 75K tokens，可能超限/很贵。
  **替代**：用**确定性**压缩（保留每条 distill 的 `[G#]` 标题 + `When to apply` + `What to do` 首 2 句，≤ 400 字符/条）→ 70×~400 = 28K chars，
  与 R1 pool（36.6K）量级可比，且不调用 LLM、不改任何 Full 组件。**这在设计上要与 Full 的池输入等预算**。
  → 估计 compose prompt ≈ 28K + S0 1.8K + 模板 0.5K ≈ 30K chars ≈ 7.5K tokens；响应 ~8K chars；gate 337 同。
- **Full 对照可复用**：R1 Full 的 candidate（979b1229，gate net +36，晋升 P）是合法 Full 对照——同题同池来源、同 gate337、同 compose 函数。
- **该消融不改变**：M1（4 变体/题）、M2（distill 模板）、M4（compose 文本）、M5（gate）。唯一变的是 `candidate_experiences` 的供给形式=原 70 条 distill 文本（不经 merge）。
- **上面「显式 Merge 边际价值」= No-Aggregation 候选 vs Full 候选的 gate net 差**；不声称「完全移除模型自身整合」。

### 2.5 No-Historical-Pool 成本核算（§7.1，重算上一版）

上一版（`ablation_preflight.json` / `APPS_POOL_ABLATION_PREFLIGHT.md`）的数字：min 1,938 / full 2,078 / merge+compose+gate 676 / token 12.76M / 2.15h。逐项核对：

| 项 | 上一版 | 核对 |
|---|---|---|
| 1,938 = ? | 280 rewrite + 280 train + 70 distill + 1 merge + 1 compose + 337 gate = **969**。**错因**：旧代码用 `role_n`（两轮混算的调用数：rewrite 560 等）来构造调用列表，得到 2×969=1,938 | 正确：**No-Pool-R2 = 969 次**（复用 70 parent）或 **1,039 次**（含 parent 重算） |
| 2,078 | 恰好是两轮全量（= R1 1,039 + R2 1,039）；被误标为「R2 full」 | 不是 R2 数字 |
| 676 = ? | 1 merge + 1 compose + 337 gate = **339**；676 = 2×338（旧代码把「gate 337」又加了一次） | 错；正确 339 |
| 12.76M tokens | 用两轮混算的 role 均值 × 调用数 | 正确：**No-Pool-R2 ≈ 7.75M（R2 实测去掉 parent 0.50M）为上限；无池 rewrite prompt 变短 → 预计 ~5M**；「2 轮全量」= R1 5.48M + R2 8.25M = **13.73M** |

**修正后的真实规格表（R2 实测 usage）**

| 阶段（R2，No-Historical-Pool 方案 B 需要重跑的） | 调用数 | tokens（实测 R2，将随无池稍变） | 是否必须重跑 |
|---|---:|---:|---|
| 父本求解（parent）**复用**（prompt 无池，已存在） | 70（复用 0 新） | 0.50M（已花） | 否（可复用） |
| 变体生成（rewrite，无池 prompt） | 280 | 3.69M（带池版本实测；无池版本 prompt 短很多 → 预计 ~0.9–1.0M，见 §2.6） | 是 |
| 变体求解（train） | 280 | 1.84M | 是 |
| 经验蒸馏（distill） | 70 | 0.40M | 是 |
| 跨题 Merge | 1 | 0.08M | 是（current_pool=''） |
| 全局 Compose | 1 | 0.01M | 是 |
| 候选评价（gate337） | 337 | 1.74M | 是 |
| **合计（复用 parent）** | **969** | **≈ 8.25M − 0.50M = 7.75M**（若 rewrite prompt 变短则 **≈ 5.0–5.3M**） | — |
| 若 parent 也重跑 | +70 | +0.50M | 不必 |
| 正式测试（Test2765；**仅若候选被接受**） | 2,765 | ≈ 2765×~1.85K = ~5.1M | 另计（需授权） |

`rewrite 无池版本` 的 prompt 变短量：R2 带池 rewrite 平均 13,180 tok/req（R1 无池 2,366 tok/req），差 10,814 tok；若 No-Pool-R2 的 rewrite 回到 ≈ R1 水平（~2.4K tok），280 次 ≈ 0.67M → 总 ≈ 4.7M（重用 parent）→ 用时 969 / 6.4/min ≈ 2.5 h；若仍按 R2 实测均值 7.75M → ~5.0 h。**给出区间 0.7–7.8M token，推荐按 5M 预算**。

**方案 A（弱，只测下游 merge/compose）**：只用 R2 的 70 条 distill 文本 + merge(current_pool='') + compose + gate337 = **339 次**、
≈ 0.08M（merge/compose） + 1.74M（gate）≈ **1.9M tokens**、~0.6 h。**不能叫 No-Historical-Pool 消融**（轨迹已含池影响），仅作为
「固定轨迹下历史池在 merge/compose 的边际」的参考。

### 2.6 其它已核实的事实（来自 ledger）

- R1 rewrite 的 prompt 不含池（280/280 无 `[G#]`）；R2 rewrite 280/280 含 R1 池 JSON（36,979 chars）。R1 merge current_pool=0，R2 merge current_pool=25 条。
- R1 compose 的 base = S0（`S0 + "\n\n"` 精确匹配）；R2 compose 的 base = P（`P + "\n\n"`）；R2 compose 的 `DISTILLED EXPERIENCE` = R2 pool（38,062 chars）。
- R1 池 25 条 36,579 chars；R2 池 25 条 38,062 chars（22 条编辑、标题 25 条同）。
- **R2 候选 63d00157（8502 chars）只有 337 条 gate 回执**（EVO/2/gate），从未在 Test2765 上评过。R2 被拒（net 17 < best 36）；final P = R1。
- No-Pool-R2 的预期：`parent` 解答与带池 R2 的 parent 完全相同（无池输入，可复用 70 条）；`rewrite` prompt 只去掉 `## DISTILLED EXPERIENCE` 段
  （`experiences=''` 时 `make_rewriter_user` 不输出该段，`variant_hint` 保留）。

---

## 3. 各消融的成本统一核算（按真实逐阶段）

假设 8 workers，吞吐 6.4 req/min（evolve 实测）/ 9.4 req/min（eval 上限）→ 时间区间 [N/9.4/60, N/6.4/60] 小时。

| 消融（单候选） | 编辑调用 | 求解调用 | 合计 | tokens（估） | 时间（h，6.4–9.4/min） |
|---|---:|---:|---:|---:|---|
| No-Aggregation（R1 prove，1 compose + gate337） | 1 | 337 | **338** | ~1.9M（compose ~30K chars + gate 1.83M） | 0.60–0.88 |
| Local Update（1 local-compose + gate337） | 1 | 337 | **338** | ~1.9M | 0.60–0.88 |
| No-Distill（1 merge + 1 compose + gate337） | 2 | 337 | **339** | ~1.95M（merge ~0.06M + compose ~0.01M + gate ~1.83M） | 0.60–0.88 |
| No-Historical-Pool 方案 A（1 merge + 1 compose + gate337） | 2 | 337 | **339** | ~1.9M | 0.60–0.88 |
| **No-Historical-Pool 方案 B（R2 无池，复用 parent）** | 353（rewrite 280 + distill 70 + merge 1 + compose 1 + …） | 617（train 280 + gate 337）→ 合计 **969** | **969** | 4.7–7.8M | 1.7–2.5 |
| No-Historical-Pool 方案 B（含重新跑 parent） | 353 | 687 | **1,039** | 5.2–8.3M | 1.8–2.7 |
| 可选：每项 + Mini559 验证（只评候选 vs P） | 0 | 559 | **+559** | ~0.9M | 1.0–1.45 |
| 可选：若候选被接受 → 传播到 R2 | 同 §2.5 | — | **+969** | — | — |
| 可选：Test2765 一次 | 0 | 2,765 | **+2,765** | ~5.1M | 4.9–7.2 |

> 说明：`tokens` 中「编辑调用」是按实测均值（distill 5.6K、merge 64–77K、compose 10–12K）估算；gate337 = 1.74–1.83M 实测。

**全部四项（单候选 + 可选 Mini559）合计**：338+338+339+969 = 1,984 次 → 加 Mini559×4 = +2,236 → **4,220 次**；
tokens ≈ 1.9+1.9+1.95+5.0 ≈ 10.8M（+ Mini ~3.6M）≈ **14.4M** → 时间 ≈ 3.1–5.2 h（+ Mini 2.5–4 h）。

---

## 4. 两类消融证据的区分（§7.2）

- **固定检查点机制消融**：固定 R1 的 70 题轨迹/蒸馏/池（无历史池轮），只改 M2（No-Distill）/ M3a（No-Aggregation）/ M4（Local Update）→
  读数是「同一检查点下候选 gate net（+ 可选 Mini559）」。**不涉及** R2 与最终返回。
- **完整算法消融**：从合法分叉点（R2 rewrite 之前）去掉 M3b（No-Historical-Pool）重新跑完 R2 → 读数是「R2 候选是否会晋升；若两臂都拒绝，最终返回都是 P →
  最终返回性能无差异」。结论类型不同：前者说「候选质量」，后者说「整个算法最终输出的 skill」。

## 5. 正式消融的评价原则（§7.3，预注册）

若未来授权执行正式消融：
1. **生成候选之前**确定评价分支（gate337 为开发；Mini559 为验证；Test2765 仅一次、冻结后）；**不按 Gate/net 成绩挑选**候选。
2. 固定同轮、同父本（R1 的 S0 或 R2 的 P）、同协议（C0）、同题集（gate337 相同 337 qid；mini559 相同 559 qid）。
3. 区分 **Gate 开发评价** 与 **冻结测试评价**；区分 **候选性能** 与 **最终返回性能**。
4. 报告实际请求、token 与随机性局限；**不用 Test 反馈再调算法**。
5. 本轮只设计不执行；**未**授权任何在线请求。

## 6. 其他消融安排（§7.4）

- **No-AR**：已有 GLM（AR1 1768 vs P 1723 C0；AR1−P +45 p=.060）与 Flash（R 2238 vs P 2266；P−R +28 p=.16）的 P/R 对照，
  **0 新请求**；AR 作为附加机制单独分析（见 `APPSPLUS_FINAL_RESEARCH_SUMMARY.md` §5）。
- **No-Selection**：仅离线分析晋升/回退日志——已有证据：GLM A0fix R1/R2 与 Flash R1/R2 的 `accepted` 与 net；
  Flash R2 被拒后最终为 P；GLM R2 被拒; 若移除选择（直接取最后一个候选），Flash 会得到 R2 候选 63d00157（未评 Test）→ 不可冒充完整消融；
  只作描述性分析（0 请求）。
- **No-Exploration**：选择性实验，不预检、不启动。说明：移除 M1 意味着没有 4 变体对照 → M2（contrastive distill）也失去输入，
  属于结构性多模块移除，成本高、识别弱；只在有剩余预算时考虑。

## 7. 建议（供总控一次性决定）

**最小但足以支撑论文核心主张的新增实验组合（全部 Flash，C0，新 run_id，不改冻结产物）**：

| 优先级 | 消融 | 形式 | 请求 | 估计 tokens | 估计时间 |
|---|---|---|---:|---:|---|
| P0（推荐） | **No-Aggregation** | 固定检查点：R1 同 70 distill → 无 merge → compose → gate337 | 338 | ~1.9M | ~0.7 h |
| P0（推荐） | **Local Update** | 固定检查点：R1 同池（36.6K）→ local patch compose → gate337 | 338 | ~1.9M | ~0.7 h |
| P1（推荐） | **No-Historical-Pool 方案 B** | 完整 R2 无池（复用 70 parent）→ gate337；若被接受再 Mini559/Test | 969 | ~5.0M | ~2.0–2.5 h |
| P2（选择性） | **No-Distill** | 固定检查点：raw evidence → merge → compose → gate337 | 339 | ~1.95M | ~0.7 h |
| 可选 | 上四项各 + Mini559 验证 | — | +2,236 | ~3.6M | 2.5–4 h |

- **最小组合（P0×2 + P1）≈ 1,645 次、~8.5M tokens、约 3.5–4 h**（若再加 No-Distill 与 Mini：4,220 次 / ~14M / ~8–10 h）。
- **若资源允许**：四项全做 + 每项 Mini559 配对（4,220 次 / ~14M / ~8–10 h），并在授权后用新 run_id 记录（每项固定预注册，不事后挑结果）。
- **不建议**做：No-Exploration（结构性多模块，贵）；No-Selection 仅作离线分析（0 请求）；在无授权情况下做任何在线请求。
- **Pro 是否需要重训**（用于「4 模型统一算法」主表）见 `PAPER_MAIN_EXPERIMENT_MATRIX.csv`：Pro 历史结果为 D5 口径、旧版算法（固定 S0 合成等）→
  若论文主张「跨模型统一 A0fix」需 Pro 新跑（估 ~2,078 次 + 2,765×1/4 等，见 main matrix）；否则如实披露为「历史版本、D5」。
- **V3.2**：作为新增跨代际验证候选保留（不自动启动）；若要进主表需完整 3 臂（S0/SkillOpt/A0fix）估算见 main matrix。

---

*复现：`python3 ablation_preflight.py`（读取 ledger_EVO usage 与 controller.log 时间线；输出 `ablation_preflight.json` 与本节数值来源）。
本轮**未执行**任何消融，未新增 API。*

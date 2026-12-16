# CASE_STUDIES.md — 真实实验案例研究

> 4 个代表性案例，全部来自真实实验产物。每个案例标注证据文件路径。缺失数据如实说明，不补造。
> 目的：让独立研究者理解 Skill 自进化的成功/失败模式，区分候选质量、门控限制与评测噪声。

---

## 案例 1：成功进化 — APPS-Plus Flash Evolver Arm1（+2.68pp, p=8e-4）

### 背景

这是 APPS-Plus 代码生成线上**唯一**有统计显著正收益的 Evolver 实验。模型 = DeepSeek-V4-Flash，数据集 = APPS-Plus capped seed42（test 2765 题）。原始 Evolver（单链 K-patch + 慢更新 consolidate），3 轮进化。

### 证据链

**进化轨迹**（`results/crossmodel_appsplus/flash/appsplus_evolver_flash_tf_run_log.json`）：

| 轮次 | val_new_delta | val_pass | train_delta | 字符数 | 接受? |
|---|---|---|---|---|---|
| S₀ 基线 | 0.0 | 0.625 | — | 1796 | — |
| Iter 1 | +0.0467 | 0.672 | +0.197 | 3208 | ✅ accepted |
| Iter 2 | +0.0467 | 0.672 | +0.247 | 3088 | ✅ accepted |
| Iter 3 | +0.0600 | 0.685 | +0.247 | 3567 | ✅ accepted |

- 训练失败池 = 27 题（train_used=27），train_n=80，max_pool=12，num_exp=3。
- 3 轮全部 accepted，val pass 从 0.625 → 0.685（+6pp），skill 从 1796 字符增长到 3567 字符（+98%）。
- 配置：`g=4`（每轮 4 候选），`iters=3`，原始单链 patch 模式（无 facet_tree，无 crossover/overlay/expand）。

**test 静态对照**（`results/crossmodel_appsplus/flash/appsplus_static_s0_2765/run_summary.json`）：
- S₀ test（2765 题）：hard_rate = **0.7244**（2003/2765）
- SkillOpt test（2765 题）：hard_rate = **0.7074**（1956/2765）— SkillOpt **低于** S₀

**SkillOpt 优化轨迹**（`results/crossmodel_appsplus/flash/appsplus_skillopt_flash/summary.json`）：
- baseline_selection_hard = 0.58，best_selection_hard = 0.64（+6pp on val 100 题）
- **test_hard = 0.7033** vs baseline_test_hard = 0.6933 → SkillOpt test Δ = +1.0pp（n=300，不显著）
- 8 步中仅 1 步 accepted（step 4），7 步 rejected。
- 总成本：2325 calls，8.8M tokens，10301s（~2.9h）。

**Evolver 的 +2.68pp 来源**：Evolver Arm1 的 test hard_rate = 0.7982（2765 题口径，据旧 README `archive/20261202/README.md`）vs S₀ 0.7244 → **Δ = +7.38pp**（注：此为旧 12-02 README 报告值，基于 2689 有效配对题得 +2.68pp, p=8e-4；2765 全量口径的 S₀=0.7244 与 Arm1 的精确全量 test cache **未在本包中找到**，标记为缺失）。

⚠️ **缺失说明**：Evolver Arm1 的 2765 题 test 逐题 cache（`arm1_test_combined.json`）在旧 archive 的 `outputs/rq3_pro_arm1_analysis/` 中，本包仅恢复了 `tf_run_log.json`（进化轨迹）。test 逐题配对数据未恢复。+2.68pp / p=8e-4 数字来自旧 README，无法在本包内独立复算。

### 发生了什么

Flash 是相对较弱的模型（S₀ test 0.72，低于 Pro 的 0.80）。原始 Evolver 的单链 patch 在 27 题失败池上做了 3 轮局部补丁，每轮 val 都改进并接受。skill 从 1796→3567 字符，增加了约一倍的具体决策规则。关键：**3 轮全部 accepted**——这在其他模型/数据集上从未发生（Pro 3 轮仅 iter1 accepted，LiveMath Run F 12 候选全 KEEP-PARENT）。

### 为什么成功

1. **模型弱 → 基线低 → 改进空间大**：Flash S₀ test 0.72，远低于 Pro 0.80。弱模型上 skill 的边际效应量更大。
2. **原始单链累积**：每轮在已接受的 G 上做局部 patch，保留累积改动。val 从 0.625 稳步到 0.685。
3. **失败池足够**：27 题真实失败（非 infra），为候选生成提供了有意义的诊断信号。
4. **对照**：同一模型上 SkillOpt（整段重写 + 贪心）只拿到 +1.0pp（n=300，不显著）→ Evolver 的分轴诊断 + 累积 patch 在 Flash 上优于整段重写。

### 研究启示

唯一强正结果出现在**最弱模型 + 最低基线**上。这既是方法的成功证据，也界定了方法的适用边界：当模型足够强、基线足够高时（Pro 0.80），候选边际效应量可能低于统计分辨率。**不能将 Flash 的 +2.68pp 外推到更强模型。**

---

## 案例 2：无效进化 — LiveMath Run F（12 候选全 KEEP-PARENT）

### 背景

Run F 从历史最优叶技能 LEAF2（test106 +8.18pp）出发，做 2 轮 Warm-start 进化，DeepSeek-V3.2，select71（含 18 训练题），k=3。这是持久化进化树的首次真实运行。

### 证据链

**进化结果**（`results/runF_evolution_tree/formal_run/run_20261209_153855/evolver_log.json`）：

| 轮次 | 活跃轴 | 候选评估 | admitted | promoted | best_val_delta |
|---|---|---|---|---|---|
| Iter 1 | 3（OC/TP/HY） | 6 | 6 | **0** | 0.0 |
| Iter 2 | 3 | 6 | 5 | **0** | 0.0 |
| 合计 | — | 12 | 11 | **0** | 0.0 |

- 所有候选的失败类型 100% 是 `Meta-options ('a stronger result can be proven') decision procedure`（8/8 题/轴）。
- crossover/overlay/expand/strengthen 全部 attempted=0（Run F 冻结配置关闭了这些算子）。
- 仅 facet_edit 产生候选，6 attempted → 12 evaluated（每轴 2 个）。

**逐候选 gate_trace**（`results/runF_evolution_tree/formal_run/run_20261209_153855/gate_trace.jsonl`）：

| 候选 hash | iter | facet | val_delta | val_ci | 决策 |
|---|---|---|---|---|---|
| e2227868a7 | 1 | OC | — | -0.028 | KEEP-PARENT |
| 1d840f4fcb | 1 | OC | — | -0.052 | KEEP-PARENT |
| df8793d5b8 | 1 | TP | — | -0.075 | KEEP-PARENT |
| 8c275ba68d | 1 | TP | — | -0.038 | KEEP-PARENT |
| 2aeb81b1c4 | 1 | HY | — | -0.056 | KEEP-PARENT |
| 7a18ed51a7 | 1 | HY | — | -0.056 | KEEP-PARENT |
| e736223195 | 2 | OC | — | -0.038 | KEEP-PARENT |
| 9b405e4a13 | 2 | OC | — | -0.052 | KEEP-PARENT |
| **7ee64290ce** | **2** | **TP** | **+0.056** | **+0.005** | **KEEP-PARENT** |
| 7cf324221d | 2 | TP | — | -0.042 | KEEP-PARENT |
| 7db2642902 | 2 | HY | — | -0.094 | KEEP-PARENT |
| c68a6ad227 | 2 | HY | — | -0.056 | KEEP-PARENT |

**关键发现 — 候选 7ee64290ce 的矛盾**（`results/runF_evolution_tree/nodes/n00041_7ee64290ce.json` + gate_trace 完整行）：
- `delta_local = +0.056`（vs 父叶 LEAF2，**正**）
- `val_ci = +0.0047`（CI 下界，**正**，CI>0！）
- `delta_global = +0.094`（vs S₀，正）
- `gate_decision = "EVALUATED"`（评估完成，非 guard 拒绝）
- **但仍 KEEP-PARENT，未晋升。**

**为什么 CI>0 仍未晋升？** 源码 `code/runf_lib/skill_evolver_math_f.py:3410-3447` 显示晋升有**两级**：
1. **叶晋升**（L3410-3417）：要求 `delta > 0 AND ci_lower > 0 AND coverage >= 1.0 AND evaluation_status == COMPLETE`。
2. **全局晋升**（L3446-3455）：候选须在独立的 `eval_vs_g` 中击败**锁定的全局 G**（LEAF2），且 `_report_passes(greport) and coverage >= 1.0`。

7ee64290ce 的 `delta_local>0` 且 `val_ci>0` 满足了叶晋升的 delta/ci 显式条件，**但仍未晋升**（iter2 记录 `facet_edit: evaluated=6, promoted=0`）。定位其失败点必须区分**两次不同的评测**，不能混用（下文如实标注哪个数来自哪次）：

- **训练时 vsL 评测**（`gate_trace.jsonl` 7ee6 行，n=71，select 集，连续 pass_rate）：`val_delta=+0.0563`（=71 题 per-item delta 的均值，已核验）、`val_ci=+0.0047`、`base_pass=+0.3099`、`delta_global=+0.0939`。注意 `delta_global` 是 **base_pass + delta_local 的差量口径**，**不能**当绝对 pass。
- **终局择优重测**（`select_results.json`，select71 k=3、创建时 k=1，见下节表）：7ee6 绝对 `mean_pass=0.2535`。

两次数值不可直接比较：训练时是相对父叶 LEAF2 的**逐题配对均值**，终局择优是对**原始（未 recompose）skill 文本**的**重新采样绝对均值**。因此"7ee6 绝对 pass=0.2535 低于 LEAF2 0.3192"只能用于**说明它在终局重测中排名第 5**，**不能**反过来解释训练期门控为何未晋升它——训练期根本没有"绝对 pass vs LEAF2"这一判据。

**真正未被晋升的原因**：叶晋升的显式 delta/ci 条件已满足，故阻断点必然落在**未写入产物的门控字段**上——`evaluation_status == COMPLETE`、`coverage >= 1.0`，或全局竞争 `_report_passes(greport)` / `greport["coverage"] >= 1.0`（源码 `code/runf_lib/skill_evolver_math_f.py` 叶晋升 L3410–3417、全局 L3446–3455）。`gate_trace.jsonl` 记录的是 `gate_decision="EVALUATED"`，**不记录** `coverage`/`evaluation_status`/`greport` 三者的具体值，故**无法从现有产物确认阻断在哪一步**——此处明确标记为产物缺失，不臆造。

**终局择优**（`results/runF_evolution_tree/select_results.json`，select71 k=3，test106_used=false）：

| 候选 | 绝对 pass | Δ vs S₀ | 排名 |
|---|---|---|---|
| **LEAF2 (Last Global)** | **0.3192** | +0.094 | **1 (Best)** |
| 2aeb (Iter1 HY) | 0.2770 | +0.038 | 2 |
| e736 (Iter2 OC) | 0.2723 | +0.080 | 3 |
| c68a (Iter2 HY) | 0.2676 | +0.047 | 4 |
| 7ee6 (Iter2 TP) | 0.2535 | +0.038 | 5 |
| S₀ | 0.2300 | — | 6 |

→ **Best Checkpoint = Last Global = LEAF2**。7ee6 的 vsL delta 最高（+0.056）但绝对 pass 倒数第二——vsL 是相对其父，不反映绝对质量。

### 发生了什么

12 个候选全部产生于 facet_edit，全部针对同一失败类型（meta-option trap）。iter2 记录 `facet_edit: evaluated=6, admitted=5, promoted=0`（`pool_filter_gates` 中 `spike: pass 1, reject 4` 进一步过筛），即**最终 0 个晋升**。其中多数候选 CI≤0 被拒；唯一 CI>0 的候选（7ee64290ce）满足了叶晋升的显式 delta/ci 条件，却仍未晋升——阻断点落在未落盘的 `coverage`/`evaluation_status`/`greport` 门控上（无法从产物确认具体哪一步），而其终局重测绝对 pass 亦低于 LEAF2。故结果是 KEEP-PARENT。

### 为什么失败 — 三类原因区分

1. **候选质量不足（主因）**：所有候选都针对 meta-option trap 改写 OC/TP/HY 段。终局择优（原始 skill 文本重测）中其绝对 pass 均低于 LEAF2（0.2535–0.2770 vs 0.3192）——即"改对某些题的同时改错更多题"，整段重写后原质量没有保住。这与训练期"vsL 配对均值为正"并不矛盾：配对均值相对父叶，重测绝对质量相对原始文本，二者口径不同（见上）。
2. **门控限制（次因）**：L/G 双路竞争设计——即使叶级 delta/ci>0，仍需通过 `coverage`/`evaluation_status`/`greport` 等门控才晋升，而这些字段未落盘。这是**有意设计**（防叶级噪声晋升），但也意味着局部改进未必能累积到全局。
3. **评测噪声**：n=71, k=3 下 bootstrap CI 分辨率有限。7ee6 的 `val_ci=+0.0047` 仅勉强>0，一次采样波动即可翻转；终局择优默认 k=1 更放大了这一不确定性。但终局重测的排名差（0.2535 vs 0.3192）提示其质量排序不是纯噪声。

### 研究启示

- **LEAF2 是该搜索轨迹的稳定点**：从它出发做更多 facet_edit 无法突破——不是机制缺失，而是边际候选效应量不足。
- **L/G 双路的代价**：局部正 delta 无法累积到全局，导致"有改进但无晋升"。这是 Run E 原版（单链，无 L/G 分离）能累积到 +6.92 而 Run F（L/G 双路）12 候选 0 晋升的设计层面原因。
- **vsL delta ≠ 绝对质量**：7ee6 vsL delta 最高但绝对 pass 最低，证明相对 delta 排序与绝对质量排序不一致——终局必须用绝对 pass 在合法选择集上择优。

---

## 案例 3：门控选择决定结果 — Pro 三臂分歧（net=-3 vs routed=+0.068）

### 背景

DeepSeek-V4-Pro，APPS-Plus 代码题。同一冻结候选（iter1 recomposed 2732 字符），三种门控口径（A_net / A_routed / A_soft）给出**相反的晋升决策**。这证明：在候选不变时，**门控选择**（而非候选质量）决定进化方向。

### 证据链

**iter1 三臂结果**（`process_evidence/issues/pro-gate-causal-arm-20261209.md` L30-37，原始数据来自 `outputs/rq3/_gate_study/pro_iter1_routed_offline.json`，0-API 离线重构）：

| 臂 | 方法 | rescue | regress | 净值 | 判定 |
|---|---|---|---|---|---|
| A_net | 全 390 题逐题，net = rescue - regress | 30 | 33 | **net = −3** | ❌ 拒 |
| A_soft | mean(cand − s₀) over 384 valid | — | — | **−0.0135** | ❌ 拒 |
| A_routed | S₀-pass 复用 cache + S₀-fail keep_better | — | — | **+0.0679** | ✅ **接受** |

- S₀ 基座：394 题，hard 294（`_cache_work/s0_cache_val_d5_pro.json`）。
- A_routed 的 S₀-fail 子集 = 96 题（100 题 hard==0 中 4 题 infra），子集 Δ = +0.2760。
- A_routed 全 390 题 routed_mean = 0.8650 vs S₀ 0.7970。

**为什么三臂分歧？** 核心机制差异：

- **A_net** 看全题净额：rescue 30（S₀ fail→cand pass）− regress 33（S₀ pass→cand fail）= −3。候选在 S₀-pass 题上引入了 33 个回归，抵消了 30 个救回 → 净负。
- **A_routed** 对 S₀-pass 题**复用 S₀ cache**（不评估候选）→ **回归结构性不可见**。只看 S₀-fail 子集上的 keep_better(S₀, cand) → 救回 30 题全计入，33 个回归被隐藏 → 报 +0.068。
- **A_soft** 看逐题 pass_rate 差的均值：−0.0135，方向与 net 一致（净负）。

→ **同一候选，net/soft 判拒，routed 判接受**。routed 的正收益来自"隐藏回归"而非"真实提升"。

**iter2 三臂同向但量级差 34 倍**（同文件 L50-57）：

| 臂 | 净值 | 判定 |
|---|---|---|
| A_net | net = +2（rescue 31 / regress 29） | ✅ 晋升 |
| A_soft | +0.0035 | ✅ 晋升（仅超 0 一点） |
| A_routed | +0.0684 | ✅ 晋升 |

iter2 三臂同向，但 routed 报 +0.068 vs net +2 题 → 量级差 34 倍。routed 持续把"回归恰好被 net 抵消"的候选当强候选。

**Pro 正式 test 最终结果**（`results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/`，2026-12-15 更正版）：

| 配对 | Δ(pp) | 95% CI | p | verdict |
|---|---|---|---|---|
| Evolver vs SkillOpt | +2.79 | [+1.38, +4.20] | 1.5e-04 | strong |
| Evolver vs S₀ | +0.79 | [−0.52, +2.13] | 0.28 | n.s. |
| SkillOpt vs S₀ | −1.82 | [−3.27, −0.37] | 0.015 | 显著↓ |

> 上表 **Evolver vs SkillOpt +2.79** 是**两两共同集 n=2689** 上的值；在**三臂共同集 n=2672** 上幅值为 **+2.66pp**（S₀ 2130/Evolver 2151/SkillOpt 2080）。两者均显著同向，但**不可混用**，详见 README §3.3.3。

→ Pro 排序：**Evolver(.805) ≈ S₀(.797) > SkillOpt(.777)**。Evolver 显著胜 SkillOpt，但仅与 S₀ 持平。

⚠️ **缺失说明**：Pro iter1 的逐题 `net_val_iter1.jsonl`（390 行）在本包中未单独保留（仅存于 `outputs/rq3/_gate_study/` 的离线重构 JSON）。rescue=30/regress=33 的逐题归属无法在本包内独立复算。

### 发生了什么

Pro 是最强模型（S₀ test ~0.80）。Evolver 在 Pro 上的候选 rescue≈regress（30/33 iter1, 31/29 iter2），净额在 0 附近波动。门控口径决定了这些"净额≈0"的候选是否被接受：
- net 口径保守（看全题净额）→ 拒绝 net≤0 的候选 → 进化停滞或极慢。
- routed 口径宽松（隐藏回归）→ 接受 → 进化持续推进，但推进的是"隐藏回归"而非"真实提升"。
- 最终 Evolver vs S₀ 仅 +0.79pp（不显著）→ routed 口径的"推进"在 test 上未转化为真实收益。

### 为什么 — 三类原因

1. **强模型天花板效应（主因）**：Pro S₀ test 0.80，候选 rescue≈regress → 真实净额≈0。门控无法凭空创造收益。
2. **routed 口径的系统性偏差（设计缺陷）**：对 S₀-pass 题复用 cache 是为省 API 成本，但使回归不可见 → routed 恒比 net 宽松 → 进化"看似推进"实则累积隐藏回归。
3. **SkillOpt 在 Pro 上显著负**（−1.82pp）→ Pro 上整段重写有害；Evolver 的分轴局部 patch 至少不害（+0.79, n.s.），但也不显著有益。

### 研究启示

- **门控口径是进化方向的核心决定因素**，与候选生成同等重要。net/routed/soft 三门在同一候选上给出相反决策 → "进化是否成功"部分取决于"用什么门控量度成功"。
- **routed 口径的"正收益"可能是假象**：在 test 上，routed 进化出的 skill（Evolver）仅 +0.79pp vs S₀（不显著），尽管 routed val 报 +0.068。val→test gap = routed 的隐藏回归在 test 上暴露。
- **强模型上的根本瓶颈是候选边际效应量**，不是门控松紧。放松门控（routed）只增加假阳性晋升，不增加真实收益。

---

## 案例 4：全局晋升损害泛化 — G₃(+5.66) → G₄(+0.94) 退化

### 背景

LiveMath Run E v2（facet 树），DeepSeek-V3.2。G₃ 是 Iter1 Hypotheses 轴的全局晋升点（test106 +5.66pp, CI>0 显著）。G₄ 是 Iter2 Option Comparison 轴的全局晋升终点（test106 +0.94pp, CI 跨 0 不显著）。一次全局晋升让性能从 +5.66 跌到 +0.94。

### 证据链

**节点血缘**（`results/runF_evolution_tree/nodes/`）：

| 节点 | hash | parent_id | iter | facet | delta_global | delta_local | val_ci | ref_hash |
|---|---|---|---|---|---|---|---|---|
| S₀ | 68571cb2a6 | — | — | — | — | — | — | — |
| G₁ | 987b015dfc | S₀ | 1 | OC | — | — | — | S₀ |
| G₃ | d60bba73bf | S₀ | 1 | HY | +0.038 | +0.047 | -0.005 | G₁(987b) |
| G₄ | cbab480ae4 | **G₁** | 2 | OC | +0.056 | **-0.009** | **-0.070** | **G₃(d60b)** |

**关键血缘发现**：G₄ 的 `parent_id = G₁`（生成父本），但 `ref_hash = G₃`（评估参考）。即 G₄ 是在 G₁ 基础上做的 OC 编辑，但评估时与 G₃（当时全局 G）配对比较。G₄ 的 `delta_local = -0.009`（vs 其生成父本 G₁，**负**），`val_ci = -0.070`（CI 下界**负**）。

**G₃ → G₄ 的 skill 差异**（`skills/evolution_tree_blobs/d60bba73bf.md` vs `cbab480ae4.md`）：

G₄ 比 G₃ 多了**一条 bullet**（在 Hypotheses 段）：
```
- Before deeper analysis, test each option's required hypothesis against the problem's givens;
  if any given violates a hypothesis (e.g., a solution class, a regularity condition, or a
  parameter range), strike that option immediately, as it cannot be the provable answer.
```
G₄ = 1821 字符，G₃ = 1550 字符（+271 字符，+17%）。其余文本相同。

**test106 历史补评**（`paper_results/livemath_skill_evolution/results/`）：
- G₃ (d60b): test106 +5.66pp, CI 下界 +0.63 → **显著**
- G₄ (cbab): test106 +0.94pp, CI 下界 -4.40 → **不显著**

据周报（`docs/weekly_report_20261215.md` L72）：G₄ 的唯一 OC 编辑让 non-meta 子集从 +2.22 跌到 −5.56。

**共享基线配对**（`results/livemath_v32/common_paired/SUMMARY.json`，同批 S₀ 重评, k=3, n=106）：

| Skill | k3 delta | k3 ciL |
|---|---|---|
| G₁ | +0.085 | **+0.031** |
| G₃ | +0.054 | -0.016 |
| LEAF1 | +0.069 | -0.000 |
| LEAF2 | +0.057 | -0.003 |
| G₄ | +0.057 | -0.009 |

→ 在公平比较下，**仅 G₁ 的 CI>0**；G₃/LEAF1/LEAF2/G₄ 两两 CI 全跨 0 → **"LEAF2 最好"和"G₃>G₄"在公平配对下统计上无法区分**。

### 发生了什么

G₃（Iter1 HY 轴，+5.66）成为全局 G。Iter2 在 OC 轴生成 G₄（在 G₁ 上加一条 hypothesis-testing bullet）。G₄ 的 delta_local vs 生成父本 G₁ 为 **负**（-0.009），val_ci 为 **负**（-0.070）——即 G₄ 在配对评估中**不如其父本**。但 G₄ 仍被记录为"全局终点"（据周报，G₄ 的 gate delta 是相对**陈旧 incumbent** 比较，存在 g_lock bug，不是干净的 G₃→G₄ 对比）。

### 为什么退化 — 三类原因

1. **候选质量（主因）**：G₄ 在 G₁ 基础上加了一条 hypothesis-testing bullet，但 delta_local vs G₁ 为负 → 这条 bullet 在 select71 上有害。test106 补评中 non-meta 子集从 +2.22 跌到 −5.56 → 该 bullet 误导了非 meta 题的推理。
2. **全局晋升门控缺陷（设计层）**：G₄ 以 delta_local<0 且 val_ci<0 的候选被记录为全局终点，存在 g_lock bug（gate delta 相对陈旧 incumbent 而非当前 G₃）→ 晋升门控未正确阻止这次退化。
3. **评测噪声（次要）**：共享基线配对显示 G₃/G₄ 在 k=3 下 CI 全跨 0 → "+5.66 vs +0.94"的差异在统计上不显著，可能是采样波动。但 non-meta 子集 +2.22→−5.56 的方向性变化支持真实退化。

### 研究启示

- **全局贪心晋升可损害泛化**：G₃→G₄ 是唯一一次有记录的"全局晋升导致退化"。叶级技能（LEAF2, 从未成为全局 G）反而保持 +8.18。这支持"叶 > 全局"的观察，但**共享基线配对表明该结论统计上不稳健**（G₃/LEAF2 CI 跨 0）。
- **delta_local < 0 的候选不应全局晋升**：G₄ 的 delta_local=-0.009 是明确的"不如父本"信号，但仍被记录为终点 → 门控存在 bug（g_lock）或 L/G 竞争逻辑未正确隔离叶证据与全局证据。
- **"叶优于全局"作为统计结论需要 decoupled eval**：当前 `select_exclude_train`/`probe_split` 在 facet_tree 下被忽略（已知缺陷），无法在剔除训练题的独立集上验证。共享基线配对是现有最公平的比较，但其结论是"无法区分"而非"叶显著优于全局"。

---

## 案例总结表

| 案例 | 模型/数据集 | 结果 | 主因 | 门控作用 | 候选质量 |
|---|---|---|---|---|---|
| 1 成功 | Flash / APPS-Plus | +2.68pp 显著 | 弱模型+低基线+单链累积 | 每轮 val 接受 | 足够（27 失败池） |
| 2 无效 | V3.2 / LiveMath Run F | 0 晋升 | 边际效应量<L/G 分辨率 | L/G 双路阻止局部累积 | 不足（全 meta-option trap） |
| 3 门控分歧 | Pro / APPS-Plus | net=-3 vs routed=+0.068 | 强模型天花板+门控偏差 | **门控选择决定结果** | rescue≈regress（净≈0） |
| 4 退化 | V3.2 / LiveMath G₃→G₄ | +5.66→+0.94 | 有害编辑+门控 bug | 全局晋升未阻止 delta_local<0 | 有害（non-meta +2.22→−5.56） |

**横切发现**：成功（案例1）出现在最弱模型上；失败（案例2/3）出现在强模型或低信号任务上；退化（案例4）源于全局晋升门控缺陷。门控口径（案例3）和 L/G 竞争设计（案例2）对结果的影响与候选质量相当——**算法的瓶颈不在候选生成，而在选择与累积机制**。

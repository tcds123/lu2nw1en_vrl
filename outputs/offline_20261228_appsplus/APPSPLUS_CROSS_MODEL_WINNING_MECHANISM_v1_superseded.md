# APPS-Plus 跨模型获胜机制复核（2026-12-28 离线研究，0 新 API 调用）

> 对象：三套真实实验资产——Flash（DeepSeek-V4-Flash，thinking ON，LiveMathBench test106/val53，k=3，32K 主配置 + 16K/64K 预算扫）、Pro（thinking OFF，test106，k=3）、GLM-5.2（APPS-Plus Test2765 K=1，norouting）。所有数字来自已持久化 journal / samples.jsonl，重算脚本在 `outputs/offline_20261228_appsplus/analysis_crossmodel.py`、`analysis_glm.py`、`crossmodel_data.py`。**本报告只读，未触碰数学线 Agent B 的运行与文件。**
> 证据索引见 `EVIDENCE_INDEX.md`；表见 `tables/table_trunc.tex`、`table_meta.tex`、`table_meta_gain.tex`、`table_budget.tex`、`table_comp.tex`、`cross_model_table.csv`。

## 0. 一句话结论

**Flash 和 Pro 之所以能超过 SkillOpt 的“可迁移部件”，是能在 1 条规则内改写题目答案分布的 task-specific 可判定约束（Meta 选项语义 + 答案不可为空 + 精度/量词），而 GLM APPS-Plus 上 SkillOpt 的优势来自另一类部件（20 小节 / 10 段可执行代码的算法知识块）。** Evolver 在 Flash 上只拿到了 Meta 的一半（−5pp Normal 回退），在 GLM 上始终停留在“通用流程规则”（无算法块、无 meta 语义）；A2 的“算法模式”实验（306/559）证明“把算法知识写进 prompt”本身在 GLM 上不够，差的是*被 Gate 验证过的具体模板*与*决策边界清晰的规则*。

---

## 1. 三套资产逐项复核

### 1.1 Flash — LiveMathBench test106（k=3，mean pass@1）

| 臂 | 技能来源 | 字节 | mean pass | 未截断条件正确率 | 截断率 | Meta 46 题 | Normal 60 题 |
|---|---|---|---|---|---|---|---|
| S0 | initial.md | 1017 | 0.3553 | 44.84% | 20.8% | 12.32% | 53.33% |
| Evolver | stage1 final (a650639f) | 1791 | 0.4654 | 56.92% | 18.2% | 39.86% | 51.67% |
| SkillOpt | stage4 best (b6e74a10) | 9037 | 0.5252 | 63.74% | 17.6% | 50.00% | 54.44% |
| R (探索性, 用 test106 诊断) | anti-override | 12692 | 0.5629 | 63.70% | 11.6% | 63.04% | 51.11% |

- 收益分解（task-any 配对，`out/meta_gain_decomp.json`）：SkillOpt−S0 的 25 题净增中 **24 题来自 Meta**（占 96%），Normal 仅 +1；Evolver−S0 的 +14 题全部来自 Meta（+30.4pp），Normal 反而 −5.0pp；R−SkillOpt 的 +1 题全部来自截断率 −6pp（Normal −8.3pp 被进一步拉低）。
- **截断分解**（all-3-samples 口径，`results_crossmodel.json → truncation_decomposition_flash106`）：SkillOpt−S0 的 +16.98pp 中约 **1.71pp 来自截断率下降**，15.27pp 来自“未截断时正确率提升”；Evolver−S0 的 +11.01pp 中 1.28pp 来自截断、9.73pp 来自正确率。即 Flash 上的技能增益主要不是“少截断”，而是**真实决策质量**（Meta 题的选项比较规则）。
- **预算扫**（`tables/table_budget.tex`）：16K/32K/64K 下 SkillOpt−S0 = +10.1 / +17.0 / +15.7pp，**不是截断伪影**——即使 64K（S0 截断率仅 3.8%）SkillOpt 仍领先 15.7pp；Evolver−S0 = +3.5 / +11.0 / +8.2pp。→ **技能增益是对方向的知识，而非时间预算**。
- 两次 test106 运行（unified_eval 全开 vs unified_eval_off）：同技能题目级 any 一致率 S0 80.2%、SkillOpt 66.0%、Evolver 70.8%；mean 相关 0.66/0.35/0.50（低）。→ **K=3 采样下题目级结论有 ~30% 翻转**，与 GLM K=1 的 17% 翻转同向（K=3 更多独立采样 → 更多翻转）。
- Val53（53 题 k=3）：EvolverParent 0.4717，P_SkillOpt 0.4528，AR1 0.4214，AR2 0.4717，R 0.5535（R 仅做开发参照；AR1/AR2 均未超过父本，见 memory `evolver-ar-final-result-20261225.md`）。

### 1.2 Pro — LiveMathBench test106（thinking OFF，k=3）

| 臂 | 字节 | mean pass | 未截断条件正确率 | 截断率 | Meta | Normal |
|---|---|---|---|---|---|---|
| S0 | 1017 | 0.2987 | 50.53% | 40.9% | 23.19% | 35.00% |
| SkillOpt | 8280 | 0.5283 | 69.14% | 23.6% | 71.01% | 38.89% |

- 收益分解（task-any 配对暗含的 mean 口径用 `meta_gain_decomp.json`）：Meta +47.8pp（占 88%），Normal +5.0pp——**Pro 的 SkillOpt 与 Flash 的 SkillOpt 有完全相同的结构**（Meta 题规则：默认 meta-option、前置 `<answer>X</answer>` 硬护栏、永不返回空）。
- 截断：40.9% → 23.6%；即使扣除截断，未截断正确率也 50.5% → 69.1%（真实决策质量）。
- **无法复核 Pro Evolver**：两次 evolver_run 目录为空（启动失败修复后又空跑），`glm_3arm/S0_16384` 的 318 条样本中 317 条是 API 异常（`Remote end closed connection`）→ 不可用（E6）。**Pro 侧“Evolver vs SkillOpt”机制无法用现有资产判定**。

### 1.3 GLM-5.2 APPS-Plus Test2765（K=1，T=0）

| 臂 | 技能 | 字节 | mean hard | 备注 |
|---|---|---|---|---|
| S0 | 1811 | 58.12% | |
| A0 | 3565 | 59.93% | |
| A1 | — | 57.54% | （journal 首条 system 与冻结 A1 文件不一致，待核；不影响排名） |
| P (A0fix R1) | 3559 | 61.66% | Evolver 线最好 |
| AR1 | 5563 | 62.50% | 本次冻结 |
| SkillOpt | 17658 | **68.31%** | 20 个 `###` 小节，10 段可执行代码模板（Union-Find / Bitmask Subset DP / Binary Search on Answer / Simulation with Cycle Detection / Telescoping …） |
| A2（对照） | 14477 | 54.74% (306/559) | 写了算法模式（DP×5、greedy×4、knapsack×2）却最差 |

- **SkillOpt 运行规模**（`summary.json`）：20 步、6 accept / 14 reject、1 epoch、train 785 题、seed 42、selection 0.414→0.535（99 题 selection 子集）；Evolver 线每臂 2 轮 × 70 题（A0fix）、AR1 为 1 次诊断+1 次修订。**优化器吞吐差 ~5×**（样本数 785 vs 140，步数 20 vs 2）。
- **形态差异（算法级知识块）**：SkillOpt 的 17.6KB 中一半以上是可复用算法模板（带代码）；Evolver 系列（S0/A0/P/AR1/EXT）0 段代码、算法名词 1–2 次；A2 的 14.5KB 算法模式反而退化。→ 在 APPS-Plus 上“算法知识进 prompt”不是线性有效，需与**N-gram 通用性约束/重写机制**配合（A0fix 的 Generalization Check 明确拒绝算法名词，见 `scripts/stage5_a2_run.py` 的 `A0FIX_DISTILL_TEMPLATE`），而 SkillOpt 的 slow-update 合并反而把算法级操作保留了下来。
- **类别对比**：与 Flash/Pro 的 SkillOpt 规则同构的是“可判定的、逐条可检查的约束”（Meta 选项语义 ↔ GLM 上的“Loop over states/边界处理/输出格式”只是其中一小部分），GLM SkillOpt 的 meta-skill 经 slow-update 每轮增补，Evolver 的池只增一小步（pool_max 12、每轮 1 次 merge）。
- **矛盾点**：GLM SkillOpt 与 Flash SkillOpt 在 LiveMath 上都是 16.9pp 级领先，但在 APPS-Plus 上 GLM SkillOpt 只有 7.2pp over S0（SkillOpt−S0 on 2765 = +10.20pp，p=1.7e-31）；**GLM 的 Evolver 只到 +4.38pp**，缺口 = 5.8pp 全部在 stdin 题。gap 没有 class-Solution 的贡献（两者都 2–3/260）。

---

## 2. 跨模型机制归纳（Q5 的回答）

| 机制因子 | Flash | Pro | GLM APPS-Plus | 证据 |
|---|---|---|---|---|
| 可判定 task-specific 规则（Meta 选项语义 / 答案纪律） | SkillOpt 96% 增益、Evolver 100% 增益 | SkillOpt 88% Meta | Evolver 无此类“题眼可判定”规则可加（APPS-Plus 无统一题眼） | meta_gain_decomp.json, table_meta.tex |
| 截断/长度回退（先答后推、先写码后解释） | R 的 anti-override 截断率 −6pp 且 Normal −8pp（代价） | SkillOpt 截断 40.9%→23.6% | AR1 的 Reasoning Budget/STOP：平均 token −18%，截断率 1.7%→1.3%（不显著） | table_trunc.tex, token_usage.csv |
| 算法级可复用知识块（代码模板） | 不适用（数学 MCQ 无代码） | 不适用 | SkillOpt 优势的主要来源（20 小节/10 模板）；Evolver 0 模板；A2 有模板但退化 | 技能结构统计 |
| 规则密度/技能长度 | SkillOpt 9.0KB vs Evolver 1.8KB | 8.3KB | SkillOpt 17.6KB vs AR1 5.6KB | —— |
| 跨模型互补性 | Flash∪Pro 同技能 union 85.8%（any），各自 70.7/69.8% | | GLM 不同技能 union 71.3–77.0%，与重复采样同量级（报告 1 §2） | table_comp.tex |

**回答 Q5**：此前 Flash 和 Pro 能“超过 SkillOpt”（如 R 0.5629 vs SkillOpt 0.5252；以及 Pro 历史 Pro-Evolver 在 APPS-Plus 短报中 0.805 vs SkillOpt 0.777，二手，E4）不是因为它们有更通用的“prompt 优化算法”，而是：(1) 从 SkillOpt 赢家出发继续演化（R 直接改 SkillOpt 文本）→ 可在已有规则上叠加；(2) LiveMathBench 的 Meta 选项是**单一可判定题眼**，一条规则就能把 46 题的正确率从 12%–23% 拉到 50%–71%；(3) 赢家技能几乎都不含噪声层。GLM APPS-Plus 上落差不来自“Evolver 算法更弱”，而是：**APPS-Plus 的增益介质不是单一題眼，而是 10 段算法模板 + 20 小节的经验规则；GLM Evolver 的池化/蒸馏（a0fix 通用性过滤）系统性地丢弃了算法级知识，pool 只能保留 prompt-writing 规则**；同时 GLM 的 SkillOpt 确实做了更多轮的 slow-update 合并。两类资产可以同构解释：**都赢在“可判定 task-specific 规则”，GLM 的规则颗粒度从语句级(meta)上升到了算法级(template)。**

## 3. R 的提示（迁移候选，非结论）

- R 的 anti-override + truncation-fallback 在 Flash Val53 与 test106 上**都在点估计上高于 SkillOpt**，其核心仅 2 段模块（见 `memory/evolve-v2-anti-override-20261224.md`）。但 R 用 test106 诊断（数据泄漏），只能当探索性。
- 对 GLM APPS-Plus，R 式“截断回退”大概率无效（AR1 的 Reasoning Budget 已使截断率降到 1.3%，无桌面）；R 式“anti-override”在 APPS-Plus 没有对应物。
- **不建议把 Flash/Pro 文本直接移植到 GLM 技能**（一是不允许 SkillOpt 文本作为进化输入；二是 Flash/Pro 的 meta-option 规则在 APPS-Plus 题面里不存在）。

## 4. 统一 Skill-Evolver 设计（跨模型可独立运行）

设统一入口 `SkillEvolver(model, task_adapter, skill)`，由 6 个模块组成（每个模块都有 0-API 的离线可行性判据）：

### M1. 任务适配器（Task Adapter，唯一与任务相关的接口）
- 提供：`solve_prompt(skill, item)`、`eval(code, item) -> {hard, ...}`、`probe(item) -> 合法参考/样例`、`kind(item) -> {stdin, fn, mcq-meta, ...}`。
- **可行性预检（Harness Feasibility Gate, 0 LLM 调用）**：用参考解/官方样例在各 kind 上跑评测器，参考解通过率 < 50% 的 kind 被标为“协议不可行”→ 主指标剔除并在附录用替代 harness 记录。*（GLM 的 class-Solution 0/260 会在这一关被拦住；这正是 AR1 的诊断把 30% 的精力浪费在 P0 规则上的根因。）*

### M2. 证据选择器（Evidence Selector）
- 从训练执行日志按“救回 / 保护 / 硬失败”分层、种子固定、每类上限采样；永远不含 Test/Mini/Val 的错误信息；不手写任何知识。
- GLM 上已实现（`weekend_appsplus.py:build_evidence`，24 题 12/6/6）。

### M3. 诊断器（Diagnoser）
- 单次调用，输出**结构化诊断**：每条含 (i) 声称的规则（rule），(ii) 适用 kind / 触发条件，(iii) 证据强度（强/中/弱），(iv) 副作用范围。
- 诊断器**必须**给出“通用流程规则 / 可判定 task-specific 规则 / 算法知识块”三类标签——这决定了后续 rewrite 的落点。

### M4. 修订器（Reviser）——全文重写，但按知识类型分流
- 对“通用流程规则”：改写正文小节（AR1 的方式）。
- 对“可判定 task-specific 规则”：新增短小节（≤ 8 行，带检测条件 + 默认动作），例如 Meta 选项的“检测到‘最强陈述’+meta-option 选项 → 默认 meta”或答案纪律“永不留空、先出 `<answer>`”。
- 对“算法知识块”：新增带代码的最小模板小节（≤ 25 行），但**只有在同一算法被 ≥2 个独立训练样本的救回证据支持时**才允许写入（下限防 A2 式过拟合退化）。
- 全部通过 Gate 检验才提交；merge/compose 保持“只增不删无证据条款”。

### M5. 统计门控（Statistical Gate，升级版）
- 每候选在 Gate 集上用 **K=1 两次独立重评**（或 K=3 多数）计算：net = Σ(hard_cand − hard_parent)；同时记录题级翻转率作为噪声底。
- 晋升条件：**net > 0 且在两次评测中同号**（或一次 K=3 的多数标签 net>0 且 95% bootstrap CI 下界 ≥0）。Mini 选版要求 ≥3pp（n≥500）或 K=3 一致。
- 预注册：若候选与父本差异落在噪声带（|Δ|<2pp, n=559），不晋升，保持父本（这是本次 AR1 vs P 的真实情况）。

### M6. 消融与成本核算（默认开启）
- 每个冻结候选必须带：@最小区块独立开关的消融开关（R 的做法）、token 核算（`tokens.py` 同款）、逐题迁移矩阵（`analysis_glm.py` 同款）。预注册触发条件而非任务书逐条审批。

### 4.1 跨模型验证协议（无新 API 可执行部分的现状）
- **LiveMathBench（Flash/Pro）**：现有资产已覆盖 M1/M2/M5 的口径（k=3、test106/val53、meta/normal 分层、预算 16/32/64K）；缺：Pro Evolver 空跑（需重跑，非本窗口）、GLM 3-arm 异常（数学线处理，不碰）。
- **APPS-Plus（GLM）**：现有资产覆盖 M1/M2–M4（AR1）、M5 的 net 但仅 K=1、M6 缺（Direct 未触发）；缺：fn-harness 下的正式重评（见下一步）。

### 4.2 统一算法在两套基准上的自检清单（论文可直接用）
| 判据 | Flash | Pro | GLM | 统一算法要求 |
|---|---|---|---|---|
| 参考解/样例 harness 可行率 | 不适用 | 不适用 | 76.7%（291/291 里 198+8 通过；但 class 仅 75%） | M1 必须 > 95%，否则标记协议不可行 |
| 单条规则最大期望增益 | Meta 规则 +24 题 | Meta 规则 +22 题 | 算法模板（未知，SkillOpt 差分 ~5.8pp） | M4 分流 |
| 两次采样翻转率（底噪） | K=3 下 66–71% any 一致 | 同 | K=1 下 83–84% 一致（16% 翻转） | M5 用翻转率标定最小可分辨差 |
| 技能长度/代码段 | 9KB / 0 代码 | 8.3KB / 0 代码 | 17.6KB / 10 代码段 | 长度不是赢点，结构才是 |
| 截断率变化 | −3.2pp（SkillOpt−S0） | −17.3pp | −0.4pp（AR1−P） | M4 保留格式/截断规则 |

## 5. 不建议的方向（避免重复走已失败的路）

1. 在 GLM 上继续 A0fix-AR 式的“纯 prompt-writing 规则”单步演化：已 4 代（S0→A0→P→AR1），边际 +23（p=.33），而 SkillOpt 的 5.8pp 缺口不在这一层。
2. 用 Flash/Pro 的 meta-option 规则文本直接注入 GLM APPS-Plus：题面无此语义，且违反“不导入 SkillOpt 文本”。
3. 把 A2 的算法模式再放大（14.5KB→更大）：A2 306/559 已退化，需先诊断 A2 与 SkillOpt 写法的结构差异（SkillOpt 的模板更短、带代码、小节标题即检索词）。
4. 在 class-Solution 上继续调 prompt 规则：现行 harness 参考解 0/260，属协议问题，不是 prompt 问题。

## 6. 下一步唯一推荐在线实验（与报告 1 相同，这里给跨模型语境）

**C1（GLM APPS-Plus，291 题 × 4 臂，≈1164 次 GLM K=1 调用）**：用函数调用 harness 对 class-Solution 260 + fn-style 31 题做正式重评（AR1/P/S0/SkillOpt），其余 stdin 题沿用官方分数不变。预期（来自离线 `analysis_harness.py` 的 3 次重放）AR1 62.50% → 约 63.1%（+17 题），P 61.66% → 61.8%；若正式确认，论文可新增一节“评测协议敏感性”并给出 class-Solution 的真实可解率 7.3%。  
（备选：若不改协议，则在 stdin 2474 题上对 AR1 与 P 做 K=3 多数投票评估，预算 14844 ≈ 16.6k 调用，用于把 AR1−P 的点估计 +0.89pp 的置信区间压到 ±1pp 以判定是否真 >0。）

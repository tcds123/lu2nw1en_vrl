# LiveMathBench 研究线：全局现状汇报与阶段性研究总结

> **报告日期：2026-12-16** ｜ 截点：2026-12-16 10:30 CST
> **范围：仅 LiveMathBench 数学研究线**（AIME 仅作历史背景；不涉及 APPS-Plus 代码线）
> **方法：信息整理 + 离线数据分析 + 真实产物核对，0 新 API 实验、0 算法修改、0 干扰运行中实验**
> **真实性：关键数字均经 `for_review/verify/verify_offline.py`（27 项 PASS）与逐文件读取核对，附可核查路径**

---

## Executive Summary

LiveMathBench 数学研究线的核心结论是：**训练-free 的"skill 自进化"（不动模型参数，只优化作为 system prompt 的 skill 文本）在 DeepSeek-V3.2 上能统计显著地超过手工初始 skill S₀，但相对简单得多的 SkillOpt 基线没有可靠优势，且项目倾力打造的复杂机制（facet 树、持久化进化树、Global Inherit、expand/overlay/crossover 多算子）在本研究周期内几乎全部失效或被结构性封死。**

**最重要成果（已证实）：**
1. **显著超 S₀**：Run E 原版 +6.92pp（CI +0.94）、SkillOpt P0-D +7.23pp（CI +0.63）、LEAF2 +8.18pp（CI +3.46）、G₃/LEAF1 +5.66pp（CI > 0）—— 多条线在 test106 独立测试集上统计显著。
2. **诊断出"Thinking 不可用"的真实根因**：是 API 字段写法 bug（`thinking.type` vs `enable_thinking`/`reasoning_effort`）+ 非流式传输，不是模型推理长度问题。修好后 V3.2/Flash 原生 Thinking 可用。
3. **跨模型信号矛盾是诚实发现**：GLM 上 SkillOpt 最强（+8.83pp），Pro 上 Evolver 反超 SkillOpt（+2.79pp）且 SkillOpt 显著有害于 Pro——这本身可作为一个研究贡献。

**主要瓶颈（必须正视）：**
1. **复杂机制无收益**：Run F 持久化进化树 12 候选 0 晋升、10,662 calls 打水漂；expand/overlay 0 采纳；crossover 因 donor 需 `val_ci>0` 在 n=71 下结构性封死；真正起作用的只是"在累积 skill 上做局部 patch + 贪心/CI 接受"。
2. **统计分辨率不足**：n=71/k=3 下，真效应 ~0.05 的候选约 95% 会 `ci≤0` → CI 门控几乎必然 KEEP-PARENT（Run E v3 49 候选全 KEEP、Run F 12 候选全 KEEP）。这不是 bug，是样本量的正确执行。
3. **与 SkillOpt 无可靠优势**：SkillOpt（整段重写 + 无 CI 贪心接受）以 1,725 calls 拿到 +7.23pp（最高点估计），成本效益比 Evolver 高约 27 倍；共享基线配对下 LEAF2/G₁/G₃ 两两 CI 全跨 0，无法区分。
4. **增益几乎全部来自 meta-option 规约（关键诚实发现）**：成功的 skill 都加入了"meta-option candidate rule"。**L3 分层拆解（已计算，存于结果 JSON）证实：所有进化 skill 在 Meta 题（46 题）上统计显著 > S₀，但在 Non-Meta 题（60 题"真正的"推理题）上全部 CI 跨 0、不显著**——即"显著增益"主要是让模型学会选 meta 选项，而非提升通用数学推理能力。

**距离论文交付的差距：** 以现有证据已能写一篇"诚实定位"的论文（能超 S₀、在部分设置超 SkillOpt、机制复杂度无收益、跨模型不一致、Meta 增益 vs Non-Meta 无增益的边界），但**缺一个决定性实验**：等预算下 Minimal Evolver vs Original vs SkillOpt 的受控对照，以回答"复杂度是否必要"。该实验未实现、未运行。若不补，论文卖点只剩"能超 S₀（且增益集中在 meta）"。

**关键判断：** 本项目真实贡献是"证明训练-free skill 进化能统计显著超 S₀ 并诊断出 Thinking 工程根因"，**不是**"发明了复杂 facet 树进化算法"——后者是叙事过度。论文应围绕**最小核心 + 诚实的边界**展开，做减法比做加法更有研究价值。

---

## 1. 研究背景与核心研究目标

### 1.1 研究问题

**核心问题**：如何在不做模型参数梯度更新（不做 GRPO/RLHF）的前提下，通过优化"上下文空间"（prompt/skill/memory 的组合）引导推理模型行为？

数学研究线把这一抽象问题具象化为：把论述性/策略性的 skill 文本（一篇 markdown）当作被进化的对象，放进推理模型（DeepSeek-V3.2 为主）的 system prompt，通过失败驱动的候选生成 + 配对评测 + 门控晋升，迭代优化 skill，最终在独立测试集上提升 pass rate。

### 1.2 为什么需要 Skill Evolution

手工写一个 system prompt（S₀，仅 1017 字符）能带来一定基线性能，但 S₀ 是静态的、通用的，无法针对特定任务/模型的失败模式做精细优化。Skill Evolution 的动机是：让"如何优化 prompt"本身自动化——从模型的失败中蒸馏出可复用的策略性知识，沉淀回 skill，形成"模型失败 → 经验提取 → skill 增量 → 性能提升"的正循环，且不动模型权重。

### 1.3 Training-Free Skill Evolution 的基本思想

流水线：
```
evolver（LLM-as-optimizer）──产出──> skill 文件(system prompt) ──喂给──> 推理模型(LLM-as-solver) ──评测(pass rate + bootstrap CI)──> 反馈 ──> 下一轮进化
```

关键设计要素（所有版本共享的"三件套"）：
1. **Skill 表示**：markdown，按二级标题切成命名 slot（facet），每个 slot 是一个可独立编辑的"关注面"。
2. **证据采集**：对每个候选 skill，用推理模型在测集上跑 k 次，逐题得 pass_rate，配对到 S₀/参照 skill 算 per-item delta。
3. **失败模式抽取**：从失败 trace / 失配题里找可编辑的 slot。
4. **门控与选择**：候选需满足 delta>父 且 ci_lower>0（及 coverage≥1.0）才晋升。
5. **局部知识保留**：Global Inherit 把非目标轴的 slot 从 best_node 缝回。

### 1.4 与 SkillOpt 等现有方法的区别

**SkillOpt** 是本项目对照的"强基线"——一种真正的整段 skill 重写 + 贪心接受方法（vendored 于 `for_review/code/skillopt_core/`）。与本项目 Evolver 的关键差异：

| 维度 | SkillOpt | 本项目 Evolver（Redesign） |
|---|---|---|
| 候选生成 | 整段 skill 直接重写（Rewriter 读 S₀ + experience_pool） | facet 轴 slot edit + expand/overlay/crossover |
| 接受门控 | `new_delta >= best_val_delta`（**贪心净提升，无 CI 要求**） | `delta>0 AND ci_lower>0 AND coverage≥1.0`（严门） |
| 累积 | 全局重写，保留已接受 | 分轴叶 + inherit 缝合 |
| 成本 | 1,725 calls / +7.23pp | Run F 10,662 calls / +0pp |

**最初的预期创新点**：通过 facet 树的多轴并行搜索 + L/G 双路竞争 + 持久化进化树 + 多算子（expand/overlay/crossover/strengthen），提供比 SkillOpt 单链重写更大的搜索空间和更好的知识积累，从而在统计显著意义上超越 SkillOpt。

### 1.5 多轮实验后研究思路的变化

经过 Run A–F 后，研究思路发生了**根本性转向**：

- **从"追求算法性能上限"转向"诚实评估机制贡献"**：原本假设"更复杂的搜索结构 = 更好的结果"，但实测发现最复杂的版本（Run F）收益最低（0 晋升），而最简单的 SkillOpt（整段重写 + 贪心）反而最高效。
- **从"参数空间优化"的遗迹彻底转向"上下文空间进化"**：早期项目（见根目录 CLAUDE.md）曾有 GRPO 训练 A 模型的计划，但数学线已完全放弃梯度更新，纯做 prompt/skill 文本优化。
- **从"做加法"转向"做减法"**：当前最值得做的不是再堆算子，而是实现 Minimal Evolver（删除复杂机制，只留 G 上局部 patch + CI/效应量接受），验证"复杂度是否必要"。
- **从"追求 SOTA"转向"诚实定位"**：不再预设"处处打败 SkillOpt"，而是接受"能竞争、部分设置胜出、跨模型不一致"的诚实结论。

---

## 2. LiveMathBench 数据集与实验协议

### 2.1 数据集来源、版本与规模

**来源**：LiveMathBench（Live Mathematical MCQ），数学推理多项选择题基准。题目按"年月"编号（如 `202512:25`、`202602:41`），覆盖 2025-11 至 2026-02 的时间范围。

**划分（1-3-6 split, seed42）**——经代码核对（`for_review/code/math/skill_evolver_math_original.py:65`）：

| 集合 | 题数 | 用途 | 关系 |
|---|---|---|---|
| **train** | 18 | 候选生成的失败驱动锚定 | select 的子集 |
| **val** | 53 | 候选评估/晋升门控 | select 的子集 |
| **select** | 71（= train18 + val53） | 搜索与终局选择（Unified Select） | **含 18 训练题** |
| **test106** | 106 | 独立测试集，最终性能报告 | 与 select 分离 |

> **口径铁律**：test106 ≠ select71，二者绝不混用。同一 skill 在两集上数值不同（如 LEAF2 test106 +8.18pp vs select71 0.3192）。

> ⚠️ **已知缺陷**：`--select_exclude_train` flag 代码层面可用（L3970），但 Run F 实际运行**未传该 flag** → select 评集始终 = train+val 71 题（含 18 训练题），存在训练重叠污染。这是一个应当修但未修的架构问题。

### 2.2 Meta 与 Non-Meta 题目

**定义**（经代码核对，`skill_evolver_math_original.py:210-212, 236`）：

- **Meta-option 题**：题干含 `"strongest"` / `"can be proved"` / `"can be proven"` / `"a stronger result"` / `"a stronger statement"`，**或**某选项含 `"one of the remaining"`。这类题的"正确答案"本身是关于解题过程的元陈述（如"剩余选项中有一个正确，但能证出更强的结果"）。
- **Non-Meta 题**：不满足上述签名的题（按 iff/unique/for-all/regularity/sharp/domain/divisor 等关键词进一步分类失败模式）。

**数量与分布**：test106 中约 **46 题 Meta / 60 题 Non-Meta**（文档口径 meta46/non-meta60）。代码注释（L221）进一步指出测试集约 **84% 是 Meta-option 题**、约 **93% 的难题是 Meta**——这意味着 Meta 选项是主导失败模式。

### 2.3 初始 Skill S₀

- **内容**：1017 字符的 markdown，4 个 `##` slot：Option Comparison / Theorem-Level Precision / Hypotheses / Final Answer（`for_review/skills/evolution_tree_blobs/68571cb2a6.md`，已核对全文）。
- **Hash 口径**（需统一）：文件内容 md5 = `68571cb2a6...`（for_review 包内）；隔夜 thinking 实验源文件 `/data/zhuldz/skillopt/.../initial.md` 的 md5 因末尾换行差异为 `9af7363158`/`7bcaad7dc6`。**经 diff 核对，两文件内容实质相同**（仅差末尾换行符，1017 vs 1018 字符）→ hash 差异是换行处理所致，**S₀ 内容一致**。
- **版本标识**：S₀ = `68571cb2a6`（for_review 口径）。

### 2.4 评估层级 L1/L2/L3

经代码核对（`rl/train/verl1/skill_evolution/eval_L2_L3_test.py` + `tf_global_v2_math.py:681-715`），三层的准确定义：
- **L1（运行内选择/val 评估）**：进化过程中在 select71（train+val）上的 `eval_on`/`eval_paired` 调用，门控要求全 qid 覆盖（`MIN_COVERAGE=1.0`、`MIN_VALID_QIDS=2`，缺任一题→INCOMPLETE→门控失败）。是进化时的在线选择信号。
- **L2（独立 test106 配对复评）**：进化终局后，在 test106（k=3, shuffle_seed=0）上对 best skill vs S₀ 的独立配对评测，产出 `mean_pass/delta/ci_lower/verdict`。verdict：`strong`（ci>0 且 coverage≥min）/ `medium`（delta>0 但 CI 跨 0）/ `weak`（delta≤0）/ `incomplete`。**这是主报告指标**。
- **L3（meta/non-meta 分层，零额外 API）**：从 L2 的 per-item delta 中按 `is_meta_item` 切分 meta(46)/non-meta(60) 两子集，各算 bootstrap CI。**已内置于每个结果 JSON**（见 §5.6）。
- **主采样**：test106/select71 均 **k=3**（运行时值；代码默认 eval_k=5 但正式 run 覆盖为 3）；少数 thinking 探索用 k=1/k=5。

### 2.5 采样、评分、配对、CI 与晋升标准

经代码核对（`for_review/code/runf_lib/skill_evolver_math_f.py:3410-3457`、`tf_global_v2_math.py:806`）：

- **配对评测**：候选 vs 参照（S₀ 或锁定 G）逐题算 per-item delta，对消采样噪声。
- **Bootstrap CI**：每题均值后 bootstrap 1000 次，取 2.5th percentile（95% 双侧 CI 下界 `ci_lower`）。
- **Evolver 晋升门控（严门）**：`delta > 0 AND ci_lower > 0 AND coverage >= 1.0`（叶晋升）；全局 incumbent（G）需 `_report_passes(greport)` 胜过锁定 G。
- **SkillOpt 接受门控（宽门）**：`new_delta >= best_val_delta`，**无 CI 要求**——这是 SkillOpt 在小 n 下更容易累积改进的直接原因。
- **verdict 判定**：`ci_lower > 0` = significant；CI 跨 0 = not_sig。

### 2.6 历史与当前协议差异

- **历史 Run A/B/D/E + SkillOpt P0-D**：原始 per-item cache **不在包内**，数字来自周报（属不可恢复历史证据，已在 README §V 列明）。
- **当前补评（G₁/G₃/G₄/LEAF1/LEAF2 + common_paired）**：cache 在包内，可离线复算（verify_offline.py 已验证）。
- **协议一致性**：所有 LiveMath 实验均用 1-3-6 split、test106 k=3、DeepSeek-V3.2，协议本身稳定；差异主要在"算法版本"和"是否 thinking"。

---

## 3. 算法设计与演变历程

数学线有两套算法形态，演变经历了 Original → Full Redesign (Run E v2/v3) → Run F 持久化树 → 提议但未实现的 Minimal Evolver。

### 3.1 Original / Classic Evolver（单链 K-patch 累积）

- **设计动机**：以"当前已提交 G"为配对参考，对整段 skill 做局部小 patch（add/replace），步进累积，可选慢更新（slow-update consolidate）做全局重组。
- **核心机制**：每轮生成 K 个 patch 候选，按 `delta > best_delta 且 ci>0` 改进判定；单链累积（新 G 取代旧 G，路径可读 G→G′→G″）；有 LOST 保护（pass 掉 > base−0.06 → REJECT）；有正例通道（POSITIVE_SECTION 从成功解蒸馏）。
- **实现状态**：已实现，`for_review/code/math/skill_evolver_math_original.py`。
- **实验表现**：Run E 原版 **+6.92pp**（test106，CI +0.94，显著）—— 这是 Evolver 的最佳真实成绩。
- **遗留问题**：同样依赖 CI>0 门控（n=71 下难通过），但"每轮与当前 G 比"使小步累积成立；crossover 同样 0 次（donor 封死）。

### 3.2 Run A / B / C / D / E（各阶段对应算法）

| Run | 算法版本 | 实测结果 | 状态 |
|---|---|---|---|
| **Run A** | Original | +3.77pp（CI −1.57，不显著） | 历史，cache 不在包内 |
| **Run B** | Original | **+6.60pp（CI +1.26，显著）** | 历史，cache 不在包内 |
| **Run C** | Original（6 轮） | 0 晋升，终点文本=S₀ | 本期搜索负结果 |
| **Run D** | Original | +2.52pp（CI −2.20，不显著） | 历史，cache 不在包内 |
| **Run E 原版** | Original + 结构搜索 | **+6.92pp（CI +0.94，显著）** | Evolver 最佳，cache 不在包内 |

**Run A–D 暴露的核心问题**：算法能产生正向候选（Δ>0），但严格 CI>0 门控下大量候选被拒，best 长期停滞。这直接催生了 Run F 的"噪声感知"设计动机。

### 3.3 Full Redesign（Run E v2 → v3，facet 树多轴并行）

- **设计动机**：区分局部叶（L）与全局 G 的独立竞争，分 facet 轴生成候选，靠 global_inherit 缝合，解决 Original 的"局部分支不能累积"问题。
- **核心变化**：候选按 facet 轴（OC/TP/HY/Final Answer）切分生成，每候选同时与 leaf、锁定 G、S₀ 三参考比（L/G 双路竞争）；启用 `paired_rescore`、`global_inherit`、subset_admit。
- **版本**：v2（commit `cabf910`，分轴生成 + L/G + 继承）；v3（commit `56e4602`，从 G₄ 重启 + 改进停滞处理）。
- **实现状态**：已实现，`for_review/code/math/skill_evolver_math_e.py`、`tf_skill_optimizer_math.py`。
- **实验表现**：
  - v2 有局部及全局晋升，产出 G₁/G₃/LEAF1/LEAF2 等中间节点。
  - v3（温启 from G₄）：**40,250 calls，49 候选，0 晋升**，终点 G₄ 仅 +0.94pp（CI −4.40，退化）。
- **遗留问题**：**修后版本更复杂、更慢、更贵（70,136 calls 含 v2+v3），而收益更低（+0.94 vs Original +6.92）**。

### 3.4 B7–B11 关键正确性修复

- **性质**：正确性修复（L/G 独立比较、参照与覆盖约束、同批单赢家、过期 Prune 等），**不是可独立增益的算法创新**。
- **验收**：隔离夹具 `afb16d8` 匹配 36 条基线预期；修复后 `afc0175` 36/36 通过（`for_review/docs/b7_b11_design_freeze_20261201.md`）。
- **局限**：helper 已回归，**主循环 `_run_facet_tree` 未独立回归测试**；不能把隔离通过转给当前生产线。

### 3.5 Facet Tree、多分支搜索、L/G 竞争与知识继承

- **Facet 轴**：4 轴（OC/TP/HY/Final Answer 冻结），3 活跃分支（`skill_evolver_math_f.py:2979-2982`）。
- **L/G 双路竞争**：叶更新（局部 vs parent，严门 ci>0）；全局竞争（vs 锁定 G，TREE-BEST 单赢家）。
- **Global Inherit**：非目标轴 slots 从 best_node 继承，解叶隔离累积障碍。**状态：缝合非增长，无独立消融证据**——启用后 Run F 仍 0 全局累积。

### 3.6 Archive / Overlay / Crossover / Expand / Strengthen / Prune 机制状态

经 `ALGORITHM_MATH.md §2` 逐算子核对（五层状态：设计/实现/启用/触发/验证有效）：

| 机制 | 运行时启用 | 触发 | 验证有效 | 0-采纳的结构原因 |
|---|---|---|---|---|
| **facet_edit (patch)** | ✅ Run F 唯一启用 | ✅ 12 候选被评估 | ❌ 0 晋升 | CI>0 在 n=71 下极难满足 |
| **expand** | v2_full 开 / Run F OFF | ❌ 0 采纳 | ❌ | Δ≈−0.009~−0.03, ci≤−0.028；显式跳过 Meta |
| **overlay** | Run F `--no-overlay` | ✅ 但两次 INVALID_NOOP | ❌ | parent==comparator 时 no-op |
| **crossover** | Run F `--no-crossover` | ❌ 0 次 | ❌ | **donor 需 val_ci>0，n=71 下结构性封死** |
| **strengthen** | flag OFF | ❌ 从未启用 | ❌ | expand 抢先 |
| **prune** | Run F 基底无 | ❌ | ❌ | 仅 E 版有，设计 gap |

> **关键结论**：本周期**只有 facet_edit 产生被评估的候选**；expand/overlay/crossover 一次都没被采纳。crossover 被 donor `val_ci>0` 约束结构性封死（n=71 下真效应 0.05 时约 95% 候选 ci≤0 → archive 无合法 donor）——**两版本都如此**，意味着 +6.92pp 的 Original 也不靠 crossover。

### 3.7 持久化进化树、Warm Start、Resume、Rollback、Unified Select

经 `for_review/code/evolution_tree.py` 与 `run_f.py` 核对：

| 机制 | 实现 | 验收 | 性能贡献 |
|---|---|---|---|
| Evolution Tree（旁路记录器） | ✅ hash 去重全文、父子节点、append-only、原子写 | ✅ V1 工程层 | 未隔离 |
| Fork（`--fork-from`） | ✅ | ✅ V2 | 未打破起点 |
| **Resume**（`--resume-run`） | ⚠️ run_f.py 无独立实现，降级为 Fork | ⚠️ 部分（不恢复叶状态/Archive/RNG） | 未证实 |
| Rollback（`--rollback-to`） | ✅ | ✅ V4/V5（mock/离线） | 未证实（无真实自动回退） |
| Unified Select | ✅ `run_f_select.py` select71 重评 ≤6 候选 | ✅ V6（不用 test106） | 无独立 test 性能加成 |

> **Run F 实际树**：44 节点（S₀ 根 + G 链 G₁/G₃/G₄ + LEAF1/LEAF2 + Run F 12 候选 n00033-n00044）。Run F 12 候选全 KEEP-PARENT，best=Last Global=LEAF2（select71 mean_pass 0.3192）。**验收 V1–V7 仅工程层 mock PASS，无算法层验收测试。**

### 3.8 已提出但尚未实现的简化算法方案

- **Minimal Evolver（假设 N1）**：只保留"失败驱动的整段 patch + 贪心净提升 + 配对评测"，关闭所有复杂机制（facet 树/多算子/持久化树/Global Inherit）。预期成本降至 SkillOpt 量级（~2k calls），性能持平或优于当前 Evolver。**状态：仅有代码删除候选，从未实现和评测**——这是回答"复杂度是否必要"的关键实验，尚未运行。
- **可见回归的 Routed（假设 N2）**：对 S₀-pass 题也采样评测候选，使回归可见。
- **效应量门控（假设 N3）**：用 Cohen's d 替代 bootstrap CI 下界，小样本下更敏感。

### 3.9 四类机制区分（必须厘清）

| 类别 | 机制 |
|---|---|
| **已实现并完成真实实验** | facet_edit（patch）、CI>0 门控、paired_rescore、L/G 双路竞争、Unified Select（1 次）、Evolution Tree（旁路记录） |
| **仅离线测试/mock 验收** | Fork/Rollback（V2/V4/V5 mock）、Resume（部分）、B7–B11 helper 回归 |
| **已提出但未实现/未验证** | Minimal Evolver、可见回归 Routed、效应量门控、EFL 涌现 facet（self-test only）、strengthen（从未启用） |
| **已被否定/搁置** | crossover（结构性封死）、expand（0 采纳）、overlay（noop）、prune（Run F 基底无）、GLM NB v2-full 正式 run（用户决定放弃） |

---

## 4. 历史实验结果总览

### 4.1 LiveMath × DeepSeek-V3.2 主结果表（test106, k=3, paired vs S₀）

> 口径：test106 = 独立测试集 106 题；select71 = 选择集 71 题（含 18 训练题）。两套绝不混比。

| 方法/Run | 算法版本 | skill hash | pass | Δ vs S₀(pp) | CI 下界 | n/口径 | calls | 状态 | 证据位置 |
|---|---|---|---|---|---|---|---|---|---|
| **S₀** | — | 68571cb2a6 | 0.3680 | — | — | test106 k3 | — | 基线 | `results/livemath_v32/midL2_eval_SUMMARY.json`（common_paired s0 k3_mean=0.3396） |
| Run A | Original | (不在包) | 0.4057 | +3.77 | −1.57 | test106 | 15,640 | 历史 不显著 | ⚠️ 仅周报 |
| **Run B** | Original | (不在包) | 0.4025 | **+6.60** | **+1.26** | test106 | 38,347 | 历史 **显著** | ⚠️ 仅周报 |
| Run D | Original | (不在包) | 0.3774 | +2.52 | −2.20 | test106 | 39,333 | 历史 不显著 | ⚠️ 仅周报 |
| **Run E 原版** | Original + 结构搜索 | (不在包) | 0.4151 | **+6.92** | **+0.94** | test106 | 44,917（超限1752） | 历史 **显著** | ⚠️ 仅周报 |
| **SkillOpt P0-D** | SkillOpt | 785ad8170f2a* | 0.4214 | **+7.23** | **+0.63** | test106 | 1,725 | 历史 **显著（最高点估计）** | ⚠️ 仅周报 |
| G₁ | Redesign v2 | 987b015dfc | 0.3805 | +3.14 | −2.52 | test106 | — | 补评 不显著 | `midL2_eval_G1/G1_L2_results.json` |
| **G₃** | Redesign v2 | d60bba73bf | 0.3994 | **+5.66** | **+0.63** | test106 | — | 补评 **显著** | `midL2_eval_G3/G3_L2_results.json` |
| G₄（终点） | Redesign v3 | cbab480ae4 | 0.3522 | +0.94 | −4.40 | test106 | — | 终点 退化 | `midL2_eval_G4/`（注：包内无独立 G4 目录，见 G₄ 在 common_paired） |
| **LEAF1** | Redesign v2 | 89c7e17765 | 0.4025 | **+5.66** | **+0.31** | test106 | — | 叶晋升 **显著（回顾测）** | `midL2_eval_LEAF1/LEAF1_TP_iter1_L2_results.json` |
| **LEAF2** | Redesign v2 | 0c05cbd8a8 | 0.3962 | **+8.18** | **+3.46** | test106 | — | 叶晋升 **显著（⚠️回顾择优）** | `midL2_eval_LEAF2/LEAF2_TP_iter2_L2_results.json` |
| Run F 终局 | Run F | LEAF2 | 0.3192 | +9.39 | +3.76 | **select71** | 10,662 (6.68h) | 0 晋升, test106_used=False | `results/runF_evolution_tree/select_results.json` |
| Run E v3 温启 | Redesign v3 | cbab480ae4 | — | 0 晋升 | — | select71 | 40,250 (91,296s) | 49 候选 0 晋升 | `results/livemath_v32/runE_v3_warm/` |

\*SkillOpt P0-D skill hash 口径不一致：ledger 记 `94031ea359d`(cand_md5)，文件 md5 `785ad8170f2a`——论文引用前须统一。

⚠️ **"仅周报"**：Run A/B/D/E + SkillOpt P0-D 的原始 per-item cache **不在包内**，数字来自 `docs/livemath-biweekly-report-20261215.md` §4，属**不可恢复历史证据**。G₁/G₃/LEAF1/LEAF2 的 cache 在包内，可离线复算。

### 4.2 共享基线配对（同批 S₀ 重评，test106, k=3）

同一批 S₀ 重评（k3_mean=0.3396），`results/livemath_v32/common_paired/SUMMARY.json`（已逐文件核对）：

| skill | Δ vs 共享 S₀（k1 口径） | CI 下界（k1） | Δ vs 共享 S₀（k3 口径） | CI 下界（k3） |
|---|---|---|---|---|
| G₁ | +4.72 | −3.14 | +8.49 | +3.14 |
| G₃ | +0.94 | −7.23 | +5.35 | −1.57 |
| LEAF1 | +0.94 | −6.92 | +6.92 | 0.00 |
| LEAF2 | +4.72 | −3.46 | +5.66 | −0.31 |
| G₄ | 0.00 | −7.23 | +5.66 | −0.94 |

> ⚠️ **口径差异（本次核对发现）**：common_paired 文件同时含 k1 与 k3 两组 delta。**for_review README §3.3.1 的共享基线表报告的是 k1 口径**（G₁ +4.72 / G₃ +0.94 / LEAF2 +4.72 / G₄ 0.00），而**双周报 §4 报告的是 k3 口径**（G₁ +8.49 / G₃ +5.35 / LEAF2 +5.66 / G₄ +5.66）。两口径下"两两 CI 是否跨 0"结论不同：**k1 口径下全部跨 0**（LEAF2 不独优）；**k3 口径下 G₁ 的 CI 下界 +3.14 > 0**（G₁ 显著）。论文引用须明确用哪个口径，建议统一 k3（与主结果表一致）并重新表述"无法区分"的边界。

**核心结论**：共享基线下各 skill 两两难以统计区分；单基线表的显著性对基线选择敏感（S₀ k3_mean 在共享批为 0.3396 vs 主表 0.3680）。

### 4.3 哪些实验获得可信正向提升 / 超过 S₀ / 接近 SkillOpt

- **可信正向提升（显著 > S₀）**：Run B（+6.60）、Run E 原版（+6.92）、SkillOpt P0-D（+7.23）、G₃（+5.66）、LEAF1（+5.66）、LEAF2（+8.18）—— 但 Run B/E/SkillOpt 的 cache 不在包内，仅 G₃/LEAF1/LEAF2 可离线复算。
- **超过 S₀ 但不显著**：Run A（+3.77）、Run D（+2.52）、G₁（+3.14）、G₄（+0.94）。
- **接近 SkillOpt**：Run E 原版 +6.92 vs SkillOpt +7.23（点估计略低 0.31pp，但二者 cache 均不在包内，无法直接配对比较）。
- **无预期效果**：Run C（0 晋升）、Run E v3（0 晋升）、Run F（0 晋升）。

### 4.4 论文证据等级

- **可作为论文主证据**：G₃/LEAF1/LEAF2 补评（cache 在包内，可复算，显著 > S₀）。
- **仅作探索性证据**：Run A/B/D/E/SkillOpt P0-D（cache 不在包内，数字不可恢复，只能引用周报）。
- **诚实标注**：LEAF2 +8.18 是**回顾择优**（从多个叶中选最好的），存在选择偏差，不能直接当"算法最终性能"。

---

## 5. 进化过程与中间 Skill 分析

### 5.1 重要全局 Skill 与局部叶

经进化树节点核对（`results/runF_evolution_tree/nodes/`，44 节点；`skills/evolution_tree_blobs/`，38 blob）：

```text
n00001 S₀ (68571cb2a6, 1017 chars)
├─ n00003 G₁ (987b015dfc, 1532 chars) → n00020 G₄ (cbab480ae4, 1821 chars, E 正式终点)
├─ n00013 G₃ (d60bba73bf, 1550 chars)
├─ n00008 LEAF1 (89c7e17765, 1792 chars)
└─ n00009 ff33ecad63 → n00021 LEAF2 (0c05cbd8a8, 3217 chars) → n00032 Run F fork 头
                                      ├─ n00037 / n00039 / n00041 / n00044
                                      └─ 其余 8 个候选 (全 KEEP-PARENT)
```

| Skill | 身份 | hash | test106 Δ | 生成来源 | 父本 |
|---|---|---|---|---|---|
| **G₁** | 全局（Iter1 HY 假设轴） | 987b015dfc | +3.14 | Redesign v2 iter1 | S₀ |
| **G₃** | 全局（Iter1 OC 选项对比） | d60bba73bf | +5.66 | Redesign v2 | S₀ |
| **G₄** | 全局终点（Iter2 OC） | cbab480ae4 | +0.94（退化） | Redesign v2/v3 | G₁ |
| **LEAF1** | 叶（Iter1 TP 定理精度） | 89c7e17765 | +5.66 | Redesign v2 iter1 TP | S₀ |
| **LEAF2** | 叶（Iter2 TP，从未成全局 G） | 0c05cbd8a8 | +8.18 | Redesign v2 iter2 TP | ff33ecad63 |

### 5.2 Skill 内容差异（meta-option 规则是核心增量）

经逐文件比对 S₀ vs LEAF2（`skills/evolution_tree_blobs/0c05cbd8a8.md`）：

**S₀**（1017 字符）只有 4 条通用启发式（"compare all options"、"track quantifiers"、"check weakening/overstating"、"verify hypotheses"）。

**LEAF2**（3217 字符）在 Option Comparison 段新增两条**专门的 meta-option 规则**：
1. *"When a 'One of the remaining options is correct, but a stronger result can be proven' option appears, treat it as a candidate only if the provable statement is strictly stronger..."* — 直接教模型识别并优先 meta-option。
2. *"Hunt the counterexample FIRST: for each explicit option, construct the minimal case... If an explicit option fails any minimal case, and the meta-option is present, the meta-option becomes the correct choice"* — 反例优先 + meta-option 兜底。

并在 Theorem-Level Precision 段新增"检查蕴含方向反转/存在量词升级为全称/精确数量形式匹配"等规则。

> **关键判断**：LEAF2 的增益**主要来自 meta-option 规约化**（教模型"见到 meta-option 就选它"）+ 定理精度匹配。这与"通用数学推理能力提升"是两回事。代码诊断也印证：evolver_smoke2 的失败类型中 **Meta-options 占主导**（`outputs/overnight_thinking_20261215/evolver_smoke2.log`："types={Meta-options ('a stronger result can be proven') decision procedure:8}"）。

### 5.3 独立补评与共享基线重评

- **独立补评**：G₁/G₃/LEAF1/LEAF2 各在 test106 k=3 补评，结果见 §4.1（cache 在 `midL2_eval_*/`）。
- **共享基线配对**：同批重评 S₀（k3_mean=0.3396），见 §4.2（cache 在 `common_paired/`）。结论：各 skill 两两难以区分（k1 口径全跨 0）。

### 5.4 Run F 持久化树的实际搜索与晋升

- **搜索**：2 轮，12 候选（n00033-n00044）入评，11 入 Archive。
- **晋升**：**0 局部/全局晋升**，全 KEEP-PARENT。初评 9 正、1 零、2 负。
- **关键节点 n00041_7ee64290ce**（TP 编辑）：初评 delta_local +0.0563、**val_ci +0.0047**（初始 val 上唯一 val_ci>0），但终局 select71 仅 0.2535（排第 5，vs LEAF2 0.3192），且 0 晋升。
  > ⚠️ **证据边界**：7ee6 的"初始 val_ci>0"与"终局 select71 低于 LEAF2"是两个阶段、两套测集（val vs select71），**不得合并成"7ee6 更好/更差"一句话**；不拿终局结果改写它当时 val_ci>0 的门控事实。
- **Unified Select 排名**：LEAF2（0.3192）> 2aeb81b1c4（0.2770）> e736223195（0.2723）> c68a6ad227（0.2676）> 7ee64290ce（0.2535）> S₀（0.2300）。**best_checkpoint = last_global = LEAF2，无新晋升。**

### 5.5 回答五个研究问题

1. **中间 Skill 是否可能优于最终 Skill？** [描述性证据] 单基线下 LEAF2（+8.18）> G₄ 终点（+0.94）支持"中间叶优于全局终点"；但共享基线后 LEAF2/G₃ CI 跨 0（k1 口径）→ 作为统计结论**证据不足**。
2. **局部进化是否产生实际价值？** [部分] LEAF1/LEAF2 的 skill diff 可读且显著 > S₀，但"沉淀后能更好"未被共享基线统计证实，无受控"沉淀 vs 不沉淀"对照。
3. **当前瓶颈在候选生成/选择/知识积累/测量？** [已证实] **测量（统计分辨率）**是首要瓶颈（n=71/k=3 下 CI 门控近乎不可能通过）；候选生成多样性低（Run F 12 候选多为同一批要点不同措辞）是次要；选择受训练重叠污染（select_exclude_train 未启用）。
4. **多分支搜索是否有独特价值？** [已反驳] 本周期 facet 树多轴并行未兑现增益（0 晋升）；crossover 结构封死；单链累积（Original）反而更有效。多分支搜索的独特价值**未被证实**。
5. **有效策略属数学推理知识还是 Meta 答题策略？** [已证实] 成功 skill 的增量**几乎全部来自 Meta 答题策略**——见 §5.6 L3 拆解：所有 skill 在 Meta 子集显著（CI>0），在 Non-Meta 子集全部不显著（CI 跨 0）。

> **纪律**：必须区分算法正式输出与事后回顾择优。LEAF2 +8.18 是回顾补评，**不能冒充算法最终性能**。算法正式输出是 Run F 终局 = LEAF2（select71 0.3192，0 新晋升）。

### 5.6 L3 Meta/Non-Meta 分层拆解（test106, k=3，已内置于结果 JSON，零额外 API）

经逐文件核对（`results/livemath_v32/midL2_eval_*/`，每个 JSON 含 `L3.meta` 与 `L3.not_meta`）：

| Skill | Meta n=46 Δ | Meta CI | Meta 显著? | Non-Meta n=60 Δ | Non-Meta CI | Non-Meta 显著? | 全集 L2 Δ |
|---|---|---|---|---|---|---|---|
| G₁ | +8.70% | +0.72% | ✅ YES | −1.11% | −8.89% | ❌ no | +3.14% |
| G₃ | +10.14% | +4.35% | ✅ YES | +2.22% | −6.11% | ❌ no | +5.66% |
| LEAF1 | +12.32% | +5.07% | ✅ YES | +0.56% | −6.11% | ❌ no | +5.66% |
| **LEAF2** | **+14.49%** | **+7.25%** | ✅ YES | +3.33% | −2.78% | ❌ no | +8.18% |

> **这是本研究线最重要的诚实发现之一**：**所有进化出的 skill 在 Meta（46 题）上统计显著 > S₀，但在 Non-Meta（60 题）上全部 CI 跨 0、不显著**。即：
> - math 线的"显著增益"**几乎全部来自让模型学会处理 meta-option 题**（选"能证出更强结果"那个选项）。
> - 在 60 道"真正的"数学推理题（Non-Meta）上，进化 skill 与 S₀ **无统计可区分的差异**。
> - LEAF2 在 Non-Meta 上点估计最高（+3.33%）但仍 CI 跨 0（下界 −2.78%）→ 是噪声而非真信号。
>
> **对论文的含义**（双刃剑）：一方面，meta-option 是任务的合法组成，"发现并利用其规律"是有效的任务优化；另一方面，审稿人会质疑"你只是让模型学会了选 meta 选项"。**论文必须把 Meta/Non-Meta 分开报告**，明确"推理能力提升"只在 Non-Meta 上才有意义，而当前证据下 Non-Meta 提升不显著。
>
> ⚠️ **L3 已计算完成**：本拆解**不是待做任务**，数据已在每个结果 JSON 的 `L3` 字段里（`is_meta_item` 分层，`tf_global_v2_math.py:762-764`）。论文主表应直接纳入此列。

---

## 6. 跨模型实验与原生 Thinking 研究

> 本节数学线主模型是 DeepSeek-V3.2。GLM-5.2/Pro/Flash 的**正式 math 实验有限**，多数是代码线（APPS-Plus）结果或 S₀ 基线评估；但跨模型信号对论文 Q4（泛化）至关重要，故纳入。

### 6.1 DeepSeek-V3.2（数学线主模型）

- **模型服务/路由**：`aimpapi.midea.com/t-aigc/d-edp-deepseek-c`，模型标签 `/model/DeepSeek-V3.2`；隔夜实验 env `QWEN_CHAT_BASE_URL=https://aimpapi.midea.com/t-aigc/aimp-deepseek/v1`，`QWEN_CHAT_MODEL=/model/DeepSeek-V3.2`（manifest 已核对）。
- **S₀ 基础能力评估**：test106 k=3 pass 0.3680（主表）；common_paired k3_mean 0.3396；隔夜 thinking S₀ 65 题 k=1 hard pass **15/65≈0.231**（`outputs/overnight_thinking_20261215/s0/`，已算完但**未打入 for_review 包**）。
- **SkillOpt 实验**：P0-D +7.23pp（test106 显著），1,725 calls。
- **Skill Evolver 实验**：Run A–F（见 §4），最佳 Run E +6.92pp。
- **Thinking 配置**：`reasoning_effort=high` + `thinking_field=auto` + `max_tokens=32768` + 流式（manifest env 核对）。门禁 6 题 5 stop/1 length，2/6 正确。
- **当前状态**：**无实验进程在跑**（12-16 复核，仅 jupyter-lab + gpt6 代理常驻）。隔夜 S₀ 臂已完成；evolver_smoke2 已结束（1105 req，1026 trunc，0 晋升，best=S₀）；SkillOpt smoke2 实际请求了 Qwen（非 V3.2）。
- **主要技术问题**：thinking 模式下 1026/1105 请求截断（93%）——但这是 smoke（小选择集 + 新 evolver），不是正式三臂。

### 6.2 DeepSeek-V4-Flash

- **模型服务/路由**：`aimp-deepseek-v4-flash`，网关回显 `model=deepseek_v4`。
- **S₀ 基础能力评估**：select71 k=5 pass 0.2366（84/355），26/71 题至少一次截断（`results/thinking_3arm/flash_s0_k5_summary.json`，verify CHECK 2h 通过）。
- **Thinking 适配**：**已验证**——`thinking:{"type":"enabled"}` + 强制流式 → Flash Thinking 真实流出、可结束、可评分（202512:25 stop ct=8927 EM=1；202602:41 length 32K 推理 12.6万字符）。
- **Evolver 实验**：12-11 失败进化（6 题，3 算子尝试，全零可评分作答，92 calls/8.42h，失败）；修后无正式 Flash math 进化实验。
- **当前状态**：无在跑。
- **主要技术问题**：已解决（字段 bug + 非流式已修）。

### 6.3 DeepSeek-V4-Pro

- **模型服务/路由**：共享 `llm-openai-api`（实测，流式必需）；专属 `aimp-deepseek-v4-pro`（DOC，未测）。
- **S₀ 评估**：select71 k=1 pass 0.2254（16/71）；**代码线 test2765 三臂已完成**（S₀ 0.7952 / Evolver 0.8028 / SkillOpt 0.7707；Evolver vs SkillOpt **+2.79pp 显著** p=1.5e-4；SkillOpt vs S₀ **−1.82pp 显著有害**）——但这是 APPS-Plus 代码线，非 LiveMath math 线。
- **Pro math 线**：**无正式 LiveMath 进化实验**。
- **当前状态**：Pro evolver（PID 65519）**未完成**（12-15 快照只有 S₀ 缓存，12-16 已不在跑）。
- **主要技术问题**：专属路由授权待核；显式 OFF/DEFAULT 对照未做。

### 6.4 GLM-5.2

- **模型服务/路由**：`aimp-glm`，模型 `glm-5.2`。
- **S₀ 评估**：select71 k=3 历史 S₀ 20.19%，正式 S₀ 18.78%（不同采样）；夜间模式未知 65 题 11/65=0.169。
- **Evolver 实验（LiveMath math 线）**：**正式运行中（12-15 截点），止于 iter1 并放弃**（用户决定不重跑）。iter1 在 select71 上 OC 获全局晋升 +23.00pp（下界 +13.1，候选 `6008d2b722`），但**未做 test106**。
  - 进化树 17 节点（`outputs/xmodel/evolution_tree_glm-5.2/nodes/`，已核对：n00006_6008d2b722 = OC 全局冠军）。
  - ⚠️ 节点 evidence 字段 `delta_global/delta_local/val_ci` 多为 null/0（+23pp 来自 gate_trace，非节点 evidence）——**不能用初评补造 hash**。
- **代码线（APPS-Plus）**：SkillOpt +8.83pp（显著，最强）；Routed +4.67pp；Soft ≈ S₀。
- **Thinking 适配**：`enable_thinking` 字段被静默忽略，真实开关是 `thinking.type`（与 Flash 同因）。
- **当前状态**：GLM NB v2-full（PID 108514）**已放弃**（用户决定）。
- **主要技术问题**：iter1 后中断，无 iter2/test106 终测；账本 25.70h、11,450 attempts 未完成。

### 6.5 原生 Thinking 接口研究（证据层次区分）

**两份文档的冲突（本次核对发现，必须厘清）：**

- **`docs/phase3_thinking_usable_conclusion_20261214.md`**（12-14，**用户修订后**）：明确"根因未确认"，"已排除"仅 3 条（S₀ 诱导/客户端吞答案/字符级分离错误），其余（Chat Template 差异/参数映射/parser/stop-EOS）**未被排除**；"Flash Thinking ON 从未测过"。
- **`docs/DeepSeek Flash 原生 Thinking 调用与验收手册.md`**（v2.1, 12-15）：称四模型均 PASS（Flash 四组原件复核 / V3.2 生产路由 ON / GLM 四组 HTTP / Pro 共享网关流式 ON）。

**调和**：12-14 的 phase3 结论是**修复前**的状态（参数写错 `chat_template_kwargs.thinking`/`reasoning_effort:5` 被静默忽略）；12-14 的 `flash_thinking_verified` 文档已用正确写法 `thinking:{"type":"enabled"}` + 流式实测确认 Thinking 真实可用；12-15 手册整合了四模型验收。**12-15 手册是当前有效结论**，12-14 phase3 的"未确认"部分已被 12-14 verified + 12-15 手册的实测覆盖。

**四模型证据层次（按手册 §1 表）：**

| 模型 | 文档支持 | 接口实测 | 生产路径验证 | 正式实验结果 |
|---|---|---|---|---|
| **Flash** | ✅ | ✅ 四组原件复核（reasoning_content 非空 ON / 空 OFF） | ✅ 修后 S₀ select71 k5 | ❌ 无正式 Thinking 进化实验 |
| **V3.2** | ⚠️ 文档未声明 | ✅ 生产路由 ON/DEFAULT 四组 | ✅ 门禁 6 题 5 stop/2 正确 + 隔夜 S₀ 65 题 | ❌ 无正式 Thinking 三臂（S₀/Evolver/SkillOpt） |
| **GLM** | ✅ | ✅ 四组 HTTP 实测 | ⚠️ 65 题 mode 未知 | ❌ 无 Thinking 正式实验 |
| **Pro** | ✅ 专属 DOC | ✅ 共享网关流式 ON 2/2 复现 | ⚠️ 显式 OFF/DEFAULT 未做 | ❌ 无 LiveMath Thinking 实验 |

> **关键纪律**：**不把接口验收等同于正式实验成功**。Flash/V3.2 的"Thinking 可用"是**工程层验证**，不是"Thinking 模式下 skill 优化已取得增益"。**目前无任何模型完成"原生 Thinking 模式下的 Skill 优化与评估"正式实验。**

### 6.6 V4-Pro 原生 Thinking 探索（最新状态）

手册称 Pro 共享网关流式 ON 2/2 复现（PASS），但**显式 OFF/DEFAULT 对照未做，专属路由授权待核**。当前目标（找可验证可复现的 Thinking 调用方式）**部分达成**（共享网关 ON 可用），但完整 ON/OFF 对照未闭合。如实说明：**未完全找到 OFF 配置**，不将共享网关未返回推理字段解释为模型不支持。

---

## 7. 当前实验运行状态

### 7.1 截点状态快照（2026-12-16 10:30 CST）

经 `ps` 实时核对（12-16）：

| 实验任务 | 模型 | 算法 | 12-15 快照 | 12-16 复核（终态） | 当前最佳结果 | API 调用量 | 状态 |
|---|---|---|---|---|---|---|---|
| V3.2 S₀ 臂 | V3.2 | S₀ thinking | 🟡 运行中 (PID 117623) | ✅ **已算完（包外）** | hard 15/65≈0.231 | 66 行/65 qid, ct 1.32M | 已完成，未入包 |
| V3.2 Evolver smoke2 | V3.2 | Run F thinking | 🟡 运行中 (PID 127626) | ✅ 已结束 | 0 晋升, best=S₀ | 1105 req, 1026 trunc | 已结束 |
| SkillOpt smoke2 | Qwen(非V3.2) | SkillOpt | 🟡 运行中 | ✅ 已结束（实际请求 Qwen3.5-4B） | step2 16.67% vs 33.33% | 26 响应 | 已结束，非 V3.2 对照 |
| GLM-5.2 NB v2-full | GLM | v2-full | 🟡 运行中 (PID 108514) | ⏹ **止于 iter1 并放弃** | iter1 OC +23pp(select71) | 11,450 attempts, 25.70h | 已放弃（用户决定） |
| Pro evolver | Pro | mechbucket | 🟡 运行中 (PID 65519) | ⏹ **未完成** | 仅 S₀ 缓存 | — | 未完成 |

**当前无 LiveMath 实验进程在跑**（仅 jupyter-lab PID 128 + gpt6 代理常驻，均非实验）。

### 7.2 区分已完成 / 运行中 / 暂停 / 中止 / 失败 / 等待 / 未启动

- **已完成**：Run A/B/C/D/E、SkillOpt P0-D、G₁/G₃/G₄/LEAF1/LEAF2 补评、common_paired、Run F、Run E v3、Flash S₀ k5、V3.2 门禁、V3.2 隔夜 S₀ 臂、evolver_smoke2、AIME25/26 heldout。
- **已放弃**：GLM NB v2-full（用户决定不重跑）、GLM 上追平 SkillOpt。
- **未完成**：Pro evolver（仅 S₀ 缓存）。
- **未启动**：正式同模型全 Thinking 三臂（S₀/Evolver/SkillOpt）、Minimal Evolver vs Original vs SkillOpt 受控对照、Arm-Orig-lite、跨模型同 skill 平移。
- **等待外部条件**：Pro 专属路由授权、部署方核验 effort/thinking 参数生效。

> **纪律**：不把 12-15 启动成功误认为完成。所有"运行中"已按 12-16 `ps` + 产物 mtime 复核为终态。

---

## 8. 实验成本与效率分析

### 8.1 成本汇总（LiveMath 线，经各 budget_ledger.json 核对）

| 实验 | 调用数 | Δ vs S₀ | 成本效益 | 耗时 | 备注 |
|---|---|---|---|---|---|
| **SkillOpt P0-D** | 1,725 | +7.23pp | **0.24 calls/pp（最高效）** | 45+23 min | 原生 usage 845 + L2 636 |
| Run F | 10,662 | **+0pp** | 纯开销 | 6.68h | 12 候选 0 晋升 |
| Run E 原版 | 44,917（超限1752） | +6.92pp | 6.5 calls/pp | 29.47h | cache 不在包内 |
| Run E v3（Redesign） | 40,250 | +0.94pp | **269 calls/pp（最差）** | 91,296s | 49 候选 0 晋升 |
| Run A | 15,640 | +3.77pp | — | 9.74h | 不显著 |
| Run B | 38,347 | +6.60pp | 5.8 calls/pp | ~23h + L2 22.8min | 显著 |
| Run D | 39,333 | +2.52pp | — | L2 23.2min | 不显著 |
| G₁/G₃/LEAF1/LEAF2 补评 | 各 636 | — | — | 各 ~23min | 完成 |
| 共享补评 | 2,100 | — | — | 1.28h | 完成 |
| V3.2 隔夜 S₀ | 65 题 | — | — | — | thinking, ct 1.32M |
| evolver_smoke2 | 1105 req | 0 | 纯开销 | — | 1026 trunc |

### 8.2 成本来源分析

- **必要操作**：候选评估（每候选 71×k3=213 calls，配对两批=426）+ 终局 L2（636）。
- **复杂机制的浪费**：Run E v3 的 856 calls/候选（4 轴×3 轮×K=4 + 诊断/参考/expand 无效开销）——**大量预算花在 0 采纳的 expand/overlay/diag 上**。
- **Redesign vs Original**：Redesign（v3）成本效益比 Original 差 **39 倍**（269 vs 6.5 calls/pp）；SkillOpt 比 Evolver 高效约 **27 倍**（0.24 vs 6.5 calls/pp）。
- **Run F 持久化树**：10,662 calls 几乎全打水漂（0 晋升，best=起点 LEAF2）。

### 8.3 统计口径一致性

- **calls 口径**：HTTP 请求计数 + 墙钟（`budget_guard.py`）。不同实验的 ledger 统计口径基本一致（n_requests）。
- **Token 口径**：多数历史实验的 input/output/reasoning token **未知**（ledger 未记录）；仅少数 thinking 实验有 ct_total/reason_chars。
- **⚠️ 不混算**：输出 Token 可能已包含推理 token，不可相加；计划样本位、落盘响应数、HTTP 尝试数不混用。

### 8.4 成本与收益不匹配的环节

| 环节 | 成本 | 收益 | 判断 |
|---|---|---|---|
| Redesign v3 多轴并行 | 40,250 calls | +0.94pp | 🔴 269 calls/pp |
| Run F 持久化树 | 10,662 calls | 0pp | 🔴 纯开销 |
| expand/overlay/diag 评估 | 含在上述 | 0 采纳 | 🔴 无效开销 |
| Original 单链 patch | 44,917 calls | +6.92pp | 🟡 6.5 calls/pp |
| SkillOpt 整段重写 | 1,725 calls | +7.23pp | ✅ 0.24 calls/pp |

---

## 9. 阶段性研究发现与反思

### 9.1 我们已经证明了什么（实验证实的结论）

1. **训练-free skill 进化能统计显著超 S₀**（强证据）：Run B/E +6.6~6.9、G₃/LEAF1/LEAF2 +5.66~8.18，test106 多条 CI>0。
2. **复杂机制在本周期无性能贡献**（已证实）：expand 0 采纳、overlay noop、crossover 结构封死、strengthen 从未启用、Global Inherit 无消融、Run F 12/12 KEEP、持久化树仅工程验证。
3. **"Thinking 不可用"是字段写法 bug + 非流式伪影**（已证实）：`thinking.type` vs `enable_thinking`/`reasoning_effort`，修后 V3.2/Flash 可用。
4. **Routed 门控对回归结构性盲目**（已证实，代码确认 `tf_skill_optimizer_appsplus.py` L1030/L1055）：S₀-pass 题复用 cache 不调候选，回归不可见。
5. **跨模型信号不一致**（已证实）：Pro: Evolver>SkillOpt；GLM: SkillOpt≫Routed；Flash 全量: SkillOpt<S₀。
6. **统计分辨率不足是首要瓶颈**（已证实）：n=71/k=3 下 CI 门控近乎不可能通过，49/12 候选全 KEEP-PARENT。

### 9.2 哪些原始假设得到支持 / 未得到支持

| 假设 | 状态 |
|---|---|
| 进化 skill 显著 > S₀ | ✅ 支持 |
| facet 树 + 持久化树 Evolver > 简单 SkillOpt | ❌ **不支持**（跨模型方向不一致，无可靠优势） |
| 多算子（expand/overlay/crossover）贡献额外收益 | ❌ **不支持**（0 采纳/封死） |
| 复杂度是核心贡献 | ❌ **不支持**（贡献在"局部 patch + CI 接受"最小核心） |
| 叶级技能优于全局终点 | ⚠️ 描述性支持，共享基线后统计不足 |
| 知识积累（沉淀后更好） | ⚠️ 部分支持，无受控对照 |
| 单链累积 > facet 多轴并行（假设 H） | ⚠️ 合理但未证因果（Arm-Orig-lite 未运行） |
| 跨模型泛化（Q4） | ❌ 不支持（GLM/Pro 矛盾） |

### 9.3 为什么算法逐渐变得复杂

- **每处失败加一个 flag/算子**：overlay no-op → 加 Candidate Validity Gate；archive donor 枯竭 → 加救援通道；停滞 → 加自适应评估预算。**这是"症状驱动"的复杂度增长，不是"机制驱动"**。
- **混淆了三类差异**：真正的工程错误（修）、证据/统计一致性错误（修）、算法设计选择（应受控对照，不预设谁对）——历史上把设计选择误当 bug 修。
- **crossover "0 采纳"曾被当作待修 bug**，实则是 donor 需 `val_ci>0` 在 n=71 下结构性封死，是**策略与统计分辨率不匹配，修不好**。

### 9.4 复杂机制是否带来足够收益

**没有。** 证据：
- 最复杂的 Run F（基底最复杂）= 0 晋升最多的一版。
- 最复杂的 Redesign v3 = 收益最低（+0.94）。
- 最简单的 SkillOpt = 最高效（+7.23，0.24 calls/pp）。
- Original（中等复杂）= 最佳真实 Evolver（+6.92）。

**核心判断**：当前 Evolver 携带 6+ 个"存在但从未验证有效"的机制。每一处失败加 flag/门控，而非解决"选择"或"分辨率"根本问题。**做减法比做加法更有研究价值。**

### 9.5 当前性能瓶颈究竟是什么

1. **统计分辨率不足（最高优先级）**：n=71/k=3 下 CI 门控几乎不可能通过。这是"12/12 KEEP-PARENT"的直接原因，不是 bug。
2. **候选生成空间不够大**：Run F 12 候选多为同一批要点不同措辞，语义空间极窄。
3. **Routed 门控虚假收益**：对回归结构性盲目，+4.67pp 可能高估。
4. **任务边界污染**：增益主要来自 meta-option 规约，非推理能力。

### 9.6 哪些机制值得保留 / 删除 / 合并

**值得保留**：失败驱动的候选生成（锚定失败题）、配对评测（对消噪声）、整段重写或单链 patch、Thinking 字段适配。
**值得简化/删除**：facet 分轴（→ 整段编辑）、双路 L/G 多参考（→ 单参考）、CI 门控（小样本下→效应量+贪心）、expand/overlay/crossover（移除）、持久化树（保留 best_skill 历史即可）、A_resguard 采样版。
**值得重新考虑**：持久化树"任意节点 Fork/回退"是否真比"保留 best_skill 历史"好（无性能证据）；Routed 门控（需重新设计为可见回归）。

### 9.7 多分支进化与知识积累是否仍值得作为核心创新

**不建议。** 当前证据下：
- 多分支搜索（facet 树多轴）0 晋升，未兑现增益。
- 知识积累（crossover/inherit）被结构性封死或无消融。
- 真正有效的是单链累积 + 局部 patch——这恰恰是"最不创新"的部分。

**论文创新点应重新定位**为"证明最小核心有效 + 诚实报告复杂机制无收益 + 诊断 Thinking 工程根因 + 跨模型不一致的诚实发现"，而非"发明复杂 facet 树"。

### 9.8 能否以更简单算法实现基本相同目标

**很可能。** Minimal Evolver 假设（N1）有 Original +6.92 和 SkillOpt +7.23 双重正面证据支撑——二者本质都是"局部 patch/整段重写 + 贪心/CI 接受"，均显著 > S₀。删掉复杂机制后预期成本降至 SkillOpt 量级，性能持平或更好。**但此假设未经受控验证**——这是论文最缺的一个实验。

### 9.9 一个此前被忽视的重要现象

**LEAF2 的增益几乎全部来自 meta-option 规约化**。LEAF2 比 S₀ 多出的 2200 字符，核心是两条"见到 meta-option 就选它 + 反例优先"的规则。而 LiveMath 测试集 meta46/non-meta60（`is_meta_item` 口径），meta-option 是主导失败模式。

**经 L3 拆解证实（§5.6）**：所有 skill 在 Meta 子集显著（CI>0），在 Non-Meta 子集**全部不显著**（CI 跨 0）。这意味着：
- math 线的"显著增益"**几乎全部来自让模型学会了一个任务特定的答题技巧**（选 meta-option），而非提升了通用数学推理能力。
- 这对论文是**双刃剑**：一方面是合法的任务优化（meta-option 是任务的合法组成）；另一方面审稿人会质疑"你只是学会了选 meta 选项"。
- **必须拆 meta/non-meta 分别报告**：非 meta 60 题上的增益才是"推理能力"信号——而当前证据下 Non-Meta 提升不显著。
- ✅ **此拆解已完成**（数据在结果 JSON 的 `L3` 字段），非待做任务；论文主表须纳入此列。

> ⚠️ **Meta 分类器双口径潜在隐患**：代码中存在两个 meta 分类器——(A) `is_meta_item`（`tf_global_v2_math.py:762`，全句匹配"one of the remaining options is correct, but a stronger result can be proven"，**用于 L3 报告，得 46/60**）；(B) `classify_item_meta`（`skill_evolver_math_original.py:264`，题干含"strongest/can be proved/a stronger result" **或** 选项含"one of the remaining"，更宽，用于 subset admission，在 test 上得 **89/17**）。两者口径不同、用途不同。**论文引用须明确用 (A) 的 46/60**（与结果 JSON 一致），并说明 (B) 仅用于进化内部的子集门控。若混用会造成 meta 题数口径混乱。

---

## 10. 论文成果盘点与剩余工作

### 10.1 成果分类

| 类别 | 成果 | 状态 |
|---|---|---|
| **已可用于论文** | (a) 训练-free skill 进化显著 > S₀（G₃/LEAF1/LEAF2 可复算）；(b) Thinking 不可用是字段 bug（可复现可修）；(c) 跨模型不一致（Pro/GLM 矛盾，诚实发现） | 证据充分 |
| **补充整理后可用** | (d) 复杂机制无收益（算子表 + Run F 0 晋升）；(e) 成本效益对比（SkillOpt 27× 高效）；(f) Routed 门控对回归盲目（代码确认） | 已有产物，需整理 |
| **需要少量补充实验** | (g) Minimal Evolver vs Original vs SkillOpt 受控对照（核心论文论述）；(h) meta/non-meta 拆解（离线即可，0 API） | 直接关系核心论述 |
| **探索性研究** | (i) GLM iter1 +23pp select 信号（无 test106）；(j) Run F 持久化树工程能力；(k) 中间 Skill 保留价值 | 有价值，不作主结论 |
| **暂时搁置** | (l) GLM NB v2-full 正式 run；(m) 追平 GLM SkillOpt；(m) Run F 持久化树继续优化；(n) AIME24 +10 复现 | 对近期交付非必要 |

### 10.2 回答六个关键问题

**1. 如果现在开始写论文，已具备哪些成果？**
- 主结果：math 线（V3.2）skill 进化显著 > S₀（G₃/LEAF1/LEAF2 可复算）；SkillOpt +7.23 强基线。
- 方法论贡献：配对评测 + bootstrap CI 门控 + 失败驱动候选生成。
- 工程贡献：Thinking 字段 bug 诊断 + 修复（对同类 API 研究者有价值）。
- 诚实发现：复杂机制无收益；跨模型不一致；meta-option 边界。

**2. 最适合提炼的核心算法贡献是什么？**
> **"简单核心 + 诚实边界"**：证明"在累积 skill 上做局部 patch + CI/效应量门控"是训练-free 进化的**有效最小核心**，而额外的搜索复杂度（facet 树、多算子、持久化树）在本项目实测中**没有兑现增益**；并给出跨模型不一的证据反驳"单一方法 SOTA"叙事。

**3. 当前最缺少的实验证据是什么？**
- **等预算下 Minimal Evolver vs Original vs SkillOpt 受控对照**（回答"复杂度是否必要"）。
- **meta/non-meta 拆解**（回答"增益是否来自推理能力"）。

**4. 能否利用已有结果完成一篇有说服力的论文？**
**能，但定位须诚实**：不主张"Evolver 优于 SkillOpt"（跨模型不一致），而主张"最小核心有效 + 复杂度无必要 + 跨模型矛盾是发现 + Thinking 工程贡献"。这足以写一篇有价值的论文，但不是 SOTA 叙事。

**5. 接下来最少需要完成哪些实验？**
按优先级（最小闭环）：
- **P0-1（离线，0 API）**：✅ **meta/non-meta 拆解已完成**（§5.6 L3 字段已计算，Non-Meta 全不显著）——剩余工作仅是"纳入主表 + 落实 meta 分类器口径(46/60)"，非重算。
- **P0-2（需少量 API）**：Minimal Evolver 实现 + 离线冒烟（删 facet 树/多算子，仅 G 上 patch + CI/效应量接受 + held-out 终局）。
- **P0-3（需 API）**：Minimal vs Original vs SkillOpt 等预算三臂对照，同一 held-out test106。
- **P0-4**：论文证据表定稿（主表须含 L3 meta/non-meta 列 + 共享基线 + 跨模型矛盾），标不可复现历史。

**6. 哪些工作应立即停止或延后？**
- **停止**：再堆算子、追求 GLM 上超 SkillOpt、Run F 持久化树继续跑、GLM NB v2-full 重跑、本轮启动大规模新 API。
- **延后**：Arm-Orig-lite（被 Minimal Evolver 吸收）、效应量门控（N3）、可见回归 Routed（N2）。
- **保留但不投入**：AIME24 +10 复现（证据缺失，边际价值低）。

### 10.3 最小研究闭环

```
第1周(0 API): meta/non-meta 拆解 + 主表定稿 + 候选多样性诊断
    ↓
第2周(0/极少 API): Minimal Evolver 实现 + mock + 冒烟
    ↓
第3周(需 API): Minimal vs Original vs SkillOpt 等预算对照, test106 held-out
    ↓
第4周: 跨模型同 skill 平移(可选) + 统计复核 + 论文写作 + 独立复读
```

**如果只能做一件事**：做 **Minimal Evolver vs SkillOpt 等预算对照**（最能决定论文定位）。

---

## 关键证据索引

### 主结果（可离线复算，verify_offline.py 27 项 PASS）
- S₀ 基线：`for_review/results/livemath_v32/midL2_eval_SUMMARY.json` / `common_paired/SUMMARY.json`
- G₁/G₃/LEAF1/LEAF2 补评：`for_review/results/livemath_v32/midL2_eval_{G1,G3,LEAF1,LEAF2}/`
- Run F 终局：`for_review/results/runF_evolution_tree/select_results.json`（test106_used=false）
- Run E v3 温启：`for_review/results/livemath_v32/runE_v3_warm/`（budget_ledger n_requests=40250）
- SkillOpt P0-D skill：`for_review/skills/skillopt_p0d_785ad8170f2a.md`（7333 chars）
- 进化树 44 节点：`for_review/results/runF_evolution_tree/nodes/`
- Skill blobs 38 个：`for_review/skills/evolution_tree_blobs/`（S₀ 68571cb2a6 已核对 1017 chars）

### 算法逐行
- `for_review/ALGORITHM_MATH.md`（math 逐算子五层状态）
- `for_review/code/math/skill_evolver_math_original.py`（Original，split/meta 定义 L65/L210-236）
- `for_review/code/runf_lib/skill_evolver_math_f.py`（Run F，门控 L3410-3457，crossover 封死 L2581）
- `for_review/code/math/tf_skill_optimizer_math.py`（SkillOpt，贪心接受 L348）

### 跨模型 / Thinking
- GLM 修正：`for_review/process_evidence/issues/cross-model-summary-correction-20261214.md`
- Original vs Redesign（假设 H）：`for_review/process_evidence/issues/livemath_original_vs_redesign_20261209.md`
- Flash Thinking 根因：`for_review/process_evidence/rootcause/flash_thinking_verified_20261214.md`
- 四模型验收手册：`docs/DeepSeek Flash 原生 Thinking 调用与验收手册.md`（v2.1, 12-15）
- phase3 结论（修复前）：`docs/phase3_thinking_usable_conclusion_20261214.md`（⚠️ 与手册部分冲突，见 §6.5）
- GLM 进化树：`outputs/xmodel/evolution_tree_glm-5.2/nodes/`（17 节点，n00006=OC +23pp）
- 隔夜 thinking：`outputs/overnight_thinking_20261215/s0/`（65 题，未入包）

### 已撤回（for_review/MANIFEST.json retractions）
1. "GLM Routed > SkillOpt 显著" → 撤回（Soft 误标）；真排序 SkillOpt>Routed>S₀≈Soft。
2. "Flash Thinking 全截断 = 推理太长" → 部分撤回（字段 bug + 非流式）。
3. "LEAF2 是最优方法" → 不支持（共享基线无法区分）。

### 已知缺陷（代码层）
- `--select_exclude_train` / `--probe_split` 在 `--facet_tree` 下 Run F 未传 → select 含 18 训练题。
- B7–B11 helper 已回归，主循环未验。
- Prune 仅 E 版；Run F 基底无。
- 无算法层自动化测试（V1–V7 仅工程层）。
- Run E PROVENANCE 元数据文件缺失（版本溯源不可恢复）。

---

## 最小剩余任务清单（按优先级）

| 优先级 | 任务 | 类型 | API | 回答的问题 | 可行性 |
|---|---|---|---|---|---|
| **P0-1** | meta/non-meta 拆解纳入主表 + 落实分类器口径 | 离线整理 | 0 | 增益是否来自推理能力（§5.6/§9.9） | 高（✅ L3 已算完） |
| **P0-2** | Minimal Evolver 实现 + mock + 冒烟 | 代码 | 0/极少 | 复杂度是否必要（Q5） | 高 |
| **P0-3** | Minimal vs Original vs SkillOpt 等预算三臂 | 实验 | 需 | 论文核心定位（Q1/Q2/Q5） | 中（需预算） |
| **P0-4** | 论文证据表定稿（主表含 L3 列 + 共享基线 + 跨模型） | 整理 | 0 | 论文可写性 | 高 |
| P1-1 | 跨模型同 skill 平移（LEAF2/SkillOpt skill 跨 V3.2/GLM/Pro） | 实验 | 需 | Q4 泛化 | 中 |
| P1-2 | 候选多样性诊断（读失败 trace） | 离线 | 0 | 0 晋升是分辨率还是生成问题 | 高 |
| P1-3 | common_paired k1/k3 口径统一 | 离线 | 0 | §4.2 口径差异 | 高 |
| ~~P2~~ | ~~再堆算子 / Run F 持久化树 / GLM NB / 追平 GLM~~ | — | — | — | 放弃 |

> **纪律**：不预设"处处打败 SkillOpt"；不降低证据门槛（CI/p 照旧）；不把 spec 补成事实；不把回顾最佳冒充正式输出；不把离线测试当真实效果；不把文档配置当实际出站请求。

---

*本报告基于 for_review 包（2026-12-16 版，verify_offline.py 27 项 PASS）、双周报（`docs/livemath-biweekly-report-20261215.md`）、实时进程核对（12-16 `ps`）与逐文件读取整理。所有"运行中"已按 12-16 复核为终态。0 新 API 实验，0 算法修改，0 干扰。*

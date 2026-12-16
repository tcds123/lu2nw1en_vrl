# for_review — 上下文空间进化研究：总览（README 主文档）

> **快照时间：2026-12-16 10:03 CST。** 本 README 是包的审阅主入口与"研究章程"：背景与核心问题（§3.1）、算法核心与统一架构（§3.2）、全部实验结果（§3.3）、分层结论（§3.4）、核心痛点（§3.5）、设计反思（§3.6）。更细的算法逐行说明见 `ALGORITHM_MATH.md` / `ALGORITHM_APPSPLUS.md`；提交给 ChatGPT 的二审交接书见 `REVIEW_HANDOFF.md`；可行性分析见 `RESEARCH_STATUS.md`；冗余机制清单见 `OPEN_QUESTIONS.md`；单 run 深挖见 `CASE_STUDIES.md`。
> **本文件所有"运行中"描述都已按 12-16 复核更新。** 历史包（12-02）归档于 `archive/20261202/`。

---

## 0. 一句话现状

训练-free 的"skill 自进化"（不动模型参数，只优化作为 system prompt 的 skill 文本）在 **LiveMath（数学推理）× DeepSeek-V3.2** 与 **APPS-Plus（代码生成）× GLM-5.2 / DeepSeek-V4-Pro / Flash** 上都能比 S₀ 基线**显著**提升，并且在 Pro 上 Evolver 显著胜出 **SkillOpt** 这个强基线。但：(1) 在 LiveMath 上 Evolver 相对 SkillOpt **没有可证优势**；(2) 复杂机制（facet 树、持久化树、Global Inherit、多算子、crossover）在本周期**几乎全部失效或结构性封死**，真正起作用的只是"在累积 skill 上做局部 patch + 贪心/CI 接受"；(3) 跨模型信号**不一致**（GLM：SkillOpt 最强；Pro：SkillOpt 反而显著低于 S₀）。**一句话：能显著超 S₀，且在部分设置上显著超 SkillOpt；但机制复杂度没有换来效果，跨模型没收敛。**

---

## 3.1 背景、目标与核心科学问题

**背景。** 我们不做梯度更新（GRPO/RLHF 都不做），而是只优化"上下文空间"——把论述性/策略性的 skill 文本当作被进化的对象，放进推理模型（DeepSeek-V3.2、GLM-5.2、DeepSeek-V4-Pro、Flash）的 system prompt。流水线是：

```
evolver ──产出──> skill 文件(system prompt) ──喂给──> 推理模型 ──评测(pass rate + bootstrap CI)──> 反馈 ──> 下一轮进化
```

两条研究线：**math 线**（LiveMath / AIME，DeepSeek-V3.2 为主）与 **code 线**（APPS-Plus，深度改写的系统提示词，多模型）。对照基线是两个 S₀ 类基线：**S₀**（手工初始 skill，1017 字符，hash `68571cb2a6`）与 **SkillOpt**（真正的整段 skill 重写 + 贪心接受，vendored 于 `code/skillopt_core/`）。

**核心科学问题（五类，论文中必须分开陈述）：**

| 编号 | 问题 | 现状一句话 |
|---|---|---|
| Q1 任务性能增益 | 进化出的 skill 是否真提升 pass rate（统计显著）？ | math test106 与 code 2765 上均有多条显著 > S₀ 的结果；**成立**（但见 Q4 边界） |
| Q2 优化效率 | 达到同等增益要多少 API 调用/token？ | SkillOpt ≈0.20 calls/pp（下限 1,481 calls；旧估 1,725≈0.24 为未核实上界）vs Original 6.5 calls/pp vs Run F 10,662 calls +0pp；**Evolver 效率远逊** |
| Q3 知识积累 | 进化过程是否把失败模式**沉淀**为可复用的 skill 增量？ | 有 skill diff 可读（LEAF1/LEAF2/G₃），但"沉淀后能更好"未被共享基线统计证实；**部分/未证** |
| Q4 跨模型泛化 | 一条线学到的 skill/机制能否迁移到别的模型？ | GLM 与 Pro 排序矛盾（Pro: Evolver>SkillOpt；GLM: SkillOpt>Evolver）；**不一致** |
| Q5 算法-机制贡献 | 复杂度（facet 树/持久化树/多算子）本身是否是贡献？ | 每个复杂机制要么 0 采纳、要么结构封死、要么无效；**不成立——贡献在"局部 patch+CI 接受"这一最小核心** |

> 读法纪律：Q1 的"显著 > S₀"**不等于**"> SkillOpt"，也**不等于**"机制有效"。下文每张表都标口径。

> **研究范围与四类陈述纪律。** 本包只覆盖 **LiveMathBench（math 线）× DeepSeek-V3.2** 与 **APPS-Plus（code 线）× GLM-5.2 / DeepSeek-V4-Pro / Flash**；AIME 仅作跨年 held-out 旁注（§3.3.5），**不是本包焦点**。全文所有判断须区分四类，缺一即视为表述不严：
> - **事实** = 可从包内原始产物（cache/summary/ledger/skill 文件）逐字节或逐题复算的量（如 1775/2761、Δ、CI），由 `verify/` 离线脚本给出；
> - **观察** = 复算值呈现的规律（如"增益集中在 meta 子集"）；
> - **解释** = 对观察的机制归因（如"skill 学会选 meta 是捷径"）——**未经隔离实验即为假说**；
> - **待验证假设** = 已列出的可离线/一次 run 即可检验的命题（见 §3.6 末、P1–P5"最佳下一步"）。

---

## 3.2 算法核心与统一架构

### 3.2.1 统一视角

所有版本共享同一个**三件套**，真正变化的是"候选怎么生成"与"fitness 怎么定义/门控"：

1. **Skill 表示**：一篇 markdown，按二级标题切成命名 slot（`facet_decompose`，`runf_lib/skill_evolver_math_f.py:2983`）。每个 slot 对应一个可独立编辑的"关注面（facet）"。
2. **证据采集**：对每个候选 skill，用推理模型在测集上跑 k 次，逐题得 pass_rate；配对到 S₀/参照 skill 上算 per-item delta。
3. **失败模式抽取**：从失败 trace / 失配题里找可编辑的 slot（facet_edit 的 prompt 由 `make_rewriter_user` / `REWRITER_SYSTEM` 构造，appsplus L254/L248）。
4. **门控与选择**：候选必须 `delta > 父` 且 `ci_lower > 0`（及 coverage≥1.0）才晋升叶；全局 incumbent（G）只有在 `_report_passes(greport)` 胜过锁定 G 时才 commit（`skill_evolver_math_f.py:3410-3457`）。**SkillOpt 的门控更简单：`new_delta >= best_val_delta`，无 CI 要求**（`tf_skill_optimizer_math.py:348`）。
5. **局部知识保留**：Global Inherit 把非目标轴的 slot 从 best_node 缝回（`skill_evolver_math_f.py:3189-3190` / `:3377`），保证编辑是局部的。
6. **终局选择**：Run F 的 Unified Select（`run_f_select.py`）在 select71（≤6 候选）上选 best，**不使用 test106**。

### 3.2.2 角色：Facet / Leaf / Archive / Global Incumbent

| 角色 | 含义 | 真实代码/证据 |
|---|---|---|
| **Facet** | 一个可编辑轴：OC（选项比较）/ TP（定理精度）/ HY（假设检验）/ Final Answer（冻结） | `skill_evolver_math_f.py:2979-2982`，默认 4 轴、3 活跃 |
| **Leaf** | 某 facet 上通过叶门控的局部最优 skill | LEAF1 `89c7e17765`、LEAF2 `0c05cbd8a8`、G₃ `d60bba73bf` |
| **Archive** | 所有出现过的节点（含被淘汰），作 donor 池 | `results/runF_evolution_tree/nodes/`（44 节点） |
| **Global Incumbent (G)** | 全局当前最优 skill，所有 patch 的底座 | G₄ `cbab480ae4`（终点）；TREE-BEST 提交逻辑 L3431-3457 |

### 3.2.3 算子与五层状态标记

状态五层：**[D]** 设计设想 / **[I]** 已实现 / **[R]** 运行时启用 / **[T]** 实际触发 / **[P]** 验证有效（proven）。

| 算子 | D | I | R | T | P | 证据 |
|---|---|---|---|---|---|---|
| facet_edit | ✅ | ✅ | ✅ Run F 唯一启用 | ✅ 12 候选被评估 | ❌ 0 晋升 | `_run_facet_tree` L3171-3457 |
| expand | ✅ | ✅ `find_uncovered_type_for_expand` L815 | v2_full 开 / Run F OFF | ❌ 0 采纳 | ❌ Δ≈−0.009~−0.03, ci≤−0.028 | L4083 |
| overlay | ✅ | ✅ L3796 | Run F `--no-overlay` | ✅ 但两次 INVALID_NOOP | ❌ | L3796 |
| crossover | ✅ | ✅ L3469 | Run F `--no-crossover` | ❌ 0 次 | ❌ donor 需 val_ci>0，n=71 下结构封死 | L3469 / L2581 |
| strengthen | ✅ | ✅ `_run_strengthen` L2821 | flag OFF | ❌ 从未启用 | ❌ | L2821 |
| prune | ✅ | ✅ 仅 E 版 L3803 | Run F 基底无此函数 | ❌ | ❌ | E 版 L3803 |
| merge_prune | ✅ | ✅ E 版 | v2_full `--merge_prune` | gen≥3 才试 | ❌ | E 版 L3803 |
| facet_emergence/EFL | ✅ | ✅ L3092 / facet_library.py | `--emergent_facets` 默认 OFF | ❌ | ❌ | L3092 / L21 |

> 结论写到算法里：**本周期只有 facet_edit 产生被评估的候选**；被采纳的 skill 增量全部来自局部 patch。+6.92pp 的 Original 也不是靠 crossover（两版本 archive 都几乎没有 val_ci>0 的 donor）。

### 3.2.4 I/O、终止条件、统一流程图

```mermaid
flowchart TD
  S0[S₀ skill 68571cb2a6] --> DEC[facet_decompose: 切 slot]
  DEC --> TREE{每轮: 对当前 G/Leaf 生成候选}
  TREE -->|facet_edit 唯一被评估| CAND[候选 skill]
  CAND --> GI[Global Inherit: 非目标轴从 best_node 缝回]
  GI --> EVAL[推理模型 ×k → per-item pass]
  EVAL --> GATE{delta>父 且 ci_lower>0 且 coverage≥1.0?}
  GATE -->|是| LEAF[LEAF: 晋升为叶, 进 Archive]
  GATE -->|否| KEEP[KEEP-PARENT]
  LEAF --> TB{G 提交: _report_passes(greport) > 锁定G?}
  TB -->|是| G[更新 Global Incumbent G]
  TB -->|否| G
  KEEP --> LOOP{达终止?}
  G --> LOOP
  LOOP -->|否| TREE
  LOOP -->|是| SEL[Unified Select on select71 ≤6 候选, 不用 test106]
  SEL --> OUT[最终 skill]
```

终止条件：预算护栏（`budget_guard.py`：HTTP 计数 + 墙钟硬停，appsplus 派生 wallclock #190）、迭代上限、或连续无晋升。Run F 实测：12 候选全部 KEEP-PARENT，0 次全局提交，终局 best=Last Global=LEAF2（select71 0.3192）。

### 3.2.5 代码版本

| 版本 | 入口 | 结果归属 |
|---|---|---|
| Original 单链 K-patch | `code/math/skill_evolver_math_original.py` | Run A/B/D/E-original |
| Run E v2 (Full Redesign) | `code/math/tf_skill_optimizer_math.py` / `skill_evolver_math_e.py` | G₁/G₃/G₄/LEAF1/LEAF2 |
| Run F 持久化树 | `code/runf_lib/skill_evolver_math_f.py` + `run_f.py` + `evolution_tree.py` | Run F |
| SkillOpt（math） | `code/math/tf_skill_optimizer_math.py`（整段重写） | SkillOpt P0-D |
| APPS-Plus evolver | `code/appsplus/tf_skill_optimizer_appsplus.py`（2529 行） | Flash/Pro/GLM code 臂 |
| SkillOpt（official） | `code/skillopt_core/` | 各模型 SkillOpt 臂 |

---

## 3.3 全部实验结果（按口径分组；不可比的历史实验单列）

> 口径：**test106** = LiveMath 独立测试集, k=3, 106 题（meta46/non-meta60）；**select71** = LiveMath 选择集, 71 题（含 18 训练题）；**test2765** = APPS-Plus, seed42, ~2765 题。三套绝不混比。

### 3.3.1 LiveMath × DeepSeek-V3.2（test106, k=3, paired vs S₀）

| 方法/Run | 算法版本 | skill | pass | Δ vs S₀(pp) | CI 下界 | n/口径 | calls | 状态 | 证据位置 |
|---|---|---|---|---|---|---|---|---|---|
| S₀ | — | 68571cb2a6 | 0.3680* | — | — | test106 k3 | — | 基线 | 见下注* |
| Run A | Original | — | 0.4057 | +3.77 | −1.57 | test106 | 15,640 | 正式 不显著 | ⚠️ 仅周报 |
| Run B | Original | — | 0.4025 | +6.60 | +1.26 | test106 | 38,347 | 正式 **显著** | ⚠️ 仅周报 |
| Run D | Original | — | 0.3774 | +2.52 | −2.20 | test106 | 39,333 | 正式 不显著 | ⚠️ 仅周报 |
| Run E 原版 | Original | — | 0.4151 | +6.92 | +0.94 | test106 | 44,917（超限 1752） | 正式 **显著** | ⚠️ 仅周报 |
| **SkillOpt P0-D** | SkillOpt | 785ad8170f2a* | 0.4214 | +7.23 | +0.63 | test106 | 1,725（见注） | 正式 **显著**（最高点估计） | `results/livemath_v32/skillopt_L2_L3_test_results.json` |
| G₁ | Redesign | 987b015dfc | 0.3805 | +3.14 | −2.52 | test106 | — | 正式(升) 不显著 | `midL2_eval_G1/` |
| **G₃** | Redesign | d60bba73bf | 0.3994 | +5.66 | +0.63 | test106 | — | 正式 **显著** | `midL2_eval_G3/` |
| G₄ (终点) | Redesign | cbab480ae4 | 0.3522 | +0.94 | −4.40 | test106 | 636 | 终点 不显著 | `paper_results/livemath_skill_evolution/results/G4_L2_results.json` |
| **LEAF1** | Redesign | 89c7e17765 | 0.4025 | +5.66 | +0.31 | test106 | — | 叶晋升 **显著**（回顾测） | `midL2_eval_LEAF1/` |
| **LEAF2** | Redesign | 0c05cbd8a8 | 0.3962 | +8.18 | +3.46 | test106 | — | 叶晋升 **显著**（⚠️回顾择优） | `midL2_eval_LEAF2/` |
| Run F 终局 | Run F | LEAF2 | 0.3192 | +9.39(select71) | +3.76(select71) | **select71** | 10,662 (6.68h) | 0 晋升, test106_used=False | `results/runF_evolution_tree/select_results.json` |
| Run E v3 温启 | Redesign | cbab480ae4 | — | 0 晋升 | — | select71 | 40,250 (91,296s) | 49 候选 0 晋升 | `results/livemath_v32/runE_v3_warm/` |

\*SkillOpt P0-D skill hash：文件 md5 `785ad8170f2a`（`best_skill.md` 7333 bytes，已复制入 `skills/skillopt_p0d_785ad8170f2a.md`）为权威；ledger `94031ea359d` 为不可复现历史 `cand_md5`，论文统一用 `785ad8170f2a`。

\*\*S₀ 0.3680 的来历**：该值是 `memory/livemath-fullrun-launched-20261126.md:103` 用 Run A `best_pass − Δ = 0.4057 − 0.0377` 反推的 S₀ 估计，**不是任何一次 L2 评测实测的 S₀**，仅用于给 Run A/B/D/E 这一组（仅周报）提供参考锚点。Redesign 各 skill 的 Δ 用的是各自 L2 批内实测 S₀（G₁ 0.3491 / G₃ 0.3428 / LEAF1 0.3459 / LEAF2 0.3145 / G₄ 0.3428）。**跨行比较 pass/Δ 时须注意 S₀ 并不单一**（见下"基线映射"注）。

⚠️ "仅周报"：Run A/B/D/E 的**原始 per-item cache 不在包内**，数字来自 `docs/weekly_report_20261215.md` §4，属不可恢复历史证据（§V 已列）。**SkillOpt P0-D 例外**：其 paired L2 结果 **已入包**（`results/livemath_v32/skillopt_L2_L3_test_results.json`，md5 `eb6c8763…`，含 `L2{mean_pass .421384, delta +0.072327, ci_lower +0.006289, n106}`、`L3 meta/non-meta`、`per_item_delta{106}`、`budget_final{636}`）。其 `per_item_delta` 与 midL2 各 skill 的同名字段**语义不同**（SkillOpt 的 `per_item_delta[q]` 是逐题 skill−S₀ 差值；midL2 的 `per_item_delta[q]` 是同一量，但各实验 S₀ 不同、且 `per_item_delta` 均值直接等于 `L2.delta`），只可按各文件 `L2.delta` 跨表引用，**不要逐题拼接**；本表用 `mean_pass 0.4214 = S₀ 0.3491 + Δ 0.0723` 同批对齐。
**成本账本**：Run B 38,347（超限951）/ Run E 44,917（超限1,752）/ Run E v3 40,250 / Run F 10,662 均可在包内 `budget_ledger.json` 逐字节核对；Run A 15,640 / Run D 39,333 的账本原文件不在包内（仅 `docs/weekly_report_20261215.md` §4 与 memory doc 有记录）。**SkillOpt "1,725 calls"** = 训练 `845`（`/data/zhuldz/skillopt/.../summary.json` 的 `token_summary._total.calls`）+ L2 eval `636`（`skillopt_L2_L3_test_results.json` `budget_final`）= **1,481 为可从产物核对的下限**；ledger 记 "training ~1,089" 与 845 不符，差额无法核实，1,725 为旧估计上限。

**共享基线配对（同批 S₀ 重评，test106, k=3）**（`results/livemath_v32/common_paired/SUMMARY.json`）：

| skill | Δ vs 共享 S₀ | CI 下界 |
|---|---|---|
| G₁ | +4.72 | −3.14 |
| G₃ | +0.94 | −7.23 |
| LEAF1 | +0.94 | −6.92 |
| LEAF2 | +4.72 | −3.46 |
| G₄ | 0.00 | −7.23 |

→ 共享基线下 G₁/G₃/LEAF1/LEAF2/G₄ **两两 CI 全跨 0**；"LEAF2 最好"**不被支持**。单基线表的显著性对基线选择敏感（S₀ k3_mean 在共享批为 0.3396）。

> **事后共享基线复核（2026-12-16，heuristic 复测，不入本表、也不回改历史门控）。** 从 `common_paired/SUMMARY.json` **k1 块**逐题 delta 重算（单位 pp；k1 = skill 一次采样 vs 共享批 S₀ 一次采样，与上表同源）：G₁ **+4.72 [−3.14,+12.89]**；G₃ **+0.94 [−7.23,+8.49]**；LEAF1 **+0.94 [−6.60,+8.49]**；LEAF2 **+4.72 [−3.46,+12.89]**；G₄ **0.00 [−7.23,+7.23]**。结论：**共享基线下无一条 skill 的 CI 下界 > 0**，**点估计最高是 G₁ 与 LEAF2 并列 +4.72**（此前写"G₁ +4.25、唯一最高"为笔误，已改正：G₁ 与 LEAF2 并列，不存在唯一最高者）。此复核只用于界定证据强度，**不用于宣称某 skill 更优，也不回填 12-08/12-09 训练时的门控决定**（训练时评测与事后复测是两件事）。

> **基线映射与"共享 S₀ 并非单一固定基线"的限制（2026-12-16 复核）。** 单基线表（上方）每一行是 **skills 在同一 `midL2_eval_20261209_103125` 批内与同批 S₀ 配对**；由 `mean_pass − delta` 反推各实验实际使用的 S₀ 均值并不相同：**G₁ 0.3491、G₃ 0.3428、LEAF1 0.3459、LEAF2 0.3145**（G₄ 在独立批 `g4_L2_eval_20261207_175750` 测得，隐含 S₀ 0.3428），均 ≠ 表中标注的全局 "S₀ 0.3680"（后者是 `memory/livemath-fullrun-launched-20261126.md:103` 由 Run A `best − Δ` 反推的值，**并非任何一次 L2 评测实测的 S₀**）。同时 `common_paired` 里**同一 skill 的 k1 与 k3 重评**差异很大（G₁ k1 +4.72 vs k3 +8.49；LEAF2 k1 +4.72 vs k3 +5.66），说明 **S₀ 单批采样的方差本身就在数个 pp 量级、n=106 太小不足以"证明等效"**。因此"共享基线后两两不可区分"应读作**"在高方差 null 下拿不到区分度"**，而非"已受控证明二者等效"；**LiveMath 与 SkillOpt 的等效性也不能由各自相对 S₀ 的 CI 分别推得**（两者没有同一批直接配对），只能表述为"**无可证优势、也无直接配对证据**"（§五.5）。

**离线 meta / non-meta 拆解**（`results/livemath_v32/midL2_eval_*/..._L2_results.json` 的 `L3.meta` / `L3.not_meta` 块，test106，Δ 与 CI 下界）：

| skill | meta (n46) Δ / CI下 | non-meta (n60) Δ / CI下 | 判读 |
|---|---|---|---|
| G₁ | +8.7 / +0.7 | **−1.1 / −8.9** | 增益全在 meta，非 meta 跨 0 偏负 |
| G₃ | +10.1 / +4.3 | +2.2 / −6.1 | meta 强显著；非 meta 跨 0 |
| LEAF1 | +12.3 / +5.1 | +0.6 / −6.1 | meta 强显著；非 meta 跨 0 |
| LEAF2 | +14.5 / +7.2 | +3.3 / −2.8 | meta 强；非 meta 点正但跨 0 |

→ **四条 v2 skill 的增益均集中在 meta 子集，非 meta 60 题 CI 全跨 0**（G₃/LEAF1/LEAF2 点估计正 +0.6~+3.3pp，G₁ 略负）。这(**离线可复算**)支持 Gemini 审查"增益主要锁在 meta 规约"的判断，并界定 Q1 边界：**"推理能力"信号在非 meta 上尚未证实**。

> **meta/non-meta 拆分的解释边界（§五.13）**：这是**合法任务结构**（LiveMath 题干自带解题过程）下的**分层观察**，本身是有效结果——增益确实主要落在 meta 子集。但它**只是分层描述，不是因果解释**：不能由此断言"skill 学到的只是选 meta 选项这个捷径、对真实推理无贡献"。要区分二者，需要**在 meta 题上单独做反事实**（例：把 meta-option rule 从成功 skill 中删掉、其他不动，重测 meta+non-meta），本包**未做**该隔离检验。因此正确表述是"**增益在 meta 子集上可见、在 non-meta 上未证**"，而非"**增益 = 学会选 meta**"。

**LiveMath 小结（Q1/Q2/Q5）**：Evolver 多条线**显著 > S₀**（Run B/E/G₃/LEAF1/LEAF2）；但点估计 **SkillOpt +7.23 最高**，且共享基线后 LEAF2 无法与 G₁/G₃ 区分 → **Evolver 无可靠优势于 SkillOpt**。

### 3.3.2 APPS-Plus code × GLM-5.2（test≈2765, hard pass, McNemar exact + bootstrap 5000 seed42）

| 臂 | hard_rate | 与 S₀ 配对 Δ(pp) | CI | p |
|---|---|---|---|---|
| S₀ | 0.5957 (1647/2765) | — | — | — |
| Soft | 0.5931 (1640/2765) | −0.25 | [−1.88,+1.37] | 0.80 n.s. |
| Routed | 0.6429 (1775/2761) | +4.67 | [+3.01,+6.34] | 4.6e-08 |
| **SkillOpt(真)** | **0.6864 (1889/2752)** | **+8.83** | [+7.12,+10.61] | 6.6e-24 |

> **计数复核（2026-12-16，从包内 per-item cache 逐题重算）。** 四臂 cache 都在包内（`s0` n2765/hard1647；`soft` n2765/hard1640；`routed` n2761/hard**1775**；`skillopt_test` n2752/hard**1889**），所有计数 Δ/n/CI 可由 verify 脚本离线复现。**Routed 正解是 1775/2761（rate .642883），不是 1745/2761**——1745 是旧交接书里的笔误（内容侧 `routed/arm_skillopt_test_summary.json` 本就记 `n_cache 2761 / n_hard_pass 1775`，sha256 `80dfb033…`），已改正。注意两个 summary 文件与 per-item cache 在少数题上的口径差（`routed/arm_skillopt_test_summary.json` 记 n_cache 2761 / n_hard_pass 1775；`routed_traj_v2/.../iter*_state.json` 记 val 集评分，与 test cache 无关），跨文件引用一律以 **per-item test cache 重算值**为准。四臂口径均 `thinking_off=true, stream=true, temp0, max_tokens 16384`。
> **SkillOpt(真) 身份已核实**（§五.7）：其 `best_skill.md` = `/data/zhuldz/lunwen/outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md`（17598 B，整段重写产物），**与 Soft 臂 skill（`soft_traj_v2` / 2711 B）逐字节不同**；Soft 是 Net/Soft 门控的局部 patch 臂，二者绝不可混称。

| 关键配对 | Δ(pp) | CI | p | verdict |
|---|---|---|---|---|
| SkillOpt(真) vs Soft | +9.08 | [+7.23,+10.90] | 1.6e-22 | SkillOpt 高 |
| Routed vs SkillOpt(真) | **−4.22** | [−5.93,−2.51] | 1.7e-06 | SkillOpt 高 |

→ **GLM 排序：SkillOpt(.686) > Routed(.645) > S₀(.596) ≈ Soft(.593)**。证据：`results/crossmodel_appsplus/glm-5.2/`、`glm_all_pairs.json`。
⚠️ **撤回**：旧结论"GLM Routed > SkillOpt 显著"作废——根因是把 Soft 臂误标为 SkillOpt（`process_evidence/issues/cross-model-summary-correction-20261214.md`）。

### 3.3.3 APPS-Plus code × DeepSeek-V4-Pro（test 三臂，papered common-valid）

| 臂 | 原始 hard (全部缓存题) | 配对 common-valid rate |
|---|---|---|
| S₀ | 0.7952 (2143/2695) | 0.7972 |
| Evolver | 0.8028 (2162/2693) | 0.8051 (iter3) |
| SkillOpt | 0.7707 (2101/2726) | 0.7751 |

| 配对 | Δ | CI | p | n | verdict |
|---|---|---|---|---|---|
| **Evolver vs SkillOpt** | **+2.79** | [+1.38,+4.20] | 1.5e-04 | 2689 | **strong** |
| Evolver vs S₀ | +0.79 | [−0.52,+2.13] | 0.28 | 2673 | n.s. |
| SkillOpt vs S₀ | **−1.82** | [−3.27,−0.37] | 0.0146 | 2688 | **显著↓** (169救/218退) |

→ **Pro 排序：Evolver(.805) ≈ S₀(.797) > SkillOpt(.777)**。证据：`results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/`（`verify_offline.py` CHECK 2f）；Evolver arm 实际消费的 skill = `skill_iter3.md`（3525B，源码 `deepseek-v4-pro/formal_test/evolved_arm_skill/`）。

> **⚠️ 两两共同集 vs 三臂共同集（2026-12-16 离线复算，严格区分）。** 上表每行用**各自两两共同集**：Evolver-vs-SkillOpt n=**2689**、Evolver-vs-S₀ n=**2673**、SkillOpt-vs-S₀ n=**2688**——三者题集不同，**不可直接相减**；其中 **+2.79pp 是 Evolver-vs-SkillOpt 两两集 n=2689 上的值**，不能当作三臂同题口径。
> 在**三臂共同有效集 n=2672**（三份 `_recover_20261214` cache 的 `agent_ok≠False` 交集）上逐题重算：S₀ 2130/2672=**0.7972**、Evolver 2151/2672=**0.8050**、SkillOpt 2080/2672=**0.7784** → **Evolver−SkillOpt = +2.66pp**，Evolver−S₀ = +0.79pp，SkillOpt−S₀ = −1.87pp；排序 Evolver>S₀>SkillOpt 在三臂同题下仍成立。注意：`formal_test/`（非 `_recover` 目录）的 cache 交集更小（n=2651，Evolver−SkillOpt +2.68），三臂口径**一律以 `_recover_20261214` 的 n=2672 为准**（与 `offline_check.py` B 段同源）。rescue/regress（三臂集配对）：Evolver vs S₀ 179救/158退（净+21）；SkillOpt vs S₀ 167救/217退（净−50）；Evolver vs SkillOpt 223救/152退（净+71）。
⚠️ `deepseek-v4-pro/rq3c_paired_report.json` 为 `BLOCKED`（缺 71 题，Issue #122），**勿引用**。

### 3.3.4 APPS-Plus code × Flash（thinking-off）

| 来源 | 方法 | 口径 | pass | Δ | p |
|---|---|---|---|---|---|
| `flash_baseline/flash_audit.json` | Evolver arm1 vs S₀ | test2765 | base 2003 → arm 2077 | **+2.68** | 0.00080 sig |
| 同上 | Evolver arm1 vs SkillOpt | test2765 | base 1956 → arm 2077 | +4.38 | 3.3e-08 sig |
| 同上（guarded_fail） | arm1 vs S₀ | n2750 | — | +2.69 | 0.00076 sig |
| `appsplus_static_s0_2765/` | SkillOpt vs S₀ | 静态全量 2765 | S₀ 0.7244 vs SkillOpt 0.7074 | **SkillOpt 更低** | — |
| `appsplus_skillopt_flash/` | SkillOpt | **capped 子集：env_num 300 / val-S₀ n=100（非 test2765）** | pass 0.7033（其 S₀ val100 0.58） | 不可比 | — |

✅ **口径已复核（2026-12-16）**：全量 2765 的有效配对（同 2765 题、同模型、temp0、非 thinking、同 `_evaluate_d5`）显示 **SkillOpt(0.7074) 显著低于 S₀(0.7244)**。`appsplus_skillopt_flash/` 的 cap 子集其 S₀ 基线 n=100 实为 **val 395 的头 100 题**（与 test2765 零重叠，`train/selection_eval_baseline/results.json` 已核），因此 0.7033 不可与 test2765 混比，**不构成"SkillOpt > S₀"的反证**。结论：Flash 全量下 SkillOpt ≤ S₀，与"强基线依模型而变"一致（GLM 强 / Pro Evolver≥S₀>SkillOpt / Flash SkillOpt<S₀）。
⚠️ Evolver +2.68pp 的 per-item cache（`arm1_test_combined.json`）**不在包内**，只能从 `flash_audit.json` 的重算表读；CASE_STUDIES 已注明。

**结果解释边界（§五.9）**：Flash 上 **Evolver arm1 相对 S₀ 的真实正向收益（+2.68pp, 275救/201退, McNemar p=8.0e-4；剔除 15 道 guarded_fail 缺陷题后 +2.69pp, 273救/199退）成立**，其意义**独立于 SkillOpt**。SkillOpt 在 Flash 全量上低于 S₀（0.7074<0.7244）是**另一方法在弱基线上的失败**，**不能**用来解释或否定 Evolver 的 +2.68pp——Evolver 的正收益来自它自己的逐题救回，而非"SkillOpt 退化"的镜像。

### 3.3.5 AIME（跨年泛化，held-out）— ⚠️ 交付口径外（旁注）

> **本小节超出本次交付口径（仅 LiveMathBench + APPS-Plus）。** AIME 专属实验、结果与文档已**移出审查焦点**，但**原资产全部保留于仓库与包内，未删除**。这些数字仅供叙述连贯/provenance 参考，**不构成研究焦点或结论依据**。索引见 `EXCLUDED.json`；MANIFEST 中对应条目标记 `scope="excluded"`。

| 年份 | S₀ | Evolved | Δ(pp) | per-seed | rescue/regress | n | 证据 |
|---|---|---|---|---|---|---|---|
| AIME26 | 0.6847 | 0.7111 | +2.64 | [2.92,3.33,1.67] | 5/1 | n30, k8, 3 seeds | `results/aime/aime26_heldout/.../aime25_eval.json` |
| AIME25 | 0.5931 | 0.6125 | +1.94 | [0.0,0.83,5.0] | 3/3 | n30, k8, 3 seeds | `results/aime/aime25_heldout/.../aime25_eval.json` |
| AIME24 | — | — | **+10.0** | — | — | — | ⚠️ 历史正向结果**不在包内**，仅记忆 |

**Token 预算消融**（`results/aime/token_budget_ablation_aime/`）：cap 8192 (0.725, trunc 13/120) vs cap 16384 (0.7417, trunc 9/120)，Δ+1.67pp CI 下界 −5.83 → **不显著**，cap=8192 为合理默认。

### 3.3.6 Thinking 线（可用性 + 三臂基础设施，2026-12-15/16）

| 实验 | 结果 | 状态 |
|---|---|---|
| Flash S₀ V4.1 Thinking (select71, k5, 32K) | mean 0.2366, any-pass 26/71, 26 截断 | 完成，`results/thinking_3arm/flash_s0_k5_summary.json` |
| V3.2 thinking 6 题门禁 | 5 stop/1 length, 2/6 正确 | 完成，`results/thinking_3arm/v32_thinking_gate_6q.jsonl` |
| GLM NB S₀ 65 题 | pass 0.169, 65/65 | 完成 |
| **V3.2 S₀ 臂 65 题**（select71, k=1, 32K, reasoning_effort=high） | 66 行/65 qid, stop 50/length 16, **hard pass 15/65≈0.231**, ct 1,321,066 | ✅ **已算完（包外）**，原始产物 `outputs/overnight_thinking_20261215/s0/s0_results.jsonl`（mtime 12-15 15:34），**未打入本包** |
| V3.2 Evolver smoke2 | 1105 req, 1026 trunc, 0 晋升, best=S₀ | 已结束 |
| GLM-5.2 NB v2-full | iter1 4 候选，iter2 中断 | ⏹ 止于 iter1 并放弃（用户决定不重跑） |

**关键发现**："Thinking 不可用"是**字段写法 bug**（GLM `enable_thinking`、Flash `chat_template_kwargs.thinking` 被静默忽略；正确是 `thinking.type` enabled/disabled + 强制流式）+ **非流式**，非模型行为（`process_evidence/rootcause/`）。

> **三层必须分开（§五.12：客户端协议 / 服务端实际生效 / 最终实验表现）**：① **客户端协议修复** = 我们在请求体里改成 `thinking.type: enabled` 并强制流式（`process_evidence/rootcause/` 的代码 diff）——这是我们控制的、可核验的；② **服务端实际生效** = 修复后响应里**真的出现** reasoning/reasoning_content 字段且能正常 stop（例：V3.2 6 题门禁 5 stop/1 length、Flash S₀ 可结束可评分）——这是服务端行为的观察，**非由客户端代码保证**；③ **最终实验表现** = pass rate / 截断率等结果指标。三者**不是同一件事**：客户端修对**不必然**保证服务端生效，服务端生效**也不必然**转成任务性能（如 V3.2 S₀ 65 题 hard pass 仅 15/65≈0.231、Stop 50/Length 16 仍有 16 条截断）。**不能**用"客户端已修"去断言"服务端已生效"或"Thinking 已带来性能提升"。

### 3.3.7 不可比的历史实验（单列，勿与上表混比）

- **12-02 版 Pro −0.71pp**：旧口径，已被 12-15 三臂更正取代。
- **旧 "GLM Routed > SkillOpt"**：已撤回（Soft 误标）。
- **"Flash Thinking 全截断 = 模型推理太长"**：部分撤回（字段 bug + 非流式）。
- **"LEAF2 最好"**：**不被支持**（共享基线无法区分）。
- **AIME24 +10.0**：历史，原始证据缺失。

---

## 3.4 分层结论（五档）

| 档 | 结论 | 依据 |
|---|---|---|
| **① 完全支持** | 训练-free skill 进化在 math(code 的 seed42 设置) 上显著 > S₀ | Run B +6.60/E +6.92/G₃ +5.66/LEAF2 +8.18（test106）；Pro Evolver vs SkillOpt +2.79（两两 n=2689；三臂 n=2672 为 +2.66）；Flash Evolver vs S₀ +2.68 |
| **① 完全支持** | "Thinking 不可用"是字段写法 + 非流式伪影 | rootcause 各文件 + 修复后 Flash Thinking 可结束可评分 |
| **② 部分/未验证** | 知识积累（Q3）：失败模式沉淀为 skill 后有增量收益 | LEAF1/LEAF2/G₃ 的 skill diff 可读，但共享基线下无区分；无受控"沉淀 vs 不沉淀"对照 |
| **② 部分/未验证** | 叶级技能优于全局终点 | 单基线 G₃+5.66→G₄+0.94 支持，但共享基线后 G₃/G₄ CI 跨 0；`select_exclude_train` 缺陷使口径不纯 |
| **③ 合理但未证因果** | 单链累积 > facet 多轴并行 | Original +6.92 vs Redesign 全 0 晋升，但二者未在等预算下受控对照；假设 H 未测 |
| **③ 合理但未证因果** | 跨模型泛化（Q4） | GLM 与 Pro 排序矛盾，无法说"机制可迁移" |
| **④ 不支持/已被反证** | 复杂机制（facet 树/持久化树/Global Inherit/多算子/crossover）本身是核心贡献 | expand 0 采纳、crossover 结构封死、strengthen 从未启用、Global Inherit 无独立消融、Run F 12/12 KEEP |
| **⑤ 已撤回** | GLM Routed > SkillOpt；LEAF2 最好；Flash Thinking 全截断=推理长 | 见 3.3.7 |

> **⑤ 上方 "④ 不支持" 的措辞边界（§五.10）**：expand/overlay **0 采纳**、strengthen **从未触发**、crossover **结构封死**、Global Inherit **无独立消融**——这些分别意味着"**没被用上**"或"**没测过**"，**不等于**"已被实验证明其机制无效"。严格说，④ 档成立的是"**在本周期实验里没有任何正证据支撑这些机制是核心贡献**"，而非"反证它们不起作用"。把"零采纳/未触发/未显著"直接写成"机制无效/反证"是过度断言；正确表述是"**无正证据，也未做隔离因果检验**"。唯一真被反证的是：以它们为**卖点**而声称"复杂度=贡献"这条**论述**（因为它既没有性能证据、又在容量预算上挤占了有效的局部 patch）。

---

## 3.5 核心痛点（深度展开；**不是** OPEN_QUESTIONS 的复制）

子方向 A–G，每条用真实候选/skill diff/树节点/日志展开，不复用 `OPEN_QUESTIONS.md` 原文，也不拿后来的结果反向解释历史门控。

### A. 与强基线（SkillOpt）的差距

- **现象**：LiveMath test106 上 SkillOpt +7.23 是最高点估计，Evolver 各线 +5.66~+6.92 更低；Pro 上反转（Evolver+2.79 胜），GLM 上又反转（SkillOpt+8.83 大幅胜）。**三个模型三种排序**。
- **证据**：`results/livemath_v32/` 与 `results/crossmodel_appsplus/{glm,pro}/`；verify CHECK 2b2/2f。
- **确定事实**：在 LiveMath 上没有 Evolver > SkillOpt 的可靠证据；Pro 上有 Evolver > SkillOpt 显著。
- **不确定原因**：SkillOpt 整段重写 + 无 CI 贪婪接受 → 在 test2765 这种大 n 上更容易拿到净正；Evolver 的 CI 门控在小 n（71）上过严。**跨模型差异可能来自被测模型对"整段重写" vs "分轴局部补丁"的敏感度不同**，未测。
- **试过**：v2-full 重开全算子（GLM iter1 +Δ）；A_resguard 门控。
- **最佳下一步**：在**同一模型、同一测集、等预算**下做 SkillOpt vs Minimal Evolver 的受控 A/B（见 §IV）。
- **一月可行性**：中（需 1 个受控实验）。
- **若不解决对论文影响**：只能 claim "可与 SkillOpt 竞争/在部分设置胜出"，不能 claim "方法优于 SkillOpt"。这**足够**写一篇诚实的论文，但不会是"SOTA"叙事。

### B. 复杂度增长 vs 性能（必做修复 vs 策略选择）

- **现象**：每处失败 fine-tune 加一个 flag/算子；Run F 基底是最复杂一版，却是 0 晋升最多的一版。
- **区分**：
  - **必做的正确性修复**（不算复杂度债）：D2 temperature 修复（appsplus L80-97）、thinking 字段修复、resume 幂等（#185 L2001-2008）、budget wallclock（#190）——这些是**工程正确性**，必须保留。
  - **策略选择**（可删）：facet 树多轴、expand/overlay/crossover/strengthen、Global Inherit、持久化树、Unified Select、dual L/G、A_resguard 的采样版。
- **是否把搜索策略误判成 bug**：部分是的——crossover "0 采纳"曾被当作待修 bug，实则是 **donor 需 val_ci>0 在 n=71 下结构性封死**（`skill_evolver_math_f.py:2581` 注释），是**策略与统计分辨率不匹配**，修不好。
- **诚实声明**：**"最小修复版（删掉复杂机制只留局部 patch）从未被实现和评测"**——我只做了代码层面的删除候选，但没有跑过 Minimal Evolver。
- **证据**：`ALGORITHM_MATH.md §2`、`OPEN_QUESTIONS.md §5`（清单可读，但此处不复制）。
- **下一步**：实现 Minimal Evolver（删除 facet 树/多算子，只留 G 上 facet_edit + CI 接受），与 Run E Original 等预算对照。
- **一月可行性**：高（代码删减 + 一次 select71/test106 评测）。
- **若不解决**：论文无法回答"复杂度是否值得"，Q5 悬空。

### C. 候选生成 / 搜索空间上限

- **现象**：Run F 12 个 facet_edit 候选全是 LEAF2 上对同一几个 TP/OC bullet 的**改写/换序**——`skills/evolution_tree_blobs/` 里 00304eb0d2/06a7b92b66/076876d0ad/2aeb81b1c4/… 都是同一批要点不同措辞，语义空间极窄。
- **证据**：`skills/evolution_tree_blobs/*.md` 38 个 blob 的 diff；`results/runF_evolution_tree/nodes/` 的 evidence。
- **确定事实**：候选多样性低，改写集中在少数 bullet。
- **不确定原因**：是 facet_edit 的 prompt 模板（`make_rewriter_user`/`REWRITER_SYSTEM`）约束过紧，还是失败 trace 本身信号弱？
- **下一步**：读 3–5 个真实失败 trace，看失败模式是否真的落在未被编辑的 slot；若是，则问题在模板/信号，不在"候选数"。
- **一月可行性**：高（离线读 trace 即可，无需 API）。
- **若不解决**：无法解释"为什么 0 晋升"是分辨率问题还是生成问题。

### D. 局部知识 vs 全局最优

- **现象**：Global Inherit 把非目标轴从 best_node 缝回；Run F 12 候选都 base 在 LEAF2（n00032 fork），全部 KEEP-PARENT。
- **真实记录**：`n00041_7ee64290ce`（TP 编辑）evidence：delta_global 0.0939, delta_local 0.056338, **val_ci +0.004695**（初始 val 上唯一 val_ci>0 的 7ee6），但终局 select71 只有 0.2535（vs LEAF2 0.3192），且 0 晋升；`n00021_0c05cbd8a8` LEAF2 evidence：delta_global 0.0798, delta_local 0.051643, val_ci −0.004695（终局 select71 0.3192）。
- **证据边界（保留）**：7ee64290ce 的 `cumulative_calls: null`、`per_item_delta` 部分不可恢复——**初始 val_ci 为正**与**终局 select71 低于 LEAF2**是两个阶段、两套测集（val vs select71），**不得合并成"7ee6 更好/更差"一句话**；不拿终局结果去改写它当时 val_ci>0 的门控事实。
- **是否"缝合不是增长"**：Global Inherit 没有独立消融——缝合进来的非目标轴可能同时稀释了 LEAF2 的强项。这是**合理假说但未验证**。
- **下一步**：对 LEAF2 vs "LEAF2 只换 TP 段"做一次受控编辑，看增益是否来自被编辑轴。
- **一月可行性**：中（需少量 API）。
- **若不解决**：知识积累（Q3）叙事无因果支撑。

### E. 评测 / 选择 / 泛化

- **现象一：选择集 vs 测试集**。Run F 用 select71（含 18 训练题）择优，`test106_used=False`；但 select_exclude_train/probe_split 在树模式下被忽略（已知缺陷）→ 选评集≈训练重叠集，select71 的 0.3192 ≠ test106 的 0.368/0.396。
- **现象二：采样与选择偏置**。k=3 下 n=71，真效应 ~0.05 时 ~95% 候选 ci≤0 → CI 门控几乎必然 KEEP-PARENT（Run E v3 49 候选全 KEEP、Run F 12 全 KEEP）。
- **现象三：门控可靠 vs 效率**。Net/Routed/Soft 三门在边界候选上系统分歧：hard net=0（不救不回）但 routed/soft 显著正（GLM routed S₀-pass 回归率 12.9%，212/1646——routed 把回归藏起来）。⚠️ **训练期盲区 vs 测试期实评（§五.8）**：Routed 门控**只评测 S₀-fail 题**（对 S₀-pass 题的回归结构性不可见），所以**训练阶段**它"看起来只会救不会损"、容易放行回归候选；但**最终测试阶段在全部题目上实测**，把那些回归题重新计入——上表 Routed 的 +4.67pp（test2761 全量配对）已含此回归，**并非**"Routed 真实净收益 = +4.67pp 且无回归"。换句话说：训练期门控口径（S₀-fail 子集）与测试期口径（全题目集）不同，**不能**用训练期"净正"去断言该臂无回归，也**不能**用事后全量数字去回改历史晋升决定。
- **纪律**：**CI 跨 0 不等于结论无效**（只是无法判定），**未晋升不等于被错误拒绝**（可能是分辨率不足）。二者都要如实说成"证据不足"而非"错"。
- **证据**：`results/thinking_3arm/gate_study/`、`process_evidence/issues/resguard-gate-and-regression-finding-20261214.md`。
- **下一步**：在更大 n（如 test2765 规模的 code 题）上复验 CI 门控，或采用效应量门控（N3）。
- **一月可行性**：中。
- **若不解决**：所有小 n 结论都只能到"点估计 + 宽 CI"档。

### F. 优化效率 / 成本

- **成本表**：Run E v3 40,250 calls +0.94pp（≈269 calls/pp）；Run F 10,662 calls **+0pp**；Original Run E 44,917 calls +6.92（6.5 calls/pp）；**SkillOpt 1,481 calls（可核对下限）+7.23（≈0.20 calls/pp；旧估 1,725≈0.24 列为未核实上界）**。
- **口径注（2026-12-16 复核）**：所有 Evolver-run calls 均为**训练/搜索调用**，来自包内 `budget_ledger.json` 的 `n_requests`（Run E v3 `results/livemath_v32/runE_v3_warm/run_data/run_20261207_161245/budget_ledger.json`=40,250；Run F `results/runF_evolution_tree/formal_run/run_20261209_153855/budget_ledger.json`=10,662；Run B `archive/20261202/outputs/fullrun_livemath/run_b/budget_ledger.json`=38,347 超限951；Run E `.../run_e/budget_ledger.json`=44,917 超限1,752）。SkillOpt 的 1,725 是**训练 + 评估**合计的旧估计：可核对下限为训练 `845`（`/data/zhuldz/skillopt/.../summary.json` 的 `token_summary._total.calls`）+ L2 eval `636`（`.../skillopt_L2_L3_test_results.json` `budget_final`）= **1,481**；ledger 记 "~1,089 training" 与 845 不符，差额无法从产物核实。Run A 15,640 / Run D 39,333 的账本原文件不在包内（仅 `docs/weekly_report_20261215.md` §4 + `memory/livemath-fullrun-launched-20261126.md` 有记录）。calls/pp 因此是**跨 run 口径的粗估**，含各自超限重试，不等同净模型调用。
- **证据**：`OPEN_QUESTIONS.md §4`（此处只引结论，不复制表）、各 `budget_ledger.json`。
- **确定事实**：Evolver 单位增益 API 成本比 SkillOpt **高一个量级以上**；Run F 的持久化树成本几乎全打水漂（0 晋升）。
- **不确定原因**：是 CI 门控导致"多算也白算"，还是整段重写本身更省（一步到位）？
- **下一步**：Minimal Evolver 的 calls/pp 若接近 SkillOpt，则复杂度是纯浪费。
- **一月可行性**：高（复用已有账本 + 1 次 run）。
- **若不解决**：论文不能用"效率"作为卖点；且 Run F 整条线的成本无法辩护。

### G. 任务边界（LiveMath Meta 选项）

- **事实**：LiveMath 题含 "Meta 选项"（题干本身就是解题过程，选该选项即答对）。LEAF1/LEAF2/G₃ 的 skill diff 都显式加入了 **"meta-option candidate rule"**（见 `skills/evolution_tree_blobs/89c7e17765.md`、`d60bba73bf.md`、`0c05cbd8a8.md` 的 Option Comparison 段）。
- **判断**：Meta 选项是**合法的任务组成**，"发现并利用其规律"是**有效的任务优化**，**但不是**通用数学推理能力的提升。
- **纪律**：**不宣称任务已饱和（未验证）**，**不强行把 math 与 code 统一**为一个任务。
- **论文处理**：LiveMath 的增益必须拆成"meta 规约化的那一部分"与"非 meta（60 题）的那一部分"分别报告；非 meta 增益才是"推理能力"信号。
- **一月可行性**：高（现有 cache 可拆 meta/non-meta）。
- **若不解决**：审稿人会质疑"你只是让模型学会了选 meta 选项"，整条 math 线的价值被贬低。

### 3.5.1 按影响力排序的 3–5 个核心痛点

**P1（最高）| 复杂机制没有换来效果，而最小核心没被单独证明。**
- 表现：Run F 12/12 KEEP-PARENT、expand 0 采纳、crossover 结构封死、Global Inherit 无消融；真正有效的是"G 上局部 patch + CI 接受"。
- 证据：§3.2.3 算子表、§3.3.1 Run F 行、`results/runF_evolution_tree/select_results.json`。
- 确定：复杂算子本周期 0 采纳。不确定：能否在**等预算**下做到 Original 的水平。
- 试过：v2-full 重开全算子、A_resguard、持久化树——均未改变结论。
- 最佳下一步：**Minimal Evolver vs Original vs SkillOpt 等预算对照**。
- 一月可行性：高。若不解决：Q5 无法回答，论文卖点只剩"能超 S₀"。

**P2 | 与小 n 统计分辨率的根本冲突（导致 0 晋升与"基线敏感"）。**
- 表现：n=71,k=3 下 CI 门控几乎必然 KEEP；共享基线后 LEAF2 不再独优。
- 证据：common_paired SUMMARY、crossover donor 封死（L2581）。
- 确定：分辨率不足使晋升近乎不可能。不确定：换 n=200+/k 或效应量门控能否恢复。
- 最佳下一步：在 code 线大 n（2765）上复验 CI 门控，或在 math 线引入 N3 效应量门控。
- 一月可行性：中。若不解决：math 线所有"叶优于全局"结论都停在弱信号档。

**P3 | 跨模型不一致，机制可迁移性存疑（Q4）。**
- 表现：Pro: Evolver>SkillOpt；GLM: SkillOpt≫Routed>S₀；Flash（全量有效配对）: SkillOpt<S₀（0.7074<0.7244，p=3.3e-8）。**但 Flash 上 Evolver vs S₀ = +2.68pp（p=8.0e-4）本身显著**——Evolver 的正收益来自其逐题救回（275救/201退），**独立于 SkillOpt 是否退化**；"Evolver>SkillOpt"与"Evolver>S₀"是两条独立证据，不能把前者归因为"仅 SkillOpt 有害"。（cap-300 子集为 val100，不可比，已不构成矛盾）
- 证据：§3.3.2–3.3.4。
- 确定：三模型排序矛盾是事实。不确定：差异是搜索机制还是被测模型敏感度，或只是门控/口径差异。
- 最佳下一步：固定同一 skill 跨模型平移评测（已部分有：S₀/LEAF2 跨模型），扩展 SkillOpt 同 skill 跨模型。
- 一月可行性：中。若不解决：只能 claim 单模型结论。

**P4 | 任务边界污染（Meta 选项）。**
- 表现：成功 skill 都加了 meta-option rule。
- 确定：math 增益**集中在 meta**；非 meta 60 题 CI 全跨 0（上表，离线复算）。不确定：非 meta 点估计 +0.6~+3.3pp 是否随 n/k 增大转为显著。
- 最佳下一步：非 meta 上做更大 n/k 的复验（或效应量门控 N3）。
- 一月可行性：高（离线）。若不解决：math 线可信度受损。

**P5 | 效率不敌 SkillOpt。**
- 表现：Evolver 6.5 calls/pp vs SkillOpt ≈0.20（下限，旧估 0.24 为未核实上界）。
- 最佳下一步：Minimal Evolver 的效率测算。一月可行性：高。若不解决：效率不能当卖点（但也不必删——诚实的论文可只谈效果）。

---

## 3.6 深度设计反思

- **Facet Tree 有用吗？** 本周期**没有证据表明有用**：唯一被评估的算子是 facet_edit（本质是局部 patch），expand/crossover/overlay/strengthen 要么 0 采纳要么封死。facet 分解带来的"多轴并行"没兑现为更好的候选。
- **局部 vs 全局？** 真正有效的是**在全局 G 上做局部 patch**（Original 单链）。facet 树的"叶 vs 全局终点"区分（LEAF2 优、G₄ 差分）在共享基线下坍缩——可能是**统计而非机制**的差别。
- **选择是否过度依赖历史状态？** Run F 的 Unified Select 在 select71 上择优，select71 含训练重叠题且 `select_exclude_train` 失效 → 选择**确实受训练态污染**。这是应当修的架构问题。
- **更简单/更可解释的设计？** 倾向**删除**：砍掉多算子、持久化树、Global Inherit 的缝合、A_resguard 采样版，保留"G 上 facet_edit + CI/效应量接受 + 简单终局选择（held-out）"。这与 Original 单链实证最强的结论一致。
- **删除 vs 增加？** 删除。证据：复杂度最高的版本收益最低；增加机制的历史里没有一个机制被证明有效。
- **可离线验证的假说（优先）**：
  1. H-min：Minimal Evolver 在等预算下 ≥ Original（需 1 次 run）。
  2. H-sel：缓 select71 选择偏置后结论是否稳（离线重算现有 cache 可部分回答）。
  3. H-meta：拆 meta/non-meta 后非 meta 增益是否仍 > S₀（纯离线）。
  4. H-eff：Minimal Evolver calls/pp 是否接近 SkillOpt（复用账本估计）。
- **洞察（非功能清单）**：这个项目的**真实贡献**是"证明训练-free skill 进化能在统计上显著超 S₀，并在部分设置超 SkillOpt"，而**不是**"发明了一套复杂的 facet 树进化算法"。后者是叙事过度。论文应围绕**最小核心 + 诚实的边界**展开。

---

## 3.7 历史演变（12-02 → 12-16 研究过程中的关键转折）

> 本节只记录**改变结论/口径**的转折与**被撤回的错误**，便于陌生读者理解"为什么现在的数字是这样"。每条给证据位置；被撤回项在 §3.3.7 单列。

| 日期链 | 转折 | 影响 / 证据 |
|---|---|---|
| 12-02 → 12-06 | Raw-fallback"routed > SkillOpt"（418/175, +8.83pp）→ 发现是 **Soft mislabel** | 对 GLM 而言该对比不可用；§3.3.7、`formal-test-routed-beats-s0-20261212`。 |
| 12-06 → 12-10 | v2-full Redesign（facet 树+全算子）上线：expand/overlay 0 采纳、crossover 结构封死 | 结论"复杂度≠贡献"；§3.2.3、Q5。 |
| 12-08/09 | Run E v3 / Run F：CI 门控在 n=71,k=3 下近乎必然 KEEP（12/12 KEEP、49 候选 0 晋升） | "搜索分辨率 vs 统计分辨率"痛点 P2；`results/runF_evolution_tree/`。 |
| 12-09 | 共享基线重评：LEAF2 优势坍缩，G₁/LEAF2 并列 +4.72 且 CI 全跨 0，无唯一最高 | 撤回"LEAF2 最好"；§3.3.1 共享基线表。 |
| 12-11/12 | GLM formal test 三臂：S₀/Soft/Routed 齐全；Routed 1775/2761 = +4.67 显著 | 更正旧交接书 1745 笔误；§3.3.2。 |
| 12-12 → 12-14 | Pro formal test 三臂；`rq3c_paired_report.json` BLOCKED（缺 71 题，Issue #122） | 改用 `_recover_20261214/` 复算；§3.3.3。 |
| 12-14 | 跨模型口径更正：GLM Common-valid n=2761 统一分母；Pro n=2672；"Evolver≈S₀>SkillOpt" | `memory/cross-model-summary-correction-20261214.md`。 |
| 12-15 | Thinking 线：GLM/Flash `enable_thinking`/`chat_template_kwargs` 字段被静默忽略 + 非流式 | 撤回"Thinking=推理太长"；§3.3.6、`process_evidence/rootcause/`。 |
| 12-16 | Pro 共享网关：`thinking.type:"enabled"`+流式 → reasoning_content 78/84 非空、2/2 可复现；三层须分开 | `results/thinking_3arm/pro_thinking_protocol_20261216/`。 |

**历史源码 vs 最新源码的边界**：`code/` 是**最新源码**；历史 Run A–F / SkillOpt P0-D 的**运行代码未逐版保留**，故结果数字以 `results/` 的 per-item cache/summary 为准，不可用 `code/` 版本号"复跑"去反推历史行为（§六纪律）。

## 3.8 最新进展与研究方向（截至 2026-12-16 快照）

> 严格区分**已确定 / 在探索 / 已放弃**三类；仅陈述包内可核的现状，不自创规划。

**已完成并落地的结果**（12-11 → 12-16）：GLM/Pro/Flash 三条 APPS-Plus 正式 test 全部算完并复算（§3.3.2–3.3.4）；Pro 三臂三臂共同有效集 n=2672 口径收口；Thinking 协议在 Pro 共享网关打通（三层可分，§3.3.6）；LiveMath 共享基线与基线映射口径更正（§3.3.1）。

**已确定（有确凿证据的结论）**：
- 训练-free skill 进化在 math test106 与 code 上均**显著 > S₀**（Q1 成立，§3.4①）。
- 复杂机制（facet 树/持久化树/Global Inherit/多算子/crossover）本周期**无正证据**支撑为核心贡献（§3.4④，措辞边界见其末注）。
- "Thinking 不可用"是**字段+非流式**伪影，非模型行为（§3.4①）。

**在探索（未定论，进行中或已有初步信号）**：
- **Minimal Evolver vs Original vs SkillOpt 等预算受控 A/B**——检验"复杂度无贡献"是否因最小核心未单独评测（P1；结构已定、未跑）。
- **非 meta 子集 60 题更大 n/k 复验**——检验 math 增益是否延伸到非 meta（P4；可离线/半离线）。
- **机制桶（mechbucket）是否改善等预算搜索效率**——P2 实验**在跑**，尚无显著结论（`results/crossmodel_appsplus/pro/p2_mechbucket_*`，ALGORITHM_APPSPLUS §D）。
- **跨模型机制平移**——固定同一 skill 跨模型评测（P3），已有 S₀/LEAF2 部分平移，未系统化。

**已放弃（明确裁决）**：
- **GLM-5.2 NB v2-full 全算子重开**：止于 iter1 中断，用户决定不重跑（§7）。
- **防截断 skill 主动进化**（math 线）：tool mismatch，已裁决放弃主动进化，trunc_gate 仅保留为 passive gate。
- **Pro evolver 续跑**：`p2_..._085901/` 只有 S₀ 缓存，未完成、不续。

---

## 4. 从哪里开始读（reviewer 路线）

- **全貌（20 min）**：本 README §3.1–§3.4 → `docs/weekly_report_20261215.md` §4 总表 → `RESEARCH_STATUS.md`（RQ1–RQ8 可成立/不可 claim）。
- **算法（40 min）**：`ALGORITHM_MATH.md`（math 逐行）→ `ALGORITHM_APPSPLUS.md`（code）→ `process_evidence/issues/livemath_original_vs_redesign_20261209.md`。
- **实验（30 min）**：`results/livemath_v32/`、`results/crossmodel_appsplus/{glm-5.2,pro,flash}/`、`results/runF_evolution_tree/`、`results/aime/`。
- **过程/根因（20 min）**：`process_evidence/rootcause/`、`process_evidence/issues/`。
- **单 run 深挖（20 min）**：`CASE_STUDIES.md`。
- **痛点/可行性**：`OPEN_QUESTIONS.md`、§3.5 本文件。
- **交接书**：`REVIEW_HANDOFF.md`。

---

## 5. 独立离线复核（0 API、无原仓库路径）

```bash
cd for_review
python3 verify/verify_offline.py     # 统计复算 + 树血统 + 配对：28 项 PASS
python3 -I verify/offline_check.py   # 完整性/符号链接/绝对路径/敏感信息：29 PASS / 0 FAIL / 1 SKIP（SKIP=SEC3 对 63 处 /data/zhuldz 硬编码的逐条人工核对）
```

- 两脚本均 `PKG = Path(__file__).resolve().parent.parent`，纯包内相对路径。GLM 全交叉配对 `glm_all_pairs.json` 由 `verify/make_glm_paired.py` 从 cache 重建，并与独立产物 `skillopt_test/rq3c_paired_skillopt_vs_s0_FINAL.json` 交叉校验（418/175, +8.83pp）。
- 能力边界：**源码可读 ✅ / 统计可复算 ✅ / 完整算法可运行 ❌（需 API+权重）/ 端到端可复现 ❌（本轮 0 API）**。详见 `SECURITY_NOTES.md`。

## 6. 包结构

```
for_review/
├── README.md                    ← 本文件（主文档）
├── REVIEW_HANDOFF.md            ← ChatGPT 二审交接书
├── MANIFEST.json                ← 34 实验（31 in-scope + 3 AIME excluded）+ skill hash + 撤回表
├── ALGORITHM_MATH.md / ALGORITHM_APPSPLUS.md   ← 逐行算法
├── RESEARCH_STATUS.md / OPEN_QUESTIONS.md / CASE_STUDIES.md / SECURITY_NOTES.md
├── archive/20261202/            ← 旧版归档
├── code/                        ← 最新源码（runf_lib/ math/ appsplus/ aime/ skillopt_core/ experience/ model_backend/ thinking_3arm/）
├── results/                     ← livemath_v32/ crossmodel_appsplus/ runF_evolution_tree/ aime/ thinking_3arm/
├── process_evidence/            ← rootcause/ issues/
├── skills/                      ← S₀/G₁/G₃/G₄/LEAF1/LEAF2 全文 + 进化树 38 blobs + formal_leaf2/
├── paper_results/               ← 论文精选包
├── configs/                     ← 跨模型配置（已脱敏）
├── running_experiments/         ← 12-15 快照（现状见 §7 与 MANIFEST）
├── versions/                    ← 历史溯源说明（缺失 PROVENANCE 登记）
├── verify/                      ← verify_offline.py / offline_check.py / make_glm_paired.py / build_manifest.py
└── docs/                        ← 周报 + 关键设计文档
```

## 7. 实验运行状态（12-15 快照 → 12-16 10:03 CST 复核）

> 下表"12-15 快照"是打包时运行态；"12-16 复核"是 `pgrep` + 产物 mtime 核实后的终态。**当前无实验进程在跑**（仅 jupyter-lab）。`running_experiments/` 文件仍是 12-15 快照。

| 任务 | 12-15 快照 | 12-16 复核（终态） |
|---|---|---|
| V3.2 S₀ 臂（select71, k=1, 32K, reasoning_effort=high） | 🟡 运行中 | ✅ **已算完**：66 行/65 qid，stop 50/length 16，硬 pass **15/65≈0.231**，ct 1,321,066。产物已打入 `results/thinking_3arm/v32_s0_65q_20261215/s0_results.jsonl`（与原始 `outputs/overnight_thinking_20261215/s0/s0_results.jsonl` 逐字节一致；完整 requests.jsonl 仍留原仓库） |
| V3.2 Evolver smoke2 | 🟡 运行中 | ✅ 已结束：1105 req，1026 trunc，0 晋升，best=S₀ |
| GLM-5.2 NB v2-full（PID 108514） | 🟡 运行中 | ⏹ **止于 iter1 并放弃**（用户决定不重跑） |
| Pro evolver（PID 65519） | 🟡 运行中 | ⏹ **未完成**：`p2_..._20261215_085901/` 只有 S₀ 缓存 |

MANIFEST 中 `running-v32-s0-arm`→`completed`（产物已在包内）、`running-glm-nb-v2full`→`abandoned` 已按此更新。

## 8. 已知问题与口径铁律

### 口径铁律
1. **test106 ≠ select71 ≠ test2765** — 三套题集绝不混用。
2. **LEAF2 +8.18(test106) ≠ LEAF2 0.3192(select71)** — 同一 skill 不同测集。
3. **LEAF2 +8.18 是 test106 回顾补评，非 Run F 重测**；Run F 只用 select71，test106_used=false。
4. **DeepSeek-V3.2 ≠ GLM-5.2 ≠ DeepSeek-V4-Pro ≠ Flash V4.1** — 模型不同。
5. **"routed > SkillOpt" 已撤销**（Soft 误标）；GLM 真排序 SkillOpt > Routed > S₀。
6. **SkillOpt P0-D hash**：ledger `94031ea359d` vs 文件 md5 `785ad8170f2a`——引用前统一。

### 已知缺陷（代码层）
- `--select_exclude_train` / `--probe_split` 在 `--facet_tree` 下被忽略 → 选评集≈训练重叠集。
- B7–B11 晋升语义修复：helper 已回归，主循环未验。
- Prune 仅 E 版；Run F 基底无。
- 无算法层自动化测试（V1–V7 仅 Run F 工程层 PASS）。

### 已复核的口径（原"未解决矛盾"已消解）
- **Flash SkillOpt**：全量 2765 有效配对下 SkillOpt(0.7074) **显著低于** S₀(0.7244)（p=3.3e-8）。原"cap-300 下 0.7033 > S₀ 0.58"其 S₀ 为 **val 100**（与 test2765 零重叠），非矛盾而是不可比子集（`results/README.md`、`flash_audit.json` 已记）。

## 9. 相对旧版（12-02）的变化

| 维度 | 12-02 版 | 本版（2026-12-16） |
|---|---|---|
| 主线 | 单链 patch 进化器 | **facet 树 + 持久化树**（但 §3.5 显示复杂机制无效） |
| LiveMath | Run A–E + SkillOpt | + Run F + 中间 skill 补评 + 共享基线更正 |
| 跨模型 | Pro −0.71pp（旧） | **Pro: Evolver ≈ S₀ > SkillOpt（+2.79 显著；三臂 +2.66）**；GLM 真排序更正 |
| Thinking | "Flash 全截断=推理太长" | **撤回**：字段 bug + 非流式 |
| 结构 | 散落 | 集中 process_evidence/ + 主文档 README + REVIEW_HANDOFF + 离线复核 |

---

## 交付要求

- 回复放 `incoming/<YYYYMMDD>_<来源>/`。
- 每条意见标**证据等级**（事实/推断/假说）+ **审点归属**（A–G）+ **最小验证实验**。
- 已知问题（`process_evidence/issues/`、§8）中的不重复。
- 涉及"改变论文结论"请说明并给等价/替代叙事。

> 历史版本归档在 `archive/20261202/`。本版替换 2026-12-15 版；主文档化改写于 2026-12-16。

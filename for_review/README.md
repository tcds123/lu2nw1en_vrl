# for_review — 上下文空间进化研究：总览（README 主文档）

> **快照时间：2026-12-16 10:03 CST。** 本 README 是包的审阅主入口：背景与核心问题（§3.1）、算法核心与统一架构（§3.2）、实验结果摘要（§3.3，完整表见 `EXPERIMENTS.md`）、分层结论（§3.4）、核心痛点（§3.5）、设计反思（§3.6）。**核心文档共 5 份**：本 README（入口/索引）+ `ALGORITHM_MATH.md` / `ALGORITHM_APPSPLUS.md`（逐行算法，唯一权威）+ `EXPERIMENTS.md`（结果事实，唯一权威）+ `RESEARCH_STATUS.md`（最新进展/开放问题/可行性，唯一权威）；另有 `SECURITY_NOTES.md`（安全/路径审计）。
> **本文件所有"运行中"描述都已按 12-16 复核更新。** 历史包（12-02）归档于 `archive/20261202/`。

> **⚠️ 2026-12-17 第三轮离线评审后（`review_followup/285be1c/round3/`）的范围限定 — 读 §0 与 §3.3 前先看**：
> (a) **第二轮"137 条 D5↔v2 翻转"的生产解释已撤回**（旧适配器混入先前 driver；正确重放 128/137 消失，余 9 条为真实 stdout 污染）——详见 round3 报告。
> (b) **APPS-Plus 跨模型正式分数（GLM / Pro / Flash）标为「历史分数、待复核评分/材料绑定」**：D5 判题的 fn-call 路由在 native SkillOpt 接口下有暴露；不得把它们当作统一契约下的公平比较。
> (c) **Flash Arm1** 轨迹已更正为 A/K/K（仅 iter1 晋升，`9cd6d602e4e6`），**Pro Evolved** 技能已更正为 Dec iter3（`06ed548f7126`，无 prompt 哈希收据）；详见 `docs/review_round3_flash_pro_trace_correction_20261217.md`。
> (d) round3 的「Val 62/99」等为历史 Val 重判，**不得**写进 Test 数表。

> **🆕 2026-12-23 进展补充（本包正文快照仍为 12-16，以下为之后的新证据，细则见 `docs/` 与 `memory/`）**：
> (a) **Stage 5 正式 v3 两轮实验（GLM-5.2, 337 Val, 0 Test）**：A1（局部条款 patch）R1 晋升 net=+16（`ccbf651f`）、R2 候选 +9 未超 best；A0（全文重写）R2 晋升 net=+21（`399d041c`）；两臂最终 skill 在 Val 上差 −5 题，McNemar p=0.59 不显著；两者相对 S₀ 均正 net（+16/+21），真实回归均为 29 题，S₀-pass 保留均 178/207。
> (b) **Stage 5 正式 Test 四臂已完成（test2765, GLM-5.2, 同 v3 evaluator 契约, 2026-12-23 21:38）**：S₀ 1607/2765 (0.5812)、A0 1657 (0.5993)、A1 1591 (0.5754)、**SkillOpt 1888 (0.6831；1 题 infra → 有效 2764, 共同有效集 2764)**。配对（共同有效集 2764）：**A0−S₀ +1.84pp [0.22,3.44] p=0.026 显著**；A1−S₀ −0.54pp p=0.54；**A1−A0 −2.39pp [−4.02,−0.76] p=0.0045 显著负**；**SkillOpt−S₀ +10.20pp p=1.66e-31**、−A0 +8.36pp p=3.74e-23、−A1 +10.74pp p=2.34e-35。SkillOpt 最强但每题 token 6035 vs S₀ 1667（≈3.6×）。A1 在 Val 的提升未迁移到 Test。两处统计勘误（McNemar p 下溢 → log 空间重算；单臂 n_ok 与共同 2764 口径）已在 12-24 修正，不改变结论；汇总 `docs/appsplus_stage5_test_final_results_20261224.md`。
> (c) **Flash 原生 Thinking 研究（LiveMath test106, k=3）**：SkillOpt@32K ON +0.170 [0.107,0.239] 显著、Evolver@32K ON +0.110 [0.044,0.176] 显著；优化增益集中于 Meta 题（46），Non-Meta（60）≈0；Thinking 与 skill 优化呈增强交互（+0.044/+0.066）；截断只解释 17–28% 收益；完整报告骨架 `docs/flash_thinking_research_report_skeleton.md`。
> (d) **回归判题器（Stage 5 统一契约）**：布尔输出兼容 `D5` 与 `v2` 的逐用例语义分歧；Pro/GLM 历史 APPS-Plus 分数仍保持「历史分数、待复核评分/材料绑定」；round3 更正不受影响。
> (e) **Mini Benchmark 冻结（0 API）**：从 2765 题 Test 构造 800 题代理集（设计 `s0_only`，dev 559 / verify 241 不相交；最差配对 p90 误差 2.26pp ≤ 3pp；800 题调用节省 71.1%）；`docs/mini_benchmark_report.md`、`outputs/stage5_mini_benchmark/`。
> (f) **12-24 状态**：Execution-Guided v2（GLM, Train-only）已完成：E2−S₀ −2.60pp、E2−E1 +1.56pp（区间均跨零），未触发十轮；Pro SkillOpt 完成（0.2453→0.5377, +0.2925）、Pro Evolver 2c 启动失败已修。

> **🆕 2026-12-24~27 进展补充（本包正文快照仍为 12-16，以下为之后的新证据；逐项见文末「12-24~27 增量更新」与 `docs/`、`memory/`）**：
> (g) **APPS-Plus 周末实验 A0fix-AR1（GLM-5.2, 12-25 18:17 → 12-26 10:48 CST）**：父本 P=A0fix R1（`dafd3d69779d`），诊断→修订 1 次生成 AR1（`39bfe7c19d2e`, 5557 chars）；Gate337 236/337 vs P 223/337（net +29, 救回 54 回退 25）晋升；**Test2765 全量 AR1 = 1728/2765 = 62.50%**；**AR1−P +0.83pp [−0.80,+2.46] p=0.33 不显著**；**AR1−S₀ +4.38pp [+2.75,+5.97] p=2.2e-7 显著**；AR1−A0 +2.57pp p=0.0026 显著；**AR1−SkillOpt −5.82pp p=1.95e-12 仍显著落后**。诊断 P0「class Solution 题 I/O 协议缺失」→ AR1 新增对应章节，但 260 道 class-Solution 题上 AR1 3/260 vs P 2/260 无收益；逐条规则因果未隔离。Direct Evidence Synthesis 未触发（Mini559 361 < 365）。
> (h) **APPS-Plus A2 操作保真知识选择（GLM, main_v1 + ext_v1, 12-24~25）**：A0fix 共同修复有效（vs S₀ +3.94pp）；A2（保留算法/数据结构/题型/伪代码的操作记录，替代泛化过滤）**失败**：Mini559 306 vs A0fix 347（−7.33pp）；A0fix-Extended R3/R4 gate 接受（net 23/19）但 Mini559 344 低于 R1 347（n.s.），池 R1 后饱和（12–13 条通用条）、同池重写 net 方差 ~±9、gate337 与 Mini559 方向不一致。
> (i) **Flash 线 Evolve v2 + Evolver-AR + Meta 审计（12-24~25）**：Evolve v2 候选 R（父本=SkillOpt 赢家 `b6e74a10`，非 Evolver 赢家）Val53 +0.1006 显著、test106 0.5629 vs 0.5252（+0.0377 CI 跨零，Meta +0.130 / Normal −0.033）→ **随后审计确认 R 用 test106 错误模式做诊断，数据隔离违规 → 标记「探索性二次优化」，不作为正式结果**；另 `meta_set.json` 只含 test46，重新分类得 85 题（train 12 / val 27 / test 46），**此前"Val53 全普通题 / R 不依赖 Meta"的结论已修正（R 的 Val53 增益 84% 来自 Meta 题）**；Evolver-AR 严格只用 train18 诊断（AR1 `2071eb06` 67/159、AR2 `7834a8b7` 75/159，均未晋升父本 E `a650639fd7` 75/159；AR1 Meta −0.0987，AR2 Normal +0.0897 / Meta −0.0864 抵消）→ 保留父本 E，停止搜索，不跑 Test106/消融。
> (j) **截断统计 bug 修正（12-24 复核）**：`tf_global_v2_math.py` 题级 `truncated` 被末次样本 finish_reason 覆盖 → 题级 bool 系统性少计 14–24 题；正式表格改用 `samples.jsonl` 逐样本重建（任一次 length 即截断）。例：test106 四臂 32K ON 重建截断率 S₀ 39/106、Evolver 32/106、SkillOpt 38/106、R 26/106。
> (k) **当前状态（12-27 复核）**：Pro Evolver 仍后台运行（PID 91404，Pro API ~50 req/h，gate_trace=0）；GLM 修复了 `launch_glm_{skillopt,evolver}.sh` 的 import 名（`qwen_stream_patch` → `xmodel_skillopt_patch_stream`），等 API 恢复后冒烟；Astra 1124 两份任务书（`for_review/incoming/Astra/1124/`）与 History-Review 已入包。

---

## 0. 一句话现状

训练-free 的"skill 自进化"（不动模型参数，只优化作为 system prompt 的 skill 文本）在 **LiveMath（数学推理）× DeepSeek-V3.2** 与 **APPS-Plus（代码生成）× GLM-5.2 / Flash** 上都能比 S₀ 基线**显著**提升（Pro 上 Evolver vs S₀ 仅 +0.79pp、p=0.28 未显著），并且在 Pro 上 Evolver 显著胜出 **SkillOpt** 这个强基线（Evolver vs SkillOpt **+2.79pp，p=0.00015，显著**）。但须区分 Pro 上两条独立证据：(a) **Evolver vs SkillOpt +2.79pp（p=0.00015）显著**；(b) **Evolver vs S₀ +0.79pp（p=0.28）未显著**——Pro 上 Evolver 相对 S₀ 仅是数值略高、未达显著，排序为 Evolver ≈ S₀ > SkillOpt（赢 SkillOpt 来自 SkillOpt 自身显著低于 S₀，不来自 Evolver 显著高于 S₀）。此外：(1) 在 LiveMath 上 Evolver 相对 SkillOpt **没有可证优势**；(2) 复杂机制（facet 树、持久化树、Global Inherit、多算子、crossover）在本周期**几乎全部失效或结构性封死**，数学线上真正起作用的只是"在累积 skill 上做局部 patch + 贪心/CI 接受"（注意：APPS-Plus 主线是**整段重写**，机制不同，见 §3.2.0）；(3) 跨模型信号**不一致**（GLM：SkillOpt 最强；Pro：SkillOpt 反而显著低于 S₀）。**一句话：能显著超 S₀，且在部分设置上显著超 SkillOpt（但 Pro 上超 SkillOpt 主要因 SkillOpt 退化，Evolver 自身未显著超 S₀）；机制复杂度没有换来效果，跨模型没收敛。**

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
| Q2 优化效率 | 达到同等增益要多少 API 调用/token？ | SkillOpt ≈**205 calls/pp**（下限 1,481 calls / +7.23pp = 204.84；旧估 1,725 为未核实上界）vs Original **≈6,491 calls/pp**（44,917 / +6.92pp = 6,490.90）vs Run F 10,662 calls +0pp；**Evolver 效率远逊**（详见 §3.3.1 成本注，注意训练与评估成本范围不同，calls/pp 为跨 run 粗估） |
| Q3 知识积累 | 进化过程是否把失败模式**沉淀**为可复用的 skill 增量？ | 有 skill diff 可读（LEAF1/LEAF2/G₃），但"沉淀后能更好"未被共享基线统计证实；**部分/未证** |
| Q4 跨模型泛化 | 一条线学到的 skill/机制能否迁移到别的模型？ | GLM 与 Pro 排序矛盾（Pro: Evolver>SkillOpt；GLM: SkillOpt>Evolver）；**不一致** |
| Q5 算法-机制贡献 | 复杂度（facet 树/持久化树/多算子）本身是否是贡献？ | 每个复杂机制要么 0 采纳、要么结构封死、要么无效；**不成立**。数学线贡献在"局部 patch+CI 接受"这一最小核心；APPS-Plus 主线贡献在"整段重写"（机制不同，见 §3.2.0） |

> 读法纪律：Q1 的"显著 > S₀"**不等于**"> SkillOpt"，也**不等于**"机制有效"。下文每张表都标口径。

> **研究范围与四类陈述纪律。** 本包只覆盖 **LiveMathBench（math 线）× DeepSeek-V3.2** 与 **APPS-Plus（code 线）× GLM-5.2 / DeepSeek-V4-Pro / Flash**；AIME 仅作跨年 held-out 旁注（§3.3.5），**不是本包焦点**。全文所有判断须区分四类，缺一即视为表述不严：
> - **事实** = 可从包内原始产物（cache/summary/ledger/skill 文件）逐字节或逐题复算的量（如 1775/2761、Δ、CI），由 `verify/` 离线脚本给出；
> - **观察** = 复算值呈现的规律（如"增益集中在 meta 子集"）；
> - **解释** = 对观察的机制归因（如"skill 学会选 meta 是捷径"）——**未经隔离实验即为假说**；
> - **待验证假设** = 已列出的可离线/一次 run 即可检验的命题（见 §3.6 末、P1–P5"最佳下一步"）。

---

## 3.2 算法核心与统一架构

### 3.2.0 两条线的机制不同（先读，避免混述）

> **不得把一条线的机制套到另一条线上，也不得在未核对运行配置时做机制归因。** 各线实际运行的候选生成方式如下（以真实 run 配置为准）：

| 线 / 版本 | 候选生成机制 | 真实运行状态 | 代码依据 |
|---|---|---|---|
| **数学线（LiveMath）** | **局部 patch**：在累积 skill 上做 add/replace 小改（`PATCH_TEMPLATE`）+ facet_edit，单链累积 | **[R] 主线**（Original Run E +6.92、Run F 演化树） | `code/math/skill_evolver_math_original.py:960`；`runf_lib/skill_evolver_math_f.py` |
| **APPS-Plus v1（默认）** | **全量重写**：Rewriter 每轮从 S₀ 整段重写 system prompt（非 patch） | **[R] 主线**（Flash/Pro/GLM 正式结果全部来自此） | `code/appsplus/tf_skill_optimizer_appsplus.py:248/254`；`compose_global_skill` |
| **APPS-Plus v2（M3 增量补丁）** | **可选增量补丁**：在当前 skill 上做 ≤N 条带锚点增量，而非每轮从 S₀ 重写 | **[I] 已实现，默认 OFF**（未在正式 run 启用） | `ALGORITHM_APPSPLUS.md §3.4`；`_evv2` OFF-default |

> 含义：README 中"局部 patch 是真正起作用的最小核心"是**数学线的结论**；APPS-Plus 证明的则是"**整段重写**（v1）在大 n test2765 上与 S₀ 比"——两者是不同的机制，结论不可互换。APPS-Plus 的 v2 增量补丁（更接近数学线的累积式）**默认未启用、未在正式 run 验证**，不能据此对 APPS-Plus 结果做"局部 patch 有效"的归因。

### 3.2.1 统一视角（**以下描述适用于数学线 facet-tree Evolver**）

数学线各版本共享同一个**三件套**，真正变化的是"候选怎么生成"与"fitness 怎么定义/门控"：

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

> 结论写到算法里（**本节 §3.2.3–3.2.4 均指数学线 facet-tree Evolver / Run F / Original，不适用于 APPS-Plus**）：**数学线本周期只有 facet_edit 产生被评估的候选**；被采纳的 skill 增量全部来自局部 patch。+6.92pp 的 Original 也不是靠 crossover（两版本 archive 都几乎没有 val_ci>0 的 donor）。⚠️ **APPS-Plus 主线的正式结果（Flash/Pro/GLM）来自 SkillOpt-style Evolver 的「整段重写」，不是局部 patch**——两条线的机制不同，不得互相套用（见 §3.2.0）。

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
| Original 历史系列（不能统称单链 K-patch） | Run E 实际入口归档为 `archive/20261202/code/skill_evolver_math_e.py` | Run A/B/D/E-original；Run E 启用 facet_tree+expand，**唯一晋升来自 expand 一节**（见 RQ5） |
| Run E v2 (Full Redesign) | `code/math/tf_skill_optimizer_math.py` / `skill_evolver_math_e.py` | G₁/G₃/G₄/LEAF1/LEAF2 |
| Run F 持久化树 | `code/runf_lib/skill_evolver_math_f.py` + `run_f.py` + `evolution_tree.py` | Run F |
| SkillOpt（math） | `code/math/tf_skill_optimizer_math.py`（整段重写） | SkillOpt P0-D |
| APPS-Plus evolver | `code/appsplus/tf_skill_optimizer_appsplus.py`（2529 行） | Flash/Pro/GLM code 臂 |
| SkillOpt（official） | `code/skillopt_core/` | 各模型 SkillOpt 臂 |

---

## 3.3 全部实验结果（摘要 + 指向权威表）

> **完整实验总表（含逐行 pass/Δ/CI/n/calls/证据路径）与 4 个案例研究已移至 `EXPERIMENTS.md`（结果的唯一权威源）。** 本节只给分层摘要与阅读指路，数字若与 EXPERIMENTS.md 冲突，以 EXPERIMENTS.md 与包内原始产物为准。

- **3.3.1 LiveMath × DeepSeek-V3.2（test106, k=3）** → `EXPERIMENTS.md` 第一部分 3.3.1
  - Evolver 多条线显著 > S₀（Run B +6.60 / Run E +6.92 / G₃ +5.66 / LEAF1/2 +5.66~+8.18，CI>0）；但**排除回顾择优叶节点后的正式结果比较**中，点估计 SkillOpt **+7.23 最高**（LEAF2 +8.18 为历史 L2 补评的回顾择优叶节点，作不同基线批次旁证保留）；共享基线后 LEAF2 无法与 G₁/G₃ 区分 → **Evolver 无可靠优势于 SkillOpt**。增益集中在 meta 子集（n46），非 meta 60 题 CI 全跨 0。Run E v3 温启动 0 晋升、无新增收益。
- **3.3.2 APPS-Plus × GLM-5.2（test2765, McNemar + bootstrap seed42）** → `EXPERIMENTS.md` 3.3.2
  - 排序 **SkillOpt(.686) > Routed(.6429 = 1775/2761) > S₀(.596) ≈ Soft(.593)**；Routed vs SkillOpt −4.22（旧"Routed > SkillOpt"已撤回：Soft 误标）。注：Routed 与 SkillOpt 的数值偶见 .6452，那是 2748 共同题集口径；全缓存 2761 题为 .6429，勿混用。
- **3.3.3 APPS-Plus × DeepSeek-V4-Pro（三臂）** → `EXPERIMENTS.md` 3.3.3
  - **Evolver vs SkillOpt +2.79pp（p=1.5e-4，两两集 n=2689；三臂集 n=2672 为 +2.66）显著**；**Evolver vs S₀ +0.79pp（p=0.28）未显著**；SkillOpt vs S₀ −1.82pp（p=0.015）显著↓。排序 **Evolver(.805) ≈ S₀(.797) > SkillOpt(.777)**。
- **3.3.4 APPS-Plus × Flash（thinking-off）** → `EXPERIMENTS.md` 3.3.4
  - Evolver arm1 vs S₀ **+2.68pp（p=8.0e-4）显著**（独立于 SkillOpt）；SkillOpt 全量 0.7074 < S₀ 0.7244。⚠️ 历史分数、D5 判题；正式 Arm1 = A/K/K 仅 iter1 晋升（`9cd6d602e4e6`），见顶部 12-17 注与 `EXPERIMENTS.md` §3.3.4。
- **3.3.5 AIME（held-out，交付口径外旁注）** → `EXPERIMENTS.md` 3.3.5；AIME26 +2.64 / AIME25 +1.94；AIME24 +10.0 原始证据缺失，仅记忆。cap=8192 为合理默认（消融不显著）。
- **3.3.6 Thinking 线** → `EXPERIMENTS.md` 3.3.6；"Thinking 不可用"是字段写法 bug（`thinking.type` + 流式），非模型行为；三层（客户端协议/服务端生效/实验表现）须分开。
- **3.3.7 不可比的历史实验** → `EXPERIMENTS.md` 3.3.7（12-02 Pro −0.71 旧口径、旧 GLM Routed>SkillOpt 已撤、"Flash 全截断=推理太长"部分撤、"LEAF2 最好"不成立、AIME24 +10.0 证据缺失）。
- **3.3.8 Stage 5 正式 Test 四臂（GLM-5.2, test2765, 12-23 完成）** → 见文末「12-24~27 增量更新」§0.2；S₀ 1607 / A0 1657 / A1 1591 / SkillOpt 1888（共同有效 2764）；A0−S₀ +1.84pp p=0.026 显著，A1−A0 −2.39pp p=0.0045，SkillOpt−S₀ +10.20pp p=1.7e-31。
- **3.3.9 APPS-Plus 周末 A0fix-AR1（GLM-5.2, test2765, 12-26 完成）** → 见文末「12-24~27 增量更新」§1；AR1 1728/2765=62.50%，AR1−S₀ +4.38pp 显著，AR1−P +0.83pp p=0.33 不显著，AR1−SkillOpt −5.82pp 显著落后。
- **3.3.10 Flash Evolve v2 / Evolver-AR（LiveMath test106 + Val53, 12-24~25）** → 见文末「12-24~27 增量更新」§2；R 为探索性二次优化（test106 数据隔离违规），不作为正式结果；Evolver-AR AR1/AR2 均未晋升父本 E。

**案例研究（单 run 深挖，见 `EXPERIMENTS.md` 第二部分）**：① Flash 弱基线 +2.68pp 成功；② LiveMath Run F 12 候选全 KEEP-PARENT（含 7ee64290ce 的 vsL/终局重测双口径辨析）；③ Pro 三臂门控分歧（同一候选 net=−3 vs routed=+0.068）；④ G₃(+5.66)→G₄(+0.94) 全局晋升退化（g_lock bug）。


## 3.4 分层结论（五档）

| 档 | 结论 | 依据 |
|---|---|---|
| **① 完全支持** | 训练-free skill 进化在 math(code 的 seed42 设置) 上显著 > S₀；且 Pro 上 Evolver 显著 > SkillOpt | math：Run B +6.60/E +6.92/G₃ +5.66/LEAF2 +8.18（test106）；Flash Evolver vs S₀ +2.68；Pro **Evolver vs SkillOpt +2.79（p=0.00015，两两 n=2689；三臂 n=2672 为 +2.66）**（注：Pro 上 Evolver vs S₀ +0.79 **不显著** p=0.28，属档②） |
| **① 完全支持** | "Thinking 不可用"是字段写法 + 非流式伪影 | rootcause 各文件 + 修复后 Flash Thinking 可结束可评分 |
| **② 部分/未验证** | 知识积累（Q3）：失败模式沉淀为 skill 后有增量收益 | LEAF1/LEAF2/G₃ 的 skill diff 可读，但共享基线下无区分；无受控"沉淀 vs 不沉淀"对照 |
| **② 部分/未验证** | 叶级技能优于全局终点 | 单基线 G₃+5.66→G₄+0.94 支持，但共享基线后 G₃/G₄ CI 跨 0；`select_exclude_train` 缺陷使口径不纯 |
| **③ 合理但未证因果** | 单链累积 > facet 多轴并行 | Original +6.92 vs Redesign 全 0 晋升，但二者未在等预算下受控对照；假设 H 未测 |
| **③ 合理但未证因果** | 跨模型泛化（Q4） | GLM 与 Pro 排序矛盾，无法说"机制可迁移" |
| **④ 不支持/已被反证** | 复杂机制（facet 树/持久化树/Global Inherit/多算子/crossover）本身是核心贡献 | expand 0 采纳、crossover 结构封死、strengthen 从未启用、Global Inherit 无独立消融、Run F 12/12 KEEP |
| **⑤ 已撤回** | GLM Routed > SkillOpt；LEAF2 最好；Flash Thinking 全截断=推理长 | 见 3.3.7 |

> **⑤ 上方 "④ 不支持" 的措辞边界（§五.10）**：expand/overlay **0 采纳**、strengthen **从未触发**、crossover **结构封死**、Global Inherit **无独立消融**——这些分别意味着"**没被用上**"或"**没测过**"，**不等于**"已被实验证明其机制无效"。严格说，④ 档成立的是"**在本周期实验里没有任何正证据支撑这些机制是核心贡献**"，而非"反证它们不起作用"。把"零采纳/未触发/未显著"直接写成"机制无效/反证"是过度断言；正确表述是"**无正证据，也未做隔离因果检验**"。唯一真被反证的是：以它们为**卖点**而声称"复杂度=贡献"这条**论述**（因为它既没有性能证据、又在容量预算上挤占了有效的局部 patch）。

---

## 3.5 核心痛点（深度展开）

子方向 A–G，每条用真实候选/skill diff/树节点/日志展开，不拿后来的结果反向解释历史门控。

### A. 与强基线（SkillOpt）的差距

- **现象**：LiveMath test106 上，**排除回顾择优叶节点后的正式结果比较**中 SkillOpt +7.23 是最高点估计，Evolver 各线 +5.66~+6.92 更低；Pro 上反转（Evolver+2.79 胜），GLM 上又反转（SkillOpt+8.83 大幅胜）。**三个模型三种排序**。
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
- **证据**：`ALGORITHM_MATH.md §2`（"必做修复 vs 策略选择"清单见 §3.6 深度设计反思）。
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

- **成本表**：Run E v3 40,250 calls **0 晋升、无新增收益**（+0.94pp 为 G4 skill 的 test106 增益，非 v3 新增）；Run F 10,662 calls **+0pp**；Original Run E 44,917 calls +6.92（≈6,491 calls/pp）；**SkillOpt 1,481 calls（可核对下限）+7.23（≈205 calls/pp；旧估 1,725 列为未核实上界）**。
- **口径注（2026-12-16 复核）**：Evolver-run calls 来自 `budget_ledger.json` 的 `n_requests`（预留口径，并非实发或计费数；Run A/B/D/E 累计含终评，v3/Run F 为所列运行阶段）（Run E v3 `results/livemath_v32/runE_v3_warm/run_data/run_20261207_161245/budget_ledger.json`=40,250；Run F `results/runF_evolution_tree/formal_run/run_20261209_153855/budget_ledger.json`=10,662；Run B `archive/20261202/outputs/fullrun_livemath/run_b/budget_ledger.json`=38,347 超限951；Run E `.../run_e/budget_ledger.json`=44,917 超限1,752）。SkillOpt 的 1,725 是**训练 + 评估**合计的旧估计：可核对下限为训练 `845`（`/data/zhuldz/skillopt/.../summary.json` 的 `token_summary._total.calls`）+ L2 eval `636`（`.../skillopt_L2_L3_test_results.json` `budget_final`）= **1,481**；ledger 记 "~1,089 training" 与 845 不符，差额无法从产物核实。Run A 15,640 / Run D 39,333 的账本原文件不在包内（仅 `docs/weekly_report_20261215.md` §4 + `memory/livemath-fullrun-launched-20261126.md` 有记录）。calls/pp 因此是**跨 run 口径的粗估**，含各自超限重试，不等同净模型调用。
- **证据**：上表成本列即权威数字（逐 run 见 EXPERIMENTS.md §3.3 与各 `budget_ledger.json`）。
- **证据边界**：Original Run E 账本累计 44,917 次预留（终评前 44,281 + 终评 636；另有 1,752 次预算拒绝），P0-D 的 1,481 是已知下限。calls/pp 仅可用于规划，不能据此推断等预算效率或确定倍数。Run F 账本 10,662 次、0 晋升。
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
- 表现：Pro: Evolver>SkillOpt；GLM: SkillOpt≫Routed>S₀；Flash（全量有效配对）: SkillOpt<S₀（0.7074<0.7244，仅描述性，未做配对显著性检验）。**但 Flash 上 Evolver vs S₀ = +2.68pp（p=8.0e-4）本身显著**——Evolver 的正收益来自其逐题救回（275救/201退），**独立于 SkillOpt 是否退化**；"Evolver>SkillOpt"与"Evolver>S₀"是两条独立证据，不能把前者归因为"仅 SkillOpt 有害"。（cap-300 子集为 val100，不可比，已不构成矛盾）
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
- 表现：Evolver ≈6,491 calls/pp（Original Run E）vs SkillOpt ≈205 calls/pp（下限口径）。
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

### 3.5.2 建议的一月研究计划（建议稿，不授权启动新真实 API）

> 性质：研究建议。任何真实 API run 须另行确认预算与授权（遵守 §六/§七：不启动新实验、不修改核心算法、不中断已有 run）。

**论文定位**：围绕"**简单核心 + 诚实边界**"——证明"在累积 skill 上做局部 patch + CI/效应量门控"是训练-free 进化的有效最小核心，额外的搜索复杂度（facet 树、多算子、持久化树）在本项目实测中未兑现增益；并以跨模型不一的证据反驳"单一方法 SOTA"叙事。

**优先级**：
- **P0（必须）**：① Minimal Evolver 等预算受控对照（math select71 + held-out test106，回答 Q5/Q2）；② LiveMath meta/non-meta 拆解（离线重算 cache，回答 Q1 边界/G）；③ 论文主表定稿（§3.3 表 + 共享基线 + 三模型矛盾，标不可复现历史）。
- **P1（有余力）**：同 skill 跨模型平移（Q4）；效应量门控的小 n 离线模拟；候选多样性诊断（读失败 trace）。
- **P2（放弃/推迟）**：再堆 expand/overlay/crossover（结构封死/0 采纳）；Run F 持久化树续跑（0 晋升、成本高）；GLM NB v2-full；在 GLM 上追平真 SkillOpt（除非 P1 意外可迁移）；强行统一 math 与 code 任务叙事；AIME24 +10 复现（原始证据缺失）。

**四周路线（仅第 3 周需新真实 API，且须另行授权）**：
1. 第 1 周（0 API）：meta/non-meta 拆解 + 主表定稿 + 读失败 trace 诊断候选多样性。
2. 第 2 周（0/极少 API）：实现 Minimal Evolver（删 facet 树/多算子，仅 G 上 facet_edit + CI/效应量接受 + held-out 终局选择），mock/单测通过。若实现与 Original 实质相同 → 以 Original 作 Minimal。
3. 第 3 周（需授权，建议预留 ~15k–30k calls）：Minimal vs Original vs SkillOpt 三臂、等预算、同 held-out（test106）。若预算不足只做 Minimal vs SkillOpt 两臂。
4. 第 4 周：跨模型平移（可选）+ 最终统计复核 + 写作 + 独立复读 + 冻结确认。

**如果只能做一件事**：Minimal Evolver vs Original vs SkillOpt 等预算三臂对照（held-out test106）——同时区分"复杂度贡献"与"效率"，若缩为两臂则做 Minimal vs SkillOpt。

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

### 3.9 当前痛点与下一步（三条主线速览）

> 本节是把散落在 §3.5（A–G）、§3.5.1（P1–P5）、§3.8 的痛点**收拢成一段可直接读的总结**，不引入新结论。每条区分**已知事实**与**待验证方向**（纪律见 §3.1 末"四类陈述"）。详细证据仍以各节与 `EXPERIMENTS.md` 为准。

**主线一：APPS-Plus 在多模型上"能超 S₀，但不够好、不一致"。**
- **已知**：GLM SkillOpt 最强；Pro 上 Evolver 显著胜 SkillOpt（+2.79pp, p=1.5e-4）但相对 S₀ 仅 +0.79pp 未显著；**Flash 上 Evolver +2.68pp（p=8.0e-4）显著超 S₀**，SkillOpt 点估计低于 S₀（描述性）。三模型排序矛盾，无统一赢家（§3.3.2–3.3.4、§3.5-A）。
- **为什么"不够好"**：① SkillOpt 的整段重写 + 无 CI 贪心，在大 n（2765）上拿净正更容易，Evolver 的 CI 门控在小 n 上过严（P2）；② 跨模型差异究竟来自搜索机制、被测模型敏感度，还是门控口径，未定（P3/Q4）。
- **下一步**：**Minimal Evolver vs Original vs SkillOpt 等预算受控 A/B**（held-out，回答 Q5/Q2，§3.5.2 P0①）；**mechbucket 改善等预算效率**（P2 实验在跑，未定论）；**同 skill 跨模型平移**系统化（P3）。

**主线二：Thinking 与截断——现已明确不全是"模型问题"，但"推理用 non-thinking、编辑 skill 用 thinking"的分工尚是待验证方向。**
- **已知**：早期"Thinking 不可用"是**字段写法 bug（`thinking.type`）+ 非流式**伪影，非模型行为（§3.3.6、§3.7、§3.4①）——客户端协议 / 服务端生效 / 实验表现**三层须分开**。截断在 thinking 模式下仍存在（V3.2 65 题 16 条 length、Flash k5 26 截断）。**防截断 skill 的主动进化属 tool mismatch，已裁决放弃**，trunc_gate 仅保留为 passive gate（§3.8）。
- **缺口（未做，仅为方向）**：现有 thinking 实验都只在**推理阶段**测可用性，**从未把"生成代码时关 thinking（non-thinking）、进化/编辑 skill 时开 thinking"这种双角色分工作为对照实验**。这是 §3.5.2 外一个**新的待验证方向**，目前**无任何实验证据**，不得当作结论；若要做，需在等预算下对照"单角色 thinking-on/off"与"双角色分工"，同时监控编辑侧截断率。
- **下一步**：先做**离线 feasibility**（现有 cache 能否拆出"编辑阶段 token/截断"信号），再决定是否值得一次授权 run。

**主线三：LiveMath 后续方向清楚；跨模型实验是主要空白。**
- **LiveMath 后续方向（已规划）**：① **meta/non-meta 拆解**（增益是否只在 meta 46 题；非 meta 60 题 CI 全跨 0，需更大 n/k 复验，P4/§3.5-G，可离线）；② **Minimal Evolver 等预算对照**（P1）；③ 候选多样性诊断（读失败 trace，§3.5-C）；④ CI/效应量门控在小 n 的替代（P2）。
- **跨模型（主要空白）**：LiveMath 正式结果**只在 DeepSeek-V3.2 上**。GLM-5.2 有**选择集正信号**（独立 S₀ 与失败池），但**测试集泛化未验证**（`docs/livemath-biweekly-report-20261215.md` §6：跨模型迁移的是搜索法、不是已进化文本）。**Flash/Pro 的 LiveMath 完整 S₀ 已具备但终局/独立测试未跑**。
- **下一步**：① 先把 GLM 的 LiveMath **选择信号推到独立测试集**（验证是否泛化）；② 再把同一冻结点 skill 在 Flash/Pro 上平移评测（区分"搜索法可迁移" vs "文本过拟合 V3.2"）。

---

## 4. 从哪里开始读（reviewer 路线）

推荐顺序：**README → EXPERIMENTS.md → ALGORITHM_MATH.md → ALGORITHM_APPSPLUS.md → RESEARCH_STATUS.md**（SECURITY_NOTES.md 按需）。

- **全貌（20 min）**：本 README §0/§3.1–§3.4 → `RESEARCH_STATUS.md`（RQ1–RQ8 可成立/不可 claim + 最新进展）。
- **结果/统计/成本（30 min）**：`EXPERIMENTS.md`（唯一权威表 + 4 案例研究）→ 原始产物 `results/`。
- **算法（40 min）**：`ALGORITHM_MATH.md`（math 逐行）→ `ALGORITHM_APPSPLUS.md`（code）→ 源码 `code/` + `process_evidence/issues/livemath_original_vs_redesign_20261209.md`。
- **实验原始数据**：`results/livemath_v32/`、`results/crossmodel_appsplus/{glm-5.2,pro,flash}/`、`results/runF_evolution_tree/`、`results/aime/`。
- **过程/根因（20 min）**：`process_evidence/rootcause/`、`process_evidence/issues/`。
- **痛点/可行性/下一步**：§3.5 本文件 + `RESEARCH_STATUS.md`（开放问题与 Stage 5 状态）。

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
├── README.md                    ← 本文件（主入口/索引）
├── ALGORITHM_MATH.md / ALGORITHM_APPSPLUS.md   ← 逐行算法（唯一权威）
├── EXPERIMENTS.md               ← 结果总表 + 案例研究（结果事实的唯一权威源）
├── RESEARCH_STATUS.md           ← 最新进展/开放问题/可行性（唯一权威）
├── SECURITY_NOTES.md            ← 安全/路径审计
├── MANIFEST.json                ← 34 实验（31 in-scope + 3 AIME excluded）+ skill hash + 撤回表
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

> 下表"12-15 快照"是打包时运行态；"12-16 复核"是 `pgrep` + 产物 mtime 核实后的终态。**12-16 时刻无实验进程在跑**（仅 jupyter-lab）；`running_experiments/` 文件仍是 12-15 快照。**12-23 18:00 复核**：当前有 Stage 5 SkillOpt Test 臂（GLM-5.2, test2765）与 Execution-Guided v2 P0（GLM Train）在运行，见顶部 12-23 进展补充。

| 任务 | 12-15 快照 | 12-16 复核（终态） |
|---|---|---|
| V3.2 S₀ 臂（select71, k=1, 32K, reasoning_effort=high） | 🟡 运行中 | ✅ **已算完**：66 行/65 qid（其中 202512:25 重复两次，去重后取末条），去重后 stop 49/length 16，硬 pass **14/65≈0.2154**（原 15/65 是重复行计入所致），ct 1,321,066。产物已打入 `results/thinking_3arm/v32_s0_65q_20261215/s0_results.jsonl`（与原始 `outputs/overnight_thinking_20261215/s0/s0_results.jsonl` 逐字节一致；完整 requests.jsonl 仍留原仓库） |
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
- **Flash SkillOpt**：全量 2765 下 SkillOpt(0.7074) 点估计低于 S₀(0.7244)（−1.70pp，**仅描述性**；包内 `flash_audit.json` 无 SkillOpt vs S₀ 的配对显著性检验，故不宣称显著）。原"cap-300 下 0.7033 > S₀ 0.58"其 S₀ 为 **val 100**（与 test2765 零重叠），非矛盾而是不可比子集（`results/README.md`、`flash_audit.json` 已记）。

## 9. 相对旧版（12-02）的变化

| 维度 | 12-02 版 | 本版（2026-12-16） |
|---|---|---|
| 主线 | 单链 patch 进化器 | **facet 树 + 持久化树**（但 §3.5 显示复杂机制无效） |
| LiveMath | Run A–E + SkillOpt | + Run F + 中间 skill 补评 + 共享基线更正 |
| 跨模型 | Pro −0.71pp（旧） | **Pro: Evolver ≈ S₀ > SkillOpt（+2.79 显著；三臂 +2.66）**；GLM 真排序更正 |
| Thinking | "Flash 全截断=推理太长" | **撤回**：字段 bug + 非流式 |
| 结构 | 散落 | 5 份核心 MD（README/ALGORITHM_MATH/ALGORITHM_APPSPLUS/EXPERIMENTS/RESEARCH_STATUS）+ SECURITY_NOTES + process_evidence/ + 离线复核 |

---

## 交付要求

- 回复放 `incoming/<YYYYMMDD>_<来源>/`。
- 每条意见标**证据等级**（事实/推断/假说）+ **审点归属**（A–G）+ **最小验证实验**。
- 已知问题（`process_evidence/issues/`、§8）中的不重复。
- 涉及"改变论文结论"请说明并给等价/替代叙事。

> 历史版本归档在 `archive/20261202/`。本版替换 2026-12-15 版；主文档化改写于 2026-12-16。12-24~27 增量见上（§3.3.8–3.3.10 与文末「12-24~27 增量更新」）。

# RESEARCH_STATUS.md — 科研问题状态总表

> 以科研问题（非时间流水）组织。每项回答：假设→设计动机→证据→可成立结论→替代解释→下一步。
> 证据标注：[已证实事实] / [描述性证据] / [合理假设] / [已被反驳] / [尚待验证]

---

## ⚠️ 2026-12-17 第三轮评审后的引用口径

- APPS-Plus 跨模型正式分数（GLM/Pro/Flash）均标 **「历史分数，待复核评分/材料绑定」**：D5 判题的 fn-call 路由在 native SkillOpt 接口下有暴露（round3 `judging/historical_impact.md`）。
- 第二轮「137 条 D5↔v2 翻转」归因已撤回（旧适配器污染）；第三轮正确重放（Val-only, n=861）为准。
- Flash Arm1 正式轨迹 = A/K/K（仅 iter1, `9cd6d602e4e6`）；Pro Evolved 正式技能 = Dec iter3（`06ed548f7126`，无 prompt 哈希收据）。
- 历史 Val 重判不计入 Test 主张。

## 🆕 2026-12-23 新增证据（本包正文快照仍为 12-16）

- **Stage 5 正式 v3 两轮（GLM-5.2, 337 Val）**：A1（局部条款 patch）R1 晋升 net=+16（`ccbf651f`）、R2 恢复候选 +9 未超 best；A0（全文重写）R2 晋升 net=+21（`399d041c`）。两臂最终 skill Val 配对差 −5 题，p=0.59 不显著；相对 S₀ 均正 net，真实回归均 29 题。
- **Stage 5 正式 Test 四臂完成（test2765, GLM-5.2, 同 v3 evaluator 契约, 12-23 21:38）**：S₀ 1607/2765 (0.5812)、A0 1657 (0.5993)、A1 1591 (0.5754)、**SkillOpt 1888/2765 (0.6831，1 题 infra → 共同有效集 2764)**。配对（n=2764）：**A0−S₀ +1.84pp [0.22,3.44] p=0.026 显著**；A1−S₀ −0.54pp p=0.54；**A1−A0 −2.39pp [−4.02,−0.76] p=0.0045 显著负**；SkillOpt−S₀ +10.20pp p=1.66e-31、−A0 +8.36pp p=3.74e-23、−A1 +10.74pp p=2.34e-35。SkillOpt 最强但每题 6035 tokens vs S₀ 1667。A0 有泛化收益；A1 的知识管理机制未带来优势且显著落后 A0；A1 的 Val 提升未迁移至 Test。**仅 GLM-5.2、单模型单协议，不能改写 §RQ8 跨模型结论。** 统计勘误（McNemar log 空间 + 共同有效集口径）见 `docs/update_20261227.md` §0 。
- **Mini Benchmark 冻结（0 API）**：800 题（`s0_only` 分层，dev 559 / verify 241 不相交），最差配对 p90 误差 2.26pp ≤ 3pp；调用节省 71.1%；`docs/mini_benchmark_report.md`。
- **Flash 原生 Thinking 研究（LiveMath test106, k=3）**：SkillOpt@32K ON +0.170 [0.107,0.239]、Evolver@32K ON +0.110 [0.044,0.176] 显著；增益集中于 Meta 46 题（Non-Meta 60 题 ≈0）；ON/OFF 交互 +0.044/+0.066（增强非替代）；截断只解释 17–28% 收益；64K 消除截断后 Meta +0.297 仍显著。详见 `docs/flash_thinking_research_report_skeleton.md`、`docs/skillopt_gain_audit_report_20261223.md`。
- **Execution-Guided v2（GLM-5.2, Train-only, 探索性, 12-24 完成）**：P0 96×2 E2 114/192 vs S₀ 119/192（−2.60pp [−9.38,+4.17]）、E2−E1 +1.56pp、E2−SkillOpt +3.65pp；多稿 48×2 E2−S₀ −6.51pp；未触发十轮。详见 `docs/appsplus_execution_guided_v2_results_20261223.md`。

## 🆕 2026-12-24~27 新增证据（逐项见 `docs/update_20261227.md`）

- **APPS-Plus 周末 A0fix-AR1（GLM-5.2, 12-26 完成，正式）**：父本 P=A0fix R1（`dafd3d69779d`）→ 诊断+修订 1 次 → AR1（`39bfe7c19d2e`, 5557 chars）。Gate337 236/337（net +29, 救回 54 回退 25）晋升；Mini559 361 vs P 347；**Test2765 全量 AR1 1728/2765=62.50%**（P 1705 / S₀ 1607 / A0 1657 / SkillOpt 1888/2764）。
  - **AR1−S₀ +4.38pp [+2.75,+5.97] p=2.2e-7 显著**；AR1−A0 +2.57pp p=0.0026 显著；**AR1−P +0.83pp [−0.80,+2.46] p=0.33 不显著**；**AR1−SkillOpt −5.82pp p=1.95e-12 显著落后**。
  - 诊断 P0「class Solution I/O 协议缺失」→ AR1 新增章节，但 260 道 class-Solution 题 AR1 3/260 vs P 2/260 **无收益**；逐条规则因果未隔离（Direct 合成未触发，Mini559 361 < 365）。
- **A2 操作保真知识选择（GLM, 12-24~25, 负结果）**：A0fix 共同修复 +3.94pp over S₀；**A2 失败**（Mini559 306 vs A0fix 347，−7.33pp）；A0fix-Extended R3/R4 gate 接受但 Mini559 344 低于 R1 347，池 R1 后饱和。
- **Flash Evolve v2（R）— 已降级为探索性**：R（父本=SkillOpt 赢家 `b6e74a10`）Val53 +0.1006 显著、test106 0.5629 vs 0.5252（+0.0377 CI 跨零，Meta +0.130 / Normal −0.033）；审计确认 **R 用 test106 错误模式做诊断（数据隔离违规）**，不作为正式结果。
- **Meta 标签审计**：`meta_set.json` 只有 test46 → 重分类 85 题（train 12 / val 27 / test 46）；**"Val53 全普通题 / R 不依赖 Meta" 已修正**（Val53 实为 27 Meta / 26 Normal，R 的 Val53 增益 84% 来自 Meta）。
- **Evolver-AR（严格 train18 诊断，负结果）**：AR1 67/159、AR2 75/159，均未超父本 E（`a650639fd7`）75/159 → 保留父本、停止搜索；不跑 Test106 / 消融。
- **截断统计 bug 修正**：`tf_global_v2_math.py` 题级 `truncated` 被末次样本覆盖 → 题级 bool 少计 14–24 题；正式表格改用 samples.jsonl 逐样本重建。
- **运行态（12-27）**：Pro Evolver 后台（PID 91404）；GLM 启动器 import 名已修；无其它活跃实验。

## 研究目标

**核心问题**：如何在不做模型参数梯度更新的前提下，通过优化上下文空间（prompt/skill）引导推理模型行为？

**方法**：evolver 产出 skill → skill 作为 system prompt 被推理模型消费 → 评测打分（pass rate + bootstrap CI）→ 反馈驱动下一轮进化。两条线：
- **数学线**（LiveMathBench）：DeepSeek-V3.2，facet 树进化，test106/select71 口径
- **代码线**（APPS-Plus）：Flash/Pro/GLM，SkillOpt 式整段重写 + Net/Soft/Routed 门控，test2765 口径

> 交付口径为上述两线。AIME 专属实验/结果/文档已移出审查焦点（原资产保留于仓库与包内，未删除，标记 `scope="excluded"`，见 `EXCLUDED.json`），仅作跨年旁注。

---

## RQ1：Skill 自进化能否显著优于固定 S₀？

**假设**：通过失败驱动的候选生成 + 配对门控，进化出的 skill 能在独立测试集上显著优于原始 S₀。

**证据**：
| 线 | 实验 | Δ vs S₀ | CI | 状态 |
|---|---|---|---|---|
| 数学 | Run B | +6.60pp | +1.26 | [已证实] 显著 |
| 数学 | Run E 原版 | +6.92pp | +0.94 | [已证实] 显著（预算超限1752次） |
| 数学 | LEAF2 | +8.18pp | +3.46 | [已证实] 显著（⚠️回顾择优） |
| 数学 | G₃ | +5.66pp | +0.63 | [已证实] 显著 |
| 代码 | Flash Evolver Arm1 | +2.68pp | — | [已证实] 显著 p=8e-4 |
| 代码 | GLM SkillOpt | +8.83pp | +7.12 | [已证实] 显著 |
| 代码 | GLM Routed | +4.67pp | +3.01 | [已证实] 显著 p=4.6e-8（但 < 真SkillOpt，注①） |
| 代码 | Pro Evolver | +0.79pp | −0.52 | [描述性] 不显著（仅持平S₀） |

**可成立结论**：在数学线（V3.2）和代码线（Flash/GLM）上，skill 自进化能显著优于 S₀。Pro 上仅持平。

**替代解释**：
- [合理假设] 数学界显著结果可能部分来自 k=3 采样噪声；共享基线配对显示 LEAF2/G₁/G₃ 两两 CI 跨 0，无法区分 → 单个 skill 的"最优"地位不稳固。
- [合理假设] GLM SkillOpt 的 +8.83pp 可能主要来自整段重写引入的新内容，而非"进化"过程本身。

**下一步**：补共享基线配对（decoupled eval，选评集剔除训练题）支撑数学线各 skill 的两两比较。

---

> **注①（2026-12-16，GLM 真臂口径澄清）**：GLM 四臂配对（`glm_all_pairs.json`，各以其 n_common 复算）：
> - 真 SkillOpt vs S₀ = **+8.83pp**（n2752，独立报告 `rq3c_paired_skillopt_vs_s0_FINAL.json`）
> - Routed vs S₀ = **+4.67pp**（n2761，p=4.6e-8）✅ 相对 S₀ 显著
> - Routed vs 真 SkillOpt = **−4.22pp**（n2748，p=1.7e-6）→ 真 SkillOpt 显著更好
> - Soft vs S₀ = −0.25pp（n2765，n.s.）
> - 排序：真SkillOpt(.686) > Routed(.645) > S₀(.596) ≈ Soft(.593)。
> 历史 "Routed +4.67 vs SkillOpt +8.83" 写法把两条不同基线（都对 S₀）并列，易误读为同一配对；已在此拆分。**旧结论"Routed > SkillOpt 显著"已撤销**（曾把 Soft 臂误标为 SkillOpt）。

## RQ2：Evolver 优于 SkillOpt 吗？

**假设**：facet 树 + 配对 CI 门控 + 持久化树的 Evolver 应优于简单的整段重写 + 贪心接受的 SkillOpt。

**证据**：
| 线 | 比较 | 结果 | 状态 |
|---|---|---|---|
| 数学 | Run E +6.92 vs SkillOpt +7.23 | Evolver 略低 | [已证实] 无优势 |
| 代码-Pro | Evolver vs SkillOpt 两两 +2.79 / 三臂 +2.66 | Evolver 显著胜(同向) | [已证实] p=1.5e-4 (两两 n=2689) |
| 代码-GLM | Routed(.645) vs 真SkillOpt(.686) −4.22 | SkillOpt 显著胜 | [已证实] p=1.7e-6 |
| 代码-Pro | SkillOpt −1.82 vs S₀ | SkillOpt 显著低于 S₀ | [已证实] p=0.015 |

**可成立结论**：**没有充分证据证明 Evolver 整体优于 SkillOpt。** Pro 上 Evolver 胜 SkillOpt，但 GLM 上 SkillOpt 远胜 Routed。SkillOpt 在 Pro 上甚至显著低于 S₀（逐题硬口径，共同有效对 n=2688，回归 218 > 救回 169；由 `verify/verify_offline.py` 从包内 `deepseek-v4-pro/.../_recover_20261214/` 复算）。结论因模型而异，无跨模型一致性。

**替代解释**：
- [合理假设] Evolver 的复杂机制（facet树/多参考/CI门控）在 n=71 下因统计分辨率不足而无法剪枝（12/12 KEEP-PARENT），而 SkillOpt 的贪心接受（无 CI 要求）更容易累积小改进 → 复杂度反而成为负担。
- [合理假设] Pro 上 Evolver 胜 SkillOpt 可能因为 Pro 基线高（0.797），SkillOpt 的整段重写在强模型上引入更多回归；而非 Evolver 算法本身更优（⚠️ Pro 上 Evolver 正式 v1 亦为整段重写，机制归因未经独立消融）。

**下一步**：Arm-Orig-lite 受控对照（单链 patch + 当前 G 参考 + 慢更新，关闭 expand/overlay/crossover），验证"单链累积 vs 分轴并行"假设 H。

---

## RQ3：门控口径（Net/Soft/Routed）如何影响进化轨迹？

**假设**：不同的晋升判据（hard net vs soft mean delta vs routed S₀-fail 救回）会导致不同的候选被接受，进而产生不同进化轨迹。

**证据**（Pro 三臂同候选对照，`pro-gate-causal-arm-20261209.md`）：
| 臂 | iter1 判定 | iter2 判定 | 机制 |
|---|---|---|---|
| A_net（rescue−regress） | 拒（net=−3） | 晋升（net=+2） | 全量评测，回归可观测 |
| A_soft（mean delta） | 拒（−0.0135） | 晋升（+0.0035） | 全有效对均值 |
| A_routed（S₀-fail 救回） | **接受**（+0.0679） | 晋升（+0.0684） | S₀-pass 复用cache，**回归不可见** |

**可成立结论**：[已证实] Routed 门控对回归**结构性盲目**——S₀-pass 题复用 cache 不调候选，故候选在这些题上的回归永远不可见。这使 Routed 恒更宽松（iter1 独晋升 net/soft 都拒的候选）。代码确认于 `tf_skill_optimizer_appsplus.py` L1030/L1055。

**替代解释**：
- [合理假设] Routed 的 +4.67pp（GLM）收益可能**主要来自不计算回归**而非真实救回提升。若计入 S₀-pass 上的回归，净收益可能大幅缩水。
- [尚待验证] A_resguard（rescue regression guard，Wilson 上界保护）在当前候选集合中无独立收益证据——P2 机制桶运行中。

**下一步**：在同一候选上同时报告 Net/Routed/Soft 三口径，量化 Routed 的"虚假收益"幅度。

---

## RQ4：全局晋升是否损害泛化？（叶 vs 全局）

**假设**：全局贪心晋升（G 链累积）可能过拟合 val，导致 test 退化；叶级技能更保守、泛化更好。

**证据**：
| 节点 | 身份 | test106 Δ | 说明 |
|---|---|---|---|
| G₃ | 全局（Iter1 HY） | +5.66 | 显著 |
| G₄ | 全局终点（Iter2 OC） | +0.94 | 退化（G₃→G₄ 跌4.7pp） |
| LEAF2 | 叶（Iter2 TP，从未成全局G） | +8.18 | 显著（回顾择优） |

[描述性证据] 唯一一次 OC 全局编辑让 non-meta 从 +2.22 跌到 −5.56。

**可成立结论**：[描述性证据] 观察到全局晋升可损害泛化，叶级技能未进入全局累积反而保留更高点估计。**但** [已被反驳部分] 共享基线配对（`common_paired/SUMMARY.json`）显示 LEAF2/G₁/G₃/G₄ 两两 CI 全跨 0 → "LEAF2 最好"在公平比较下**无法统计区分**，"叶优于全局"作为统计结论证据不足。

> **基线口径限定（2026-12-16）**：上表 test106 Δ 与各 midL2 实验的隐含 S₀ 各自不同（反推 G₁ 0.3491 / G₃ 0.3428 / LEAF1 0.3459 / LEAF2 0.3145 / G₄ 0.3428，均 ≠ 展示用的 0.3680），**不能逐题跨实验拼接**；`common_paired` 的 k1 与 k3（fresh 采样）对同一 skill 亦给出不同 Δ，**n=106 不足以"证明等效"**。跨方法比较（Evolver vs SkillOpt）须直接配对证据，当前**无** → 仅能说"无可证优势、亦无直接配对证据"。

**替代解释**：
- [合理假设] G₄ 退化可能因 g_lock bug（gate delta 相对陈旧 incumbent 而非干净 G₃→G₄），而非全局晋升本身的缺陷。
- [合理假设] LEAF2 +8.18 是回顾择优（从多个叶中选最好的），存在选择偏差。

**下一步**：decoupled eval（`select_exclude_train` 在 run_f.py 中实际未传 → 选评集含18训练题，需修复后重测）。

---

## RQ5：复杂机制（expand/overlay/crossover/树）是否不可替代？

**假设**：多算子（expand 新增模块 / overlay 拼接 / crossover 交叉 / 持久化树）比单链 patch 提供更大搜索空间，应贡献额外收益。

**证据**（数学线本周期，`livemath_original_vs_redesign_20261209.md`）：
| 机制 | 本周期采纳次数 | 贡献 |
|---|---|---|
| facet_edit (patch) | Run E v3: 43 evaluated, 0 promoted；原版 Run E: facet_edit 12 evaluated, 0 promoted | 主力算子，但原版未从 facet_edit 晋升 |
| expand | **原版 Run E 有 1 次 expand 晋升**（`Meta-Option Literal-Text Matching`，dev +9.39pp 下界 +1.88，`admitted=became_best=true`，最终 `best_skill_evolved.md` = S₀ + 该节）；v3：4 evaluated, 0 promoted | ⚠️ **修正**：旧表述「expand 0 采纳」「唯一被评估算子 facet_edit」不成立 |
| overlay | 原版 Run E 1 evaluated, 0 admitted；v3: 2 evaluated, 0 promoted | 0 |
| crossover | 0 次（donor val_ci>0 在 n=71 结构性封死） | 0 |
| 持久化树 | V1-V7 PASS | [工程验证] 无性能贡献 |
| Unified Select | Run F 1次 | 选出 LEAF2（=起点，无改进） |

**可成立结论**：[已证实] 在 Run E v3（Redesign，n=71）旧重跑与 Run F 中，expand/overlay/crossover **0 晋升**；crossover 因 donor 需 val_ci>0 在 n=71/k=3 下天然封死。但 **原版 Run E 的唯一晋升来自 expand（新增一节 Meta-Option 规则），其最终 skill 就是 S₀ + 该节**——因此「expand 无用」不成立（来自 12-16 Codex 评审复核，`evolver_log.json` iter1 `expand.admitted=true, became_best=true`）。

**替代解释**：
- [已被部分反驳] 「收益可能全部来自单链局部补丁」—— 原版 Run E 的 +6.92pp 来自 expand 一节（Meta-Option Literal-Text Matching），最终 skill = S₀ + 该节，不是累积补丁；该节正好对应 meta 子集（Meta-option 固定句式），与「增益集中在 meta 子集」一致。

**下一步**：Arm-Orig-lite（关闭 expand/overlay/crossover，只保留 patch + 慢更新）受控对照。

---

## RQ6：计算成本与收益是否匹配？

**证据**：
| 实验 | Calls | Δ vs S₀ | 成本效益 |
|---|---|---|---|
| SkillOpt P0-D | 1,481（下限；旧估 1,725） | +7.23pp | ≈205 calls/pp，最高效 |
| Run F | 10,662 | 0（12/12 KEEP） | 纯开销（0 晋升） |
| Run E 原版 | 44,917 | +6.92pp | ≈6,491 calls/pp |
| Run E v3 (Redesign 温启动) | 40,250 | +0.94pp（G4 skill 的 test106 增益，非 v3 新增） | v3 自 G4 温启动 0 晋升，无新增收益 |
| GLM SkillOpt | (训练) | +8.83pp | 高效 |
| GLM Routed | (训练) | +4.67pp | 中（< 真SkillOpt，注①） |

> **成本口径注（2026-12-16 复核）**：SkillOpt "1,725" 是旧估计，**可从产物核对的下限为 1,481** = 训练 845（`/data/zhuldz/skillopt/.../summary.json` `token_summary._total.calls`）+ L2 eval 636（`skillopt_L2_L3_test_results.json` `budget_final`）；ledger "~1,089 training" 与 845 不符。表格 calls 均为训练/搜索 `n_requests`（含超限重试），非净模型调用；calls/pp 为跨 run 粗估（训练/搜索成本与 SkillOpt 训练+评估成本范围不同，不可逐调用对齐）。v3 的 +0.94pp 是 G4 产出的 skill 在 test106 上的增益（636 L2 eval calls），**不是 v3 温启动搜索的新增收益**——v3 从 G4 温启动后 0 晋升。

**可成立结论**：SkillOpt（≈205 calls/pp，下限口径）是已完成 run 中单位增益成本最低的；Original 单链（≈6,491 calls/pp）高约一个数量级；Redesign v3 虽有温启动但 0 晋升、无新增收益，其 40,250 calls 是纯开销。Evolver 多候选×多轴在候选少时单候选成本高（856 calls/候选 vs Original 单链），大量开销花在 0 采纳的 expand/overlay/diag 上。

**下一步**：预算分配应从"多轴并行多候选"转向"单链少候选 + 慢更新"。

---

## RQ7：Thinking 可用性的真实根因？

**假设（旧，已撤销）**：Flash Thinking 全截断 = 模型对定理题的推理长度需求 >> 有限预算。

**证据**：
- [已证实] Flash 旧写法 `chat_template_kwargs.thinking` / `enable_thinking` 被网关**静默忽略**（实测同题3/3全截断32K）。
- [已证实] 正确开关 `thinking.type: enabled` + 强制流式 → Flash Thinking 真实流出、可结束、可评分（202512:25 stop, ct=8927, EM=1）。
- [已证实] GLM `enable_thinking` 同样被忽略；真实开关 `thinking.type`。
- [已证实] V3.2 `reasoning_effort=high` 能在真实题作答（14题10/14完成）。
- [描述性证据] 最难题 202602:41 即使 32K 仍 length 截断（reasoning 12.6万字符）。

**可成立结论**：[已证实] "Thinking 不可用"是**字段写法 bug + 非流式**的伪影，非模型行为。修好后 V3.2/Flash 均可用。最难题仍可能超预算，但这是预算问题非通道问题。

**替代解释**：
- [尚待验证] effort=5 是否真正进入最终渲染（客户端不可见，需部署方核验）。
- [尚待验证] Solver 条件下的 chat template / reasoning parser / stop-EOS 是否与 Optimizer 不同。

**下一步**：V3.2 Thinking 三臂正式实验（S₀/Evolver/SkillOpt，运行中）。

---

## RQ8：跨模型一致性？

**证据**：
| 模型 | Evolver vs S₀ | SkillOpt vs S₀ | Evolver vs SkillOpt |
|---|---|---|---|
| Flash | +2.68pp (显著) | −1.70pp (描述性↓，点估计 0.7074<0.7244；无包内配对显著性检验) | Evolver 胜 (+4.38) |
| Pro | +0.79pp (n.s.) | −1.82pp (显著↓) | Evolver 胜 (+2.79 两两 / +2.66 三臂) |
| GLM | SkillOpt vs S₀ +8.83pp (显著) | — | Routed −4.22 (SkillOpt胜) |

**可成立结论**：[已证实] **无跨模型一致性**。Flash/Pro 上 Evolver ≥ SkillOpt；GLM 上 SkillOpt >> Routed。SkillOpt 在 Pro 上显著有害，在 GLM 上显著有益。方法效果高度依赖模型，无法给出统一结论。

**替代解释**：
- [合理假设] 模型越强（Pro 0.797），整段重写（SkillOpt）引入的回归越多。注：Pro 上 Evolver 正式 v1 同样是**整段重写**（v2 增量补丁未启用、未在正式 run 使用），二者机制差异及"回归更多"的具体来源未经独立消融，不作确定性归因。
- [合理假设] GLM 上 SkillOpt 的巨大收益可能因 GLM 对 system prompt 格式敏感，整段重写恰好命中有效格式。

**下一步**：分析各模型上救回/回归的题类分布，定位"为什么 GLM 受益而 Pro 受害"。

---

## 证据限制与交付风险（阅读结论前必读）

### 阻塞"端到端可复现"（非本包可解）
- **B1 生成端不可复现**：所有分数依赖真实推理模型 API + 权重，包内无 → 审阅者只能核"统计正确 + 源码可读 + 算法可读"，**不能核"重新跑得出同样结论"**。目标应定位为"内部自洽 + 证据等级标注正确"，而非"完整可复现"。
- **B2 部分原始 response 不在包**：Flash Arm1/S₀ 的 chunks 仅存 `response_chars`（`flash_audit.json`），历史 response 不可还原；V3.2 S₀ 65 题 `s0_results.jsonl` 已入包（逐字节一致）但完整 `requests.jsonl`、AIME 原始仍在包外；Run F `7ee64290ce` 部分门控字段为 null。→ 只能复核统计表，不能逐题重判。

### 影响结论但不阻塞
- **N1 口径不纯**：Run F `select_exclude_train` 未启用（选评集含 18 训练题）；LEAF2 +8.18 是回顾择优；共享基线后 CI 跨 0 → "哪个 skill 最好"不可主张。
- **N2 Routed +4.67 的归因**：可能是"不计算回归"的虚假收益（P3），故 GLM 排序须理解为"Routed 在**宽松口径**下 +4.67，但 < 真 SkillOpt"。
- **N3 v3/Redesign 负结果**：40,250 calls、0 晋升、无新增收益（+0.94pp 为 G4 skill 的 test106 增益，非 v3 新增）——详见 RQ6。
- **N4 并发 Stage 5 产物**：Stage 5 APPS-Plus 离线准备（用户 12-16 独立进行）文档级稳定产物已作**只读快照**归档至 `progress/stage5_appsplus_20261216/`（字节未改、不进 MANIFEST experiments），在途脚本与新 memory 未纳入。其自身结论为 **"离线 GO / 付费 NO-GO"**——详见下方 Stage 5 状态。

### 不可恢复历史（保留标注，不补造）
- SkillOpt ledger 旧哈希 `94031ea359d` 不可逐字节再现 → 以 `best_skill.md` md5 `785ad8170f2a` 为准。
- 12-02 版 Pro −0.71pp 旧口径、AIME24 原始数据、GLM NB 中断产物——保留标注。
- 工作树异常：GLM `arm_skillopt_test_cache.json`（RD，内容与 `soft_test_cache.json` 逐字节相同，丢弃安全）；Pro `skillopt_test_cache_recovered.json`（D，与 HEAD 相同，无影响）。均保留原状待用户确认，未自行 restore/commit。

## Stage 5 真实完成状态（2026-12-16）

- **范围**：APPS-Plus 在 Stage 5 的扩容/功效/预注册准备（`progress/stage5_appsplus_20261216/`）。
- **结论：离线准备 GO、付费正式运行 NO-GO（尚未启动）**。即在包内已完成合约、功效与预注册文档/夹具，但**未调用付费 API、无可报告的新正式结果**；不作为本包任何结论的依据。快照为冻结时点只读副本，详见该目录 `README_SNAPSHOT.md`。

---

## 总结：当前能 claim 什么，不能 claim 什么

**能 claim**：
1. Skill 自进化在数学线（V3.2）和代码线（Flash/GLM）能显著优于 S₀ [强证据]
2. Routed 门控对回归结构性盲目 [已证实，代码确认]
3. Thinking 不可用是字段 bug [已证实]
4. 复杂机制（expand/overlay/crossover）在本周期无贡献 [已证实]
5. 全局晋升可损害泛化（观察），但"叶优于全局"统计证据不足 [描述性]
6. APPS-Plus A0fix-AR1 在 Test2765 显著优于 S₀（+4.38pp, p=2.2e-7）与 A0（+2.57pp, p=0.0026）[已证实，12-26]
7. 截断率须从 samples.jsonl 重建（题级 bool 被末次样本覆盖，少计 14–24 题）[已证实，12-24]

**不能 claim**：
1. ❌ Evolver 优于 SkillOpt（跨模型方向不一致）
2. ❌ "LEAF2 是最优 skill"（共享基线无法区分）
3. ❌ 复杂机制（树/多算子）有性能贡献（仅工程验证）
4. ❌ Thinking 根因完全确定（部署侧参数生效待验）
5. ❌ 方法有跨模型一致性
6. ❌ AR1 显著优于 A0fix R1（+0.83pp, p=0.33 不显著）或缩小与 SkillOpt 差距（仍 −5.82pp）
7. ❌ "Val53 全普通题 / R 不依赖 Meta"（已修正：27 Meta / 26 Normal，R 增益 84% 来自 Meta）
8. ❌ R（Evolve v2）的 test106 结果是无偏泛化（test106 诊断泄漏，探索性）
9. ❌ A2 操作保真知识选择有效（Mini559 −7.33pp）或 Evolver-AR 有增益（均未晋升父本 E）

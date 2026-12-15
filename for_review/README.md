# for_review — Skill 自进化框架实验交付包（版本 2026-12-15）

> 本包反映 **2026-12-08 之后** 的项目最新现状。旧版（2026-12-02）已归档至 `archive/20261202/`。
> 审阅入口：本 README → `results/`（正式实验数据）→ `process_evidence/`（根因分析与问题）→ `code/`（最新源码）→ `paper_results/`（论文精选）。

---

## 0. 一句话现状

12 月第二周主线从「单链 patch 进化器」转向 **facet 树 + 持久化进化树（Evolution Tree）**：发现**叶级技能（LEAF2, test106 +8.18pp）远优于全局终点 G₄（+0.94pp）**，据此推出 Run F 持久化树与终局统一择优。正式对照中 Evolver 多条线在 LiveMath test106 上显著优于 S₀（Run B +6.60, Run E +6.92, G₃/LEAF1/LEAF2 显著），但**与 SkillOpt（+7.23pp）没有可证明的优势**。跨模型（APPS-Plus 代码题）上，**Pro: Evolver ≈ S₀ > SkillOpt**（Evolver 显著胜 SkillOpt +2.79pp），**GLM: SkillOpt > Routed > S₀**（修正后 routed 并非最强）。Thinking 可用性经多轮排查定位为**字段写法 + 非流式**问题（非模型行为），V3.2 Thinking 三臂正式实验启动中。

---

## 1. 核心结论总表（按口径严格区分）

> ⚠️ **三套题集绝不混用**：test106（LiveMath 独立测试，k=3）≠ select71（LiveMath 选择集，含 18 训练题）≠ APPS-Plus test2765（代码题）。每行已标口径。

### 1.1 LiveMath × DeepSeek-V3.2（test106, k=3, paired vs S₀）

| 方法/Run | 通过率 | Δ vs S₀ | 95% CI 下界 | 性质 | verdict |
|---|---|---|---|---|---|
| S₀ (68571cb2a6) | 0.3680 | — | — | 基线 | — |
| Run A | 0.4057 | +3.77 | −1.57 | 正式 | 不显著 |
| **Run B** | 0.4025 | **+6.60** | **+1.26** | 正式 | **显著** |
| Run D | 0.3774 | +2.52 | −2.20 | 正式 | 不显著 |
| **Run E 原版** | 0.4151 | **+6.92** | **+0.94** | 正式 | **显著**（预算超限 1752 次） |
| **SkillOpt P0-D** | 0.4214 | **+7.23** | **+0.63** | 正式 | **显著** |
| G₁ (987b) | 0.3805 | +3.14 | −2.52 | 正式(升) | 不显著 |
| **G₃ (d60b)** | 0.3994 | **+5.66** | **+0.63** | 正式 | **显著** |
| G₄ (cbab, 终点) | 0.3522 | +0.94 | −4.40 | 正式(终点) | 不显著 |
| **LEAF1 (89c7)** | 0.4025 | **+5.66** | **+0.31** | 叶晋升 | **显著**（回顾测） |
| **LEAF2 (0c05)** | 0.3962 | **+8.18** | **+3.46** | 叶晋升 | **显著**（⚠️ 回顾择优） |
| Run F (Best=LEAF2) | 0.3192 | — | — | select71 | 探索（12/12 KEEP） |

**当前是否有充分证据证明 Evolver 优于 SkillOpt？没有。**
- 点估计：Original Run E +6.92 < SkillOpt +7.23（Evolver 略低）。
- 共享基线配对（`livemath_common_paired_20261209`）显示 k=3 下 LEAF2/G₁/G₃/G₄ **两两 CI 全跨 0**，"LEAF2 最好"在公平比较下**无法区分**。
- 证据边界：只能说「Evolver 显著优于 S₀」+「叶级技能持续优于全局终点」；**不能说 Evolver > SkillOpt**。

### 1.2 APPS-Plus 跨模型（test≈2765, 代码题, thinking-off, paired）

> ⚠️ **2026-12-15 关键更正**：此前"GLM Routed > SkillOpt 显著"已**撤销**——根因是下游把 Soft 臂误标为 SkillOpt。真实排序见下。

**GLM-5.2**（n≈2752, McNemar exact + bootstrap 5000, seed42）：

| 配对 | Δ(pp) | 95% CI | p | verdict |
|---|---|---|---|---|
| **SkillOpt(真) vs S₀** | **+8.83** | [+7.12, +10.54] | 6.6e-24 | **strong** |
| SkillOpt(真) vs Soft | +9.08 | [+7.34, +10.86] | 1.6e-22 | strong |
| Routed vs S₀ | +4.67 | [+3.04, +6.37] | 4.6e-08 | strong |
| **Routed vs SkillOpt(真)** | **−4.22** | [−5.93, −2.51] | 1.7e-06 | **strong（routed 更低）** |
| Soft vs S₀ | −0.25 | [−1.88, +1.37] | 0.80 | n.s. |

→ GLM 排序：**SkillOpt(.686) > Routed(.645) > S₀(.596) ≈ Soft(.593)**

**DeepSeek-V4-Pro**（n≈2689）：

| 配对 | Δ(pp) | 95% CI | p | verdict |
|---|---|---|---|---|
| **Evolver vs SkillOpt** | **+2.79** | [+1.38, +4.20] | 1.5e-04 | **strong** |
| Evolver vs S₀ | +0.79 | [−0.52, +2.13] | 0.28 | n.s.（仅持平 S₀） |
| SkillOpt vs S₀ | **−1.82** | [−3.27, −0.37] | 0.0146 | **显著↓** |

→ Pro 排序：**Evolver(.805) ≈ S₀(.797) > SkillOpt(.777)**。Evolver 在 Pro 上显著胜 SkillOpt，但仅与 S₀ 持平。

**跨模型信号**：门控口径决定净正与否——routed（hard S₀-fail 救回）有效，soft（全有效对 mean delta）无效；Pro 上 SkillOpt 甚至显著低于 S₀。详见 `results/crossmodel_appsplus/`。

### 1.3 GLM-5.2 LiveMath 跨模型（select71, 进行中）

| 阶段 | skill | Δ vs L(锁定G) | CI | 状态 |
|---|---|---|---|---|
| S₀ (12-14 正式) | 68571cb2a6 | 0.1878 (40/213) | — | 基线 |
| iter1 OC | 6008d2b722 | +0.216 | +0.136 | EVALUATED |
| iter1 OC | eb8a8776ee | +0.178 | +0.080 | EVALUATED |
| iter1 OC | 89569bb09d | +0.108 | +0.033 | EVALUATED |
| iter1 OC | 5c64e0f101 | +0.028 | −0.033 | EVALUATED |
| iter2 | — | — | — | **运行中**（见 §6） |

→ **LiveMath 上尚无独立于 V3.2 的跨模型正向进化结果**（GLM 进化 run 仍在跑）。

---

## 2. 三个核心科研发现

**F1. 全局晋升损害泛化，叶级技能更优**（证据强，研究价值高）。
G₃ +5.66 → G₄ +0.94（唯一一次 OC 编辑让 non-meta 从 +2.22 跌到 −5.56）。LEAF2 +8.18（CI +3.46）从未成为全局 G。但共享基线配对下 LEAF2/G₁/G₃ 无法区分，作为"叶优于全局"的统计结论需 decoupled eval 支撑（当前 `select_exclude_train`/`probe_split` 在树模式下被忽略，属已知缺陷）。

**F2. 形式更简单的 Original 式全链 patch 与复杂 facet 树打平或更好**（中等证据）。
多算子的 v2/v3 全 0 晋升；Original Run E +6.92。expand/overlay/crossover 在本周期**一次都没被采纳**（crossover 因 donor 需 val_ci>0 在 n=71 下天然封死）。支撑"做减法"叙事，但尚无 Arm-Orig-lite 的受控对照。

**F3. "Thinking 不可用"是字段写法 + 非流式的伪影**（强证据，最新）。
GLM `enable_thinking` 被忽略；Flash 旧写法 `chat_template_kwargs.thinking` 被忽略；正确开关是 OpenAI 风格 `thinking.type`（enabled/disabled）+ 强制流式。修好后 Flash Thinking 真实流出、可结束、可评分。V3.2 用 `reasoning_effort=high` 亦能在真实题作答。

---

## 3. 算法版本演进（12-08 后）

| 版本 | 核心设计 | 实验结果 | 状态 |
|---|---|---|---|
| Original Evolver | 单链 K patch vs 当前 G，慢更新 consolidate | Run E +6.92(test106) | LiveMath 搜索弃用；仍是 APPS-Plus 线 |
| Run E v2 (Full Redesign) | facet 树 + 全算子 + paired_rescore | LEAF2 +8.18(叶), G₄ +0.94 | 代码为 `runf_lib` 基底 |
| **Run F** | 搜索冻结 + **持久化 Evolution Tree** + Unified Select | 12/12 KEEP, Best=LEAF2 (select71 0.3192) | **当前工程实现** |
| v2-full 跨模型 | 重开全部算子 + 逐模型 S₀ | GLM iter1 多候选 +Δ, iter2 运行中 | 在跑 |
| Thinking 适配 (12-15) | 记录 reasoning + 32768 + probe 子集 | V3.2 S₀ 臂运行中 | **未冻结** |

**相对 SkillOpt 的实质区别**：SkillOpt = 整段 skill 直接重写 + 贪心净提升接受；Evolver = 分轴多候选 + bootstrap CI 竞争 + 持久化树 + 独立 Unified Select。**设计复杂化源于：每一处失败都加一个 flag，而非解决"选择"或"分辨率"。**

---

## 4. 从哪里开始读（reviewer 路线）

### 建立全貌（20 min）
1. **本 README**（§1 结论总表 + §2 发现）
2. `docs/weekly_report_20261215.md` — 两周科研进展周报（最权威现状总表）
3. `paper_results/README_weekend_20261214.md` — 周末证据总表（严格口径区分）

### 审点 A：LiveMath 主实验（30 min）
4. `results/livemath_v32/` — Run A–E + 中间 skill 补评 + SkillOpt 结果 JSON
5. `results/runF_evolution_tree/` — Run F 持久化树 + 12 候选 + 终局择优
6. `skills/` — S₀/G₁/G₃/G₄/LEAF1/LEAF2 全文 + 进化树 blobs
7. `process_evidence/issues/livemath_original_vs_redesign_20261209.md` — Original vs Full Redesign 算法对比（核心研究假设）

### 审点 B：跨模型 APPS-Plus（25 min）
8. `results/crossmodel_appsplus/` — GLM/Pro 配对报告 + 缓存
9. `process_evidence/issues/cross-model-summary-correction-20261214.md` — 跨模型结果更正（"routed>SkillOpt" 撤销的根因）
10. `process_evidence/issues/pro-gate-causal-arm-20261209.md` — Pro 门控因果三臂（net/routed/soft 分歧机制）

### 审点 C：Thinking 可用性 + 三臂（25 min）
11. `process_evidence/rootcause/flash_thinking_verified_20261214.md` — Flash Thinking 字段 bug 定位（决定性发现）
12. `process_evidence/rootcause/phase3_thinking_usable_conclusion_20261214.md` — 第三阶段结论（含用户纠正后的严谨表述）
13. `process_evidence/rootcause/glm_thinking_field_bug_20261214.md` — GLM `enable_thinking` 被忽略
14. `results/thinking_3arm/` — V3.2/GLM/Flash Thinking 可用性证据 + 三臂基础设施
15. `running_experiments/` — 当前运行中实验登记（V3.2 S₀ 臂 / GLM NB / Pro）

### 审点 D：代码 vs 设计（40 min）
16. `code/runf_lib/skill_evolver_math_f.py` — Run F 主 evolver（facet_tree + 持久化树接线）
17. `code/runf_lib/tf_global_v2_math.py` — 评测后端（eval_paired / eval_on + 双字段 reasoning 捕获）
18. `code/evolution_tree.py` — 持久化树核心模块（不可变节点 + 事件流 + Fork/Resume/Rollback）
19. `code/run_f.py` — Run F 入口（Fresh/Fork/Resume/Unified Select）
20. `code/test_runF_acceptance.py` — V1–V7 验收测试
21. `code/rescue_regression_guard.py` — 回归保护机制（新）
22. `configs/` — 跨模型配置（已脱敏）

---

## 5. 包结构

```
for_review/
├── README.md                          ← 本文件（审阅入口）
├── archive/20261202/                  ← 旧版（12-02，不必逐份审）
│
├── code/                              ← 最新源码（2026-12-15，含所有已知修复，已脱敏 key）
│   ├── runf_lib/                      ← Run F 进化器基底（冻结于 commit cabf910 派生）
│   │   ├── skill_evolver_math_f.py    ← Run F 主 evolver（含持久化树接线）
│   │   ├── skill_evolver_math.py      ← Run E v2 evolver（非 E 版基底）
│   │   ├── tf_global_v2_math.py       ← 评测后端（eval_paired/eval_on + 双字段 reasoning）
│   │   ├── budget_guard.py            ← 预算护栏（HTTP 计数 + 墙钟硬停）
│   │   ├── evolution_tree.py          ← 持久化树（不可变节点 + 事件流）
│   │   ├── facet_library.py           ← facet 定义库
│   │   └── gate_trace.py              ← per_item_delta 落盘
│   ├── run_f.py                       ← Run F 入口（Fresh/Fork/Resume/Unified Select）
│   ├── evolution_tree.py              ← 顶层副本
│   ├── rescue_regression_guard.py     ← 回归保护机制
│   └── test_runF_acceptance.py        ← V1–V7 验收
│
├── results/                           ← 正式实验结果数据
│   ├── livemath_v32/                  ← LiveMath × V3.2 主实验
│   ├── crossmodel_appsplus/           ← APPS-Plus 跨模型（GLM/Pro 配对）
│   ├── runF_evolution_tree/           ← Run F 持久化树产物
│   └── thinking_3arm/                 ← Thinking 三臂证据
│
├── process_evidence/                  ← 过程证据与问题记录
│   ├── rootcause/                     ← 根因分析（Flash/GLM Thinking 字段 bug 等）
│   └── issues/                        ← 问题清单与算法对比
│
├── skills/                            ← Skill 全文 + 血缘
├── paper_results/                     ← 论文精选结果包（含 skill 全文 + 结果 JSON）
├── configs/                           ← 跨模型配置（已脱敏）
├── running_experiments/               ← 当前运行中实验登记
└── docs/                              ← 周报 + 关键设计文档
```

---

## 6. 当前运行中实验（2026-12-15，快照时刻）

> 这些实验**正在运行**，结果尚未冻结。详见 `running_experiments/`。**勿中断**（进程见登记表 PID）。

| 任务 | 状态 | 当前结果 |
|---|---|---|
| V3.2 S₀ 臂（select71 全量, k=1, 32K, reasoning_effort=high） | 🟡 运行中（每请求 ~100-250s） | 进行中 |
| V3.2 Evolver smoke2（train_n=2, probe=55） | 🟡 运行中 | 修复 stage/skill_hash 记录后重跑 |
| GLM-5.2 NB 正式 v2-full（PID 108514） | 🟡 运行中（25.7h+） | iter1 4 候选 +Δ，iter2 facet 轴运行中 |
| Pro evolver（PID 65519） | 🟡 运行中 | train-n=70, iters=1 |

**事故教训**（`process_evidence/issues/long-running-runs.md`）：2026-12-14 GLM NB 正式 run 曾因宿主机中断静默死亡（gate_trace 仅 4 行），无人发现。此后所有长任务必须登记并定期核验。**用户 12-15 决定不再重跑 GLM NB 正式 run**（Thinking 线已转移至 V3.2）。

---

## 7. 已知问题与口径铁律

### 口径铁律（引用数字前必读）
1. **test106 ≠ select71 ≠ APPS-Plus test2765** — 三套题集绝不混用。
2. **LEAF2 +8.18(test106 历史) ≠ LEAF2 0.3192(select71 RunF)** — 同一 Skill 不同测集，引用须标测集。
3. **LEAF2 的 +8.18pp 是 test106 历史补评，非 Run F 重新测试**；Run F 只用 select71 择优。
4. **DeepSeek-V3.2 ≠ GLM-5.2 ≠ Flash V4.1** — 模型不同。
5. **"routed > SkillOpt" 已撤销**（Soft 误标为 SkillOpt）；GLM 真排序 SkillOpt > Routed > S₀。
6. **SkillOpt P0-D skill hash**：ledger 记 `94031ea359d`（JSON cand_md5），文件 md5 `785ad8170f2a`（7333 字节）——论文引用前须统一 hash 方法。

### 已知缺陷（代码层）
- `--select_exclude_train` / `--probe_split` 在 `--facet_tree` 下**被忽略**（选评集始终等于训练重叠集）→ F1 统计结论需 decoupled eval。
- B7–B11 晋升语义修复：helper 已回归，**主循环未验**（open / 冻结）。
- Prune（模块删除）仅在 E 版实现，非 E 版（Run F 基底）不存在。
- 无自动化验收测试套件（V1–V7 仅 Run F 工程层 PASS，算法层无）。

详见 `process_evidence/issues/`。

---

## 8. 相对旧版（12-02）的主要变化

| 维度 | 12-02 版 | 12-15 版（本包） |
|---|---|---|
| Evolver 代码 | `skill_evolver_math.py`（非 E 版） | **`runf_lib/`**（Run F：持久化树 + Unified Select） |
| LiveMath 结果 | Run A–E + SkillOpt | + Run F 持久化树 + 中间 skill 补评 + 共享基线配对更正 |
| 跨模型 | Pro −0.71pp（旧口径） | **Pro: Evolver ≈ S₀ > SkillOpt（+2.79 显著）**；GLM 真排序更正 |
| Thinking | "Flash Thinking 全截断 = 模型推理太长" | **撤销**：字段写法 bug + 非流式；修好后可用 |
| 过程证据 | 散落 memory/docs | 集中 `process_evidence/`（根因 + 问题 + 更正记录） |
| 旧内容 | — | 归档至 `archive/20261202/` |

---

## 交付要求

- 回复放 `incoming/<YYYYMMDD>_<来源>/`。
- 每条意见标**证据等级**（事实/推断/假说）+ **审点归属**（A/B/C/D）+ **最小验证实验**。
- 已知问题（`process_evidence/issues/`）中的不用重复。
- 涉及"改变论文结论"请明确说明并给出等价/替代叙事。

---
> 历史版本归档在 `archive/20261202/`。本版替换 2026-12-02 版。

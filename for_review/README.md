# for_review — Skill Self-Evolution 实验交付包（版本 2026-12-02）

## 👉 Codex / Gemini 请看这一段：这次审什么

前两次 codex 审查（9/17、9/24）审了算法设计层面；11-25 版审了 CI 门控过严问题。
这次交付两件**新事实**，需要外部判断这两件事各自该怎么解释，以及它们合在一起对论文结论意味着什么。

### 🚨 审点 1（核心）：DeepSeek-V4-Pro 进化效果低于 S₀ 基线 — 为什么？

**事实**：
| 指标 | 值 |
|------|-----|
| 模型 | DeepSeek-V4-Pro (thinking mode) |
| 数据集 | APPS-Plus (capped seed42), test 2765 题 |
| S₀ (baseline system prompt, 1796 chars) hard_rate | **0.7982** (2141/2689, 76 missing) |
| Arm1 (3 轮进化, 3494 chars) hard_rate | **0.7911** (2131/2707, 58 missing) |
| 有效配对 (common) | 2676 题 |
| Arm1 净增益 | **−19 题 (−0.71 pp)** |
| 救回 (S₀ fail → Arm1 pass) | 166 |
| 回归 (S₀ pass → Arm1 fail) | **185** |
| McNemar 双侧 p | **0.337** (不显著) |
| CI (net gain rate) | **[−2.11 pp, +0.70 pp]** |
| 缺失敏感性边界 | 最坏 −3.91 pp / 最好 +2.53 pp (基本 CI 都跨 0) |
| **arm1_test rq3c paid_report + bfs** | `outputs/rq3_pro_arm1_analysis/rq3c_paired_report.json` |
| **arm1_test rq3c paid_report + bfs** | `outputs/rq3_pro_arm1_analysis/rq3c_missing_sensitivity.json` |

**进化轨迹 (val gate)**：
| Iter | Val Δ (L1 门) | Val Pass | 接受? |
|------|---------------|----------|--------|
| 1 | +0.930 | 0.7883 | ✅ (ACCEPTED) |
| 2 | +0.861 | 0.7617 | ❌ |
| 3 | +0.879 | 0.7800 | ❌ |
| Baseline val | — | 0.6083 | — |

> val S₀ = 0.6083 vs test S₀ = 0.7982 → val 和 test 非同分布 (约 19pp gap)。
> val 上 iter1 +18pp 被接受，但 test 上倒赔 −0.71pp → 经典 val 过拟合信号。
> 详细轨迹: `outputs/rq3_pro_arm1_analysis/tf_run_log.json`

**我们自己的失效分析 (0 API, exploratory)**：
见 `memory/pro-failure-analysis-p0-20261128.md`，核心发现：
1. 回归题 185 道中 93.5% 是普通逻辑错 (wrong answer / nonzero rc)，**无** "过约束" 型签名 (EmptyCode=0, NoTests=0)
2. 救回按 S₀ 失败类型高度分层：S₀ `NameError: Solution 未定义` 题救回率仅 **0.101** vs S₀ 逻辑错题救回率 **0.345–0.571**
3. 回归题面长度 1.18× 保持集的题长 → 最难的一批题
4. 训练池仅 21 题 (Pro S₀ 真实失败 17 + 4 infra 混入) → 条款级归因不可行

**对照数据（为什么说 Flash 正面、Pro 负面）**：

| 模型 | 方法 | hard_rate | Δ vs S₀ | p | 数据集 |
|------|------|-----------|----------|---|--------|
| Flash | SkillOpt (LLM 文本优化) | 0.7033 (best) vs 0.6933 (S₀) | **+1.0 pp** (n=300) | 0.72 (不显著) | appsplus capped |
| Flash | Evolver Arm1 (facet_tree) | — | **+2.68 pp** (2765 题) | **8e-4** | appsplus full |
| **Pro** | **Evolver Arm1 (facet_tree)** | 0.7911 vs 0.7982 | **−0.71 pp** (2676 题) | **0.34** | appsplus full |

→ Flash SkillOpt (LLM 驱动) 基本是噪声 (+1pp)，但 Evolver (facet_tree) 拿到了显著正收益 (+2.68pp)。
→ 同一 Evolver 在 Pro 上拿到 −0.71pp — 是模型更强导致天花板效应，还是 Pro 的 val/test gap 破坏了 gate 选择？
数据：`outputs/appsplus_skillopt_flash/`, `outputs/appsplus_evolver_flash/`, `outputs/appsplus_static_s0_2765/`

**研究线状态**：`memory/pro-research-line-20261130.md` 将 Pro 结果"定案"为当前 Evolver 版本的实验结果（如实保留），但 Pro 上的算法研究**未结束**。D3 接口自包含问题是当前突破口。

**我们需要你判断的**：
- 这个 −0.71pp 是该被理解为 "skill 自进化在强模型上无正向效果 (方法局限性)"，还是 "方向对但实现有已知瓶颈，修完后可再测"？
- val (100 题, pass=0.608) vs test (2765 题, pass=0.798) 的 19pp gap 是否构成系统性偏误？它还意味着 gate 的 val 信号对更强模型是否完全不可信？
- 训练仅 21 题 — 这是否是该方法的致命 bottleneck（即好的 skill 需要大量失败案例才能蒸馏），还是 evolver 设计维度 (pool/重采样) 可以弥补？

---

### 🚨 审点 2：LiveMath 新数据 — smoke 失败后 full run 仍未突破

**LiveMath 实验线时间线**：

| 阶段 | 日期 | 结果 |
|------|------|------|
| **旧饱和结论** (AIME 移植到 LiveMath, train=18) | 2026-09 | AUC 统计不显著, 转 AIME-only 方向 |
| **Smoke R2** (6 新机制移植, n=18, V3.2, 2 轮) | 2026-11-25 | 6 候选全部 CI 跨零, 0 晋升 → `outputs/livemath_smoke_r2/` |
| **Run B** (全 6 轮, n=20, V3.2, 799 道) | 2026-11-27 | iter2 仅 OC 晋升 (其他 slot 全饿死), expand 零触发 |
| **Run C** (跨轴继承 ON, V3.2, 6 轮) | 2026-12-01 | 6 轮全 0 晋升, overlay/expand admitted=0, 仅 facet_edit fight 但无突破 |

**Run C 数据**：
| 指标 | 值 |
|------|-----|
| S₀ baseline pass | 0.2113 (21.1%, LiveMath MCQ 是 选项多选, pass 瓶颈低) |
| 6 轮总候选 | facet_edit 18 / overlay 6 / expand 6 / crossover 0 |
| admitted (过 facet_group_admit) | facet_edit 17 / overlay 0 / expand 0 |
| **promoted** | **0** (全部 6 轮无晋升) |
| best_skill | S₀ 不变 |
| 预算 | 60000 calls / 36h wall; 未耗尽 (正常完成) |
| 数据 | `outputs/fullrun_livemath/livemath_runc_evolver_log.json` + `livemath_runc_archive_final.json` |

**已知根本障碍**：
- **meta-option 捷径**：LiveMath MCQ 中 "a stronger result can be proven" 选项 100% 正确，任意 skill 候选失败几乎全部归因 `Meta-options:8`。不删此捷径，信号被淹。
- **S₀ 基线低 (21.1%)**：理论上改进空间大，但失败签名 98% 是 meta-option trap，非逻辑推理 → skill 语义改动无效。
- **overlay/expand 饿死**：上游门控在 meta-option 环境下判为 0 有效 donor / 0 可扩展子集，admitted=0 → 算子退化。
- **设计偏移审计**：见 `memory/design-drift-audit-final-20261127.md` — 6 个原始设计机制中 4 个未完全兑现 (叶隔离/has-meta-router/emergence/expand 阈值)，Run E 是恢复参考实现。

**我们需要你判断的**：
- LiveMath 这个 benchmark 对 skill 自进化方法是否**根本不适合**？(meta-option 捷径 + 不行题 → 信号washout)
- 如果 LiveMath 不适合做评测，那 "AIME 上有效 → 跨 benchmark 移植失败" 对论文方法泛化性的叙事意味着什么？
- 是否应放弃 LiveMath 线，还是换后端 (如移除 meta-option 或换 GLM-5.2)?

---

### 🔗 审点 1 + 审点 2 的交叉

**两件事合在一起形成一个 uncomfortable pattern**：
- LiveMath: skill 自进化在 MCQ 选择题上不 work (0 晋升, 6 轮)
- APPS-Plus Pro: skill 自进化在最强模型上不 work (−0.71pp, 不显著)
- 唯一站住的正面结果：APPS-Plus Flash (+2.68pp, p=8e-4) 和 AIME (+0.100, CI>0)

→ 是方法只 work 在**相对弱的模型 + 高基线 pass rate 的任务**上？
→ 是 LiveMath meta-option 和 Pro val/test gap 各自独立的 bug，不代表方法局限性？
→ 还是两个失败揭示同一件事：当前 evolover 的候选生成空间不够大，既不能改到正确的规则，也挡不住噪声？

**我们当前自评**：Pro 是 "还没 work 但不是方法死刑"（有已知瓶颈、改进路线清晰）；LiveMath 更严重——可能是 benchmark 不适合该方法，应被排除。

---

### 🚨 审点 3（交叉）：设计 vs 实现 — 算法规格中哪些机制代码真正实现了？

上面两个审点的实验数据依赖一个隐含前提：**代码忠实地实现了算法设计**。但如果设计规格中的核心机制在代码中不存在、不完整、或被绕过，那么两个审点的实验结果可能不是在测"方法好不好"，而是在测"方法有没有被真正实现"。

以下是设计规格中定义的核心机制 vs 代码实现现状的逐项对照。

#### ✅ 已实现

| 规格章节 | 机制 | 代码位置 | 备注 |
|----------|------|---------|------|
| §2 状态 | S₀, L (leaf), G (best_skill), Archive | `_run_facet_tree` L2858+, `_ArchiveNode` L398/L2526 | 三种身份均已定义，Archive 作为 `archive` 列表维护 |
| §3.1 继承 | `--global_inherit` 跨轴规则继承 | `_run_facet_tree` L3029-3047 | P = leaf 本轴 slot + G 的非目标轴 slot；有继承激活 flag |
| §3.2 两路竞争 | C vs L + C vs G 双路评估 | `_run_facet_tree` L3084-3210 | B7/B8/B9 修复后：paired parent 区分继承 on/off，全局对锁定 G 直接比较 |
| §3.2 单赢家 | 批内唯一全局提交 | L3195-3210 | `_global_qualified` 收集 → `max(key=val_delta)` → 单次提交 |
| §3.3 | Facet edit / Crossover / Overlay / Expand | 各算子块在 `_run_facet_tree` 内 | 五个算子均存在入口和评估逻辑 |
| §4 评估 | `eval_paired` (逐题配对) + `eval_on` (对 S₀ cache) | `tf_global_v2_math.py` L454, L522 | A1/A2 修复已应用；ci_upper 已补全 |
| §5 Archive | `admission_filter` 三关准入 + `pool_filter` | L377, L465 | quality/spike/diverse 三关均已实现 |
| §5 Donor | `select_donors_directed`, `select_section_donors` | L2316, L2469 | 定向 donor 按覆盖率匹配排序，非纯 CI |
| §6 日志 | `gate_trace` + `budget_guard` | L56-61, L3872-3875, L4192-4197 | per_item_delta 落盘，预算硬停 |
| §6 iter4 checkpoint | 第 4 轮自动归档 | L3879-3889 | evolver_log + best_skill + archive + budget + gate_trace |

#### 🟡 部分实现 / flag-gated

| 规格章节 | 机制 | 状态 |
|----------|------|------|
| §3.3 + §5 | Strengthen | **flag-gated** (`--strengthen`, 默认 OFF)。代码存在 (`_run_strengthen` L2718) 但从未在实际 Run A-E 中启用 |
| §3.3 | Expand 对 Meta 的处理 | `find_uncovered_type_for_expand` (L749) **显式跳过 Meta**。规格说 "选中 Meta 时，实际提示允许处理 Meta"，但代码不生成 Meta-targeted expand |
| §5 | `subset_admit` / `facet_group_admit` / `rescue_on_reject` | 函数存在但默认 OFF (`--no-subset_admit`)，实际 Run A-E 从未启用 rescue |
| §5 | `_veto_regression` | 函数存在，A6 修复补了 ci_upper，但 rescue 路径未启用时 Veto 无触发机会 |
| §2 状态 | L 与 G 独立的竞争证据 | 叶证据和全局证据各自计算，但**共享同一候选样本时未显式标记依赖关系**（规格 §4.2 方案 B） |
| §6 恢复 | checkpoint/resume | `--resume` flag 存在，但仅恢复 best_skill + baseline。**不恢复叶状态、Archive 内容、facet 注册状态、随机状态**（规格 §6 "完整 checkpoint"） |

#### ❌ 未实现 / 不存在

| 规格章节 | 机制 | 严重程度 |
|----------|------|---------|
| §3.3 | **Prune** (模块删除) | 🔴 **仅在 E 版 (`skill_evolver_math_e.py`) 实现，非 E 版 (`skill_evolver_math.py`) 完全不存在**。Pro 实验使用的是非 E 版 |
| §3.3 | **动态 facet 注册** (Run E 可提出新轴) | 🔴 **不存在**。EFL 只有分类功能（语义路由失败到已知 facet），不注册新轴 |
| §3.3 | 轴停用 / 模块合并 | 🔴 **不存在**。规格 §3.2 说 "长期无 delta 贡献的 facet 分支 → 自动合并/淘汰"，但代码无此机制 |
| §4.2 | 方案 A 完整双比较参考实现 | 🟠 不存在。当前两路评估使用不同 API 调用（`eval_on` vs `eval_paired`），不是同一协议下的独立样本比较 |
| §4.3 | 批内共同有效题集排序 | 🟠 **不存在**。两路证据有效题集可能不同，排序直接取各自 delta 大小比较——与规格 "同口径排序" 要求不符 |
| §6 | L2/L3 分层评测 | 🟠 `_run_l2_l3_eval` 未在代码中定义为独立函数。LiveMath 有 `skillopt_L2_L3_test_results.json`（手动跑的 SkillOpt），但 evolver 自身没有标准 L2/L3 输出 |
| §7 | 验收测试套件 | 🟠 **不存在**。规格 §7 定义了 20+ 个验收用例（连续晋升、单赢家、三种身份、路径独立、缓存、配对异常、Archive 组合、动态结构、中止恢复），代码中**无一实现为自动化测试** |
| §8 整体 | 算子调用顺序冻结 | 🟡 未冻结。算子顺序硬编码在 `_run_facet_tree` 内，但没有 manifest 记录"本 run 启了哪些算子 + 顺序" |
| §2 | 身份血缘完整可追溯 | 🟡 部分可追溯。gate_trace 记录了 parent_hash / cand_hash / incumbent_locked_hash，但 slot 级来源（哪个 slot 来自哪个节点）仅在代码日志中，无结构化产物 |

#### 对审点 1 和 2 的影响

| 如果这个 gap 是真的 | 审点 1 (Pro −0.71pp) 的含义变成 | 审点 2 (LiveMath 0 晋升) 的含义变成 |
|---|---|---|
| Prune 缺失 | Pro 实验没有能力删除冗余/有害模块 → 可能是 skill 膨胀导致退化，而非"进化无效" | LiveMath 的 overlay 0 admission 可能部分是因为 Archive 里没有 prune 过的干净 donor |
| 无 L2/L3 标准流程 | 报告的 Pro ∆ 是"手工 pairing 后分析"，不是 evolver 内置输出 → 口径不可复制 | LiveMath 的 "0 晋升" 只有 L1 信号，缺标准化 L2 确认 |
| 无验收测试 | 无法证明两路竞争在极端场景下正确 → 可能存在我们不知道的 bug 导致假晋升/假拒绝 | 同 |
| 恢复不完整 | resume 后状态可能不精确等价于不停机的连续 run → 无法排除 resume 引入的偏差 |

**我们需要你判断的**：
- 上述 gap 中哪些是 **"论文结论的致命伤"**（不修就不能 claim 任何东西），哪些是 **"实现工程问题但研究价值不依赖它"**？
- Prune 缺失 + 无验收测试 — 这两个合在一起是否意味着 "当前代码状态不是一个可以 claim 结论的版本"？
- 规格 §4.2 方案 A（完整双比较参考实现）— 我们是否需要做一个 A/B 对照来证明当前 eval 的近似是否足够可信？
- 如果论文 deadline 不允许完全重写代码，哪些 gap 是 minimal viable fix（修了就能让审稿人接受）？

---

## 从哪里开始读 (reviewer 版)

### 建立全貌 (15 min)
1. **本 README**（你在这）
2. **`docs/math_line_background_20261126.md`** — 数学线完整时间线 (AIME × LiveMath 两年)

### 审点 1：Pro 低于基线 (30 min)
3. **`outputs/rq3_pro_arm1_analysis/rq3c_paired_report.json`** — 主配对报告 (2676 题, 数字/CI/p)
4. **`outputs/rq3_pro_arm1_analysis/rq3c_missing_sensitivity.json`** — 缺失敏感性 (边界情景)
5. **`outputs/rq3_pro_arm1_analysis/tf_run_log.json`** — 进化轨迹 (val Δ 与接受/拒绝)
6. **`outputs/rq3_pro_arm1_analysis/train_s0_cache.json`** — Pro S₀ 训练池 (21 失败题来源)
7. **`outputs/appsplus_skillopt_flash/summary.json`** + **`outputs/appsplus_evolver_flash/tf_run_log.json`** — Flash 对照 (SkillOpt +1pp vs Evolver +2.68pp)
8. **`memory/pro-failure-analysis-p0-20261128.md`** — 失效分析 (185 回归 / 166 救回的签名归因)
9. **`memory/pro-research-line-20261130.md`** — 研究决策 (定案口径 vs 继续研发)

### 审点 2：LiveMath 新数据 (20 min)
10. **`outputs/fullrun_livemath/run_a/`** — Full Run (基线, 无继承, L2_L3 结果)
11. **`outputs/fullrun_livemath/run_b/`** — Run B (6 轮完整, 含 capability_matrix)
12. **`outputs/fullrun_livemath/run_c/evolver_log.json`** — Run C (cross-ax inherit, 6 轮 0 晋升)
13. **`outputs/fullrun_livemath/run_d/`** — Run D (inherit + rescue, 6 轮)
14. **`outputs/fullrun_livemath/run_e/`** — Run E (E-修正, L2_L3 eval)
15. **`outputs/fullrun_livemath/skillopt/`** — SkillOpt baseline (LLM 文本优化对照)
16. **`memory/design-drift-audit-final-20261127.md`** — 设计偏移: 4 个未兑现机制
17. **`memory/runB-three-bottlenecks-real-api-20261128.md`** — Run B 三个瓶颈
18. **`memory/bottleneck3-strategy-capacity-20261127.md`** — 容量策略瓶颈

### 审点 3：代码 vs 设计 (40 min)
19. **本 README 审点 3 表格** — 逐项 gap 对照（上面已读完）
20. **`code/skill_evolver_math.py`** — 主 evolver：搜 `_run_facet_tree` (L2858)、`candidate_validity_gate` (F0)、B7/B8/B9 (L3084-3210)、算子块 (expand L3674, overlay L3396, crossover L3163)
21. **`code/tf_global_v2_math.py`** — 评估后端：搜 `eval_paired` (L522)、`eval_on` (L454)、A1/A2 修复位置
22. **`code/skill_evolver_aime_v2.py`** — AIME 对照 evolver (5472 行, 独立实现)
23. **`rl/train/verl1/skill_evolution/skill_evolver_math_e.py`** (不在 for_review/code/) — E 版 evolver，含 Merge/Prune (L3794)，与 `code/` 中非 E 版对比看 gap
24. **`docs/e_corrected_defect_map_20261201.md`** — E-修正已知缺陷清单
25. **`docs/design-drift-audit-final-20261127.md`** — 设计偏移审计终稿

### 已知问题 (不需要重复审)
26. **`docs/phase2_issues_202611.md`** — 全部已知 issue (#22–#152)
27. **`docs/phase2_issues.md`** — 完整版

---

## 包结构

```
for_review/
├── README.md                                         ← 本文件 (review 入口)
├── review_requests/20261125_codex/                   ← 旧 4 审点请求 (A-D)
├── incoming/20261126_codex_mathline/                 ← 上次 codex 回复
│
├── code/                                             ← 最新源码 (2026-12-02, 含所有已知修复)
│   ├── tf_global_v2_math.py                          ← LiveMath 评测后端
│   ├── skill_evolver_math.py                         ← LiveMath evolver (含 F0+B7/B8/B9+inherit)
│   ├── tf_global_v2_aime.py                          ← AIME 后端 (对照)
│   ├── skill_evolver_aime_v2.py                      ← AIME evolver (移植源)
│   ├── budget_guard.py                               ← 预算护栏 (冻结方案 C)
│   ├── gate_trace.py                                 ← per_item_delta 落盘 (冻结方案 B)
│   ├── facet_library.py                              ← facet 定义库
│   ├── _env.sh / _launch_smoke_v32.sh / _ping_v32.py ← 部署脚本
│
├── outputs/                                          ← 实验产物
│   ├── rq3_pro_arm1_analysis/                        ← 🆕 审点 1 核心数据
│   │   ├── rq3c_paired_report.json                   ← Pro vs S0 主配对 (2676 题)
│   │   ├── rq3c_missing_sensitivity.json             ← 缺失敏感性 (89 边缘题)
│   │   ├── tf_run_log.json                           ← 进化轨迹 (iter1-3 val 分数)
│   │   ├── arm1_test_combined.json + _meta.json      ← Arm1 test 完整结果
│   │   ├── arm1_test_summary.json                    ← Arm1 test 摘要
│   │   ├── train_s0_summary.json / test_s0_summary.json ← S₀ 基线
│   │   ├── train_s0_cache.json / val_s0_cache.json   ← Pro S₀ 逐题 cache (训练池来源)
│   │   ├── d2p_offline_report.json + d2p_redo_*.json ← D2' 离线分析
│   │   └── arm1_training_script.py                   ← Pro Arm1 训练脚本
│   ├── fullrun_livemath/                             ← 🆕 审点 2 全部 Run A-E
│   │   ├── run_a/ — Full Run (基线, 无继承, 6 轮)
│   │   ├── run_b/ — Run B (6 轮, L2_L3, capability_matrix)
│   │   ├── run_c/ — Run C (cross-ax inherit ON, 6 轮 0 晋升)
│   │   ├── run_d/ — Run D (inherit + rescue, 6 轮)
│   │   ├── run_e/ — Run E (E-修正, 1 轮 L2_L3)
│   │   └── skillopt/ — SkillOpt baseline (LLM 驱动文本优化, L2_L3)
│   ├── appsplus_skillopt_flash/                      ← 🆕 Flash SkillOpt baseline
│   │   ├── summary.json / history.json / config.json ← 优化轨迹
│   │   └── s0_baseline_summary.json + test_eval_summary.json
│   ├── appsplus_evolver_flash/                       ← 🆕 Flash Evolver Arm1
│   │   └── tf_run_log.json                           ← 3 轮进化 (val Δ 0.047→0.060)
│   ├── appsplus_static_s0_2765/                      ← 🆕 2765 题 S₀ + SkillOpt 静态
│   │   └── run_summary.json + protocol.json
│   ├── flash_baseline/                               ← Flash 完整性审计
│   │   ├── flash_audit.json                          ← 逐题审计
│   │   ├── sensitivity.json / sensitivity_v2.json    ← 敏感性分析
│   │   └── p0_flash_audit.py                         ← 审计脚本
│   ├── p0_val395_s0/                                 ← Val395 S₀ 重判
│   │   ├── val395_s0_summary.json                    ← 394 道 valid pass rate
│   │   ├── protocol.json / bootstrap_ci.json         ← 评估协议
│   │   └── eval_v2_summary.json                      ← v2 评估器验证
│   ├── p0_contract/                                  ← APPS-Plus 契约审计
│   │   ├── new710_summary.json                       ← 710 新 train 审计
│   │   ├── val_bad_ids.json / val_bad_ids_v2.json     ← 坏题清单
│   │   └── contract_*.json                           ← 契约重判结果
│   └── configs/                                      ← 实验配置
│       ├── appsplus_default.yaml                     ← APPS-Plus SkillOpt config
│       └── livemath_default.yaml                     ← LiveMath SkillOpt config
│
├── memory/                                           ← 实验记录与决策
│   ├── pro-failure-analysis-p0-20261128.md           ← 🆕 Pro 失效归因 (最重要)
│   ├── pro-research-line-20261130.md                 ← 🆕 研究决策文件
│   ├── d1p-attribution-20261130.md                   ← 🆕 D1' 交叉核对
│   ├── rq3-pro-paired-eval-20261127.md               ← 🆕 配对评测结论
│   ├── runB-iter1-analysis-20261128.md               ← 🆕 Run B iter1 分析
│   ├── runB-three-bottlenecks-real-api-20261128.md   ← 🆕 Run B 瓶颈
│   ├── bottleneck3-strategy-capacity-20261127.md     ← 🆕 容量策略
│   ├── design-drift-audit-final-20261127.md          ← 🆕 设计偏移审计
│   ├── mathline-weekend-execution-20261128.md        ← 🆕 周末执行记录
│   ├── appsplus-flash-skillopt-result-20261111.md    ← 🆕 Flash baseline 历史
│   ├── p0-baseline-reliability-20261201.md           ← 🆕 P0 基线可靠性
│   ├── e-corrected-phase-20261201.md                 ← 🆕 E-修正阶段
│   └── (历史文件)                                     ← Smoke 阶段 (不变)
│
├── docs/                                             ← 设计文档与已知问题
│   ├── math_line_background_20261126.md              ← 数学线全貌
│   ├── phase2_issues_202611.md                       ← 已知 issue 清单 (经常更新)
│   ├── phase2_issues.md                              ← 完整版
│   ├── e_corrected_defect_map_20261201.md            ← E-修正缺陷
│   ├── d4_gate_evidence_preregistration.md           ← D4 门控预注册
│   ├── candidate_validity_audit_summary_20261201.md  ← F0 审计
│   ├── cross-ax-inherit-design-20261127.md           ← 跨轴继承
│   └── ...                                           ← 其他设计文档
│
└── archive/                                          ← 历史版本 (不必逐份审)
    ├── 2026-11-25_livemath_newmech_pre/               ← 旧 11-13 版主体
    └── ...
```

---

## 源码更新日志 (2026-12-02 vs 2026-11-25)

### Bug 修复

| 编号 | 文件 | 缺陷 | 涉及审点 |
|------|------|------|---------|
| A1 | `tf_global_v2_*.py` | `mean_pass` 分子分母不同口径 → 可超 1.0 (200% bug) | 审点 1 |
| A2 | `tf_global_v2_*.py` | LiveMath int qid → str-keyed cache miss → delta 虚高 | 审点 2 |
| A6 | `skill_evolver_math.py` | `ci_upper` 缺失 → `_veto_regression` 上界失效 | 审点 2 |
| B7/B9 | `skill_evolver_math.py` | 全局晋升旧逻辑跨参考 + 锁门槛 → 多次晋升不致胜 | 审点 2 |
| B8 | `skill_evolver_math.py` | paired 模式叶替换异参考 → 条件错误 | 审点 2 |

### 新增模块与机制

| 项 | 描述 | 涉及审点 |
|----|------|---------|
| `budget_guard.py` | HTTP attempt 计数 + 墙钟监控, 达上限安全停止 | 审点 2 |
| `gate_trace.py` | 全算子 per_item_delta 落盘, 双指标 + 血缘 | 审点 1, 2 |
| `candidate_validity_gate()` (F0) | no-op / 历史重复 / overlay 空 donor 前置过滤 | 审点 2 |
| 跨轴规则继承 (`--global_inherit`) | 解叶隔离累积障碍, paired parent = best_skill | 审点 2 |

---

## 交付要求

- 回复放 `incoming/20261202_review/REVIEW.md` 或对应格式。
- 每条意见标**证据等级** (事实/推断/假说) + **审点归属** (1/2/交叉) + **最小验证实验**。
- 如果认为某个结论应改变论文方向，请明确说 "**改变论文结论**" 并给出等价/替代叙事。
- 已知问题已在 `docs/phase2_issues_202611.md` 中的不用重复。

---
> 历史版本归档在 `archive/`。对方回包放 `incoming/<YYYYMMDD>_<来源>/`。
> 本版替换 2026-11-25 版 (旧主体快照在 `archive/2026-11-25_livemath_newmech_pre/`)。

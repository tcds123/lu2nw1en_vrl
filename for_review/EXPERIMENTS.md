# EXPERIMENTS.md — 实验结果总表与案例研究（结果事实的唯一权威源）

> **本文件是全部实验结果的唯一权威来源**：数据集/模型/设置/指标、基线与公平性、历史+最新结果、成功/失败/负结果、统计/CI/配对、调用成本与统计口径、结果→原始数据路径、以及证据能/不能支持的结论。
> **权威分工**：算法机制 → `ALGORITHM_MATH.md` / `ALGORITHM_APPSPLUS.md` + 源码；最新进展/开放问题 → `RESEARCH_STATUS.md`；入口与索引 → `README.md`。
> **口径纪律**：test106（LiveMath, k=3, 106 题 meta46/non-meta60）/ select71（71 题含 18 训练题）/ test2765（APPS-Plus seed42 ~2765）三套绝不混比；模型 DeepSeek-V3.2 / GLM-5.2 / DeepSeek-V4-Pro / Flash V4.1 各自独立。所有数字以包内原始产物为准（路径见各表"证据位置"）。

---

## 第一部分 结果总表（按口径分组；不可比的历史实验单列）

> 口径：**test106** = LiveMath 独立测试集, k=3, 106 题（meta46/non-meta60）；**select71** = LiveMath 选择集, 71 题（含 18 训练题）；**test2765** = APPS-Plus, seed42, ~2765 题。三套绝不混比。

### 3.3.1 LiveMath × DeepSeek-V3.2（test106, k=3, paired vs S₀）

| 方法/Run | 算法版本 | skill | pass | Δ vs S₀(pp) | CI 下界 | n/口径 | calls | 状态 | 证据位置 |
|---|---|---|---|---|---|---|---|---|---|
| S₀ | — | 68571cb2a6 | 0.3680* | — | — | test106 k3 | — | 基线 | 见下注* |
| Run A | Original | — | 0.4057 | +3.77 | −1.57 | test106 | 15,640 | 正式 不显著 | ⚠️ 仅周报 |
| Run B | Original | — | 0.4025 | +6.60 | +1.26 | test106 | 38,347 | 正式 **显著** | ⚠️ 仅周报 |
| Run D | Original | — | 0.3774 | +2.52 | −2.20 | test106 | 39,333 | 正式 不显著 | ⚠️ 仅周报 |
| Run E 原版 | Original（facet_tree + expand） | 20d0197815 | 0.4151 | +6.92 | +0.94 | test106 | 44,917（含终评 636；另 1752 次预算拒绝） | 正式 **显著** | [原评审 §1.1](incoming/20261216_codex/REVIEW.md#evidence) · 归档最终技能与轨迹 |
| **SkillOpt P0-D** | SkillOpt | 785ad8170f2a* | 0.4214 | +7.23 | +0.63 | test106 | 1,481（下限；旧估 1,725 见注） | 正式 **显著**（最高点估计） | `results/livemath_v32/skillopt_L2_L3_test_results.json` |
| G₁ | Redesign | 987b015dfc | 0.3805 | +3.14 | −2.52 | test106 | — | 正式(升) 不显著 | `midL2_eval_G1/` |
| **G₃** | Redesign | d60bba73bf | 0.3994 | +5.66 | +0.63 | test106 | — | 正式 **显著** | `midL2_eval_G3/` |
| G₄ (终点) | Redesign | cbab480ae4 | 0.3522 | +0.94 | −4.40 | test106 | 636 | 终点 不显著 | `paper_results/livemath_skill_evolution/results/G4_L2_results.json` |
| **LEAF1** | Redesign | 89c7e17765 | 0.4025 | +5.66 | +0.31 | test106 | — | 叶晋升 **显著**（回顾测） | `midL2_eval_LEAF1/` |
| **LEAF2** | Redesign | 0c05cbd8a8 | 0.3962 | +8.18 | +3.46 | test106 | — | 叶晋升 **显著**（⚠️回顾择优） | `midL2_eval_LEAF2/` |
| Run F 终局 | Run F | LEAF2 | 0.3192 | +9.39(select71) | +3.76(select71) | **select71** | 10,662 (6.68h) | 0 晋升, test106_used=False | `results/runF_evolution_tree/select_results.json` |
| Run E v3 温启 | Redesign | cbab480ae4 | — | 0 晋升 | — | select71 | 40,250 (91,296s) | 49 候选 0 晋升 | `results/livemath_v32/runE_v3_warm/` |

\*SkillOpt P0-D skill hash：归档文件 MD5 前缀 `785ad8170f2a`（`skills/skillopt_p0d_785ad8170f2a.md`）；评测入口 `.strip()` 后的文本 MD5 前缀 `94031ea359d1`，截取十位 `94031ea359` 与 L2 一致。两者分别标识文件与实际输入。

\*\*S₀ 0.3680 的来历**：该值是 `memory/livemath-fullrun-launched-20261126.md:103` 用 Run A `best_pass − Δ = 0.4057 − 0.0377` 反推的 S₀ 估计，**不是任何一次 L2 评测实测的 S₀**，仅用于给 Run A/B/D/E 这一组（仅周报）提供参考锚点。Redesign 各 skill 的 Δ 用的是各自 L2 批内实测 S₀（G₁ 0.3491 / G₃ 0.3428 / LEAF1 0.3459 / LEAF2 0.3145 / G₄ 0.3428）。**跨行比较 pass/Δ 时须注意 S₀ 并不单一**（见下"基线映射"注）。

⚠️ Run A/B/D/E 的完整原始模型回复未恢复；[12-16 评审 §1.1](incoming/20261216_codex/REVIEW.md#evidence) 已找到四份归档的逐题差值并绑定最终技能，可复算历史摘要，不等于恢复模型回复。**SkillOpt P0-D 例外**：其 paired L2 结果 **已入包**（`results/livemath_v32/skillopt_L2_L3_test_results.json`，md5 `eb6c8763…`，含 `L2{mean_pass .421384, delta +0.072327, ci_lower +0.006289, n106}`、`L3 meta/non-meta`、`per_item_delta{106}`、`budget_final{636}`）。其 `per_item_delta` 与 midL2 各 skill 的同名字段**语义不同**（SkillOpt 的 `per_item_delta[q]` 是逐题 skill−S₀ 差值；midL2 的 `per_item_delta[q]` 是同一量，但各实验 S₀ 不同、且 `per_item_delta` 均值直接等于 `L2.delta`），只可按各文件 `L2.delta` 跨表引用，**不要逐题拼接**；本表用 `mean_pass 0.4214 = S₀ 0.3491 + Δ 0.0723` 同批对齐。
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

**LiveMath 小结（Q1/Q2/Q5）**：Evolver 多条线**显著 > S₀**（Run B/E/G₃/LEAF1/LEAF2）；在**排除回顾择优叶节点后的正式结果比较**中，点估计 **SkillOpt +7.23 最高**（LEAF2 +8.18 来自历史 L2 补评的回顾择优叶节点，作不同基线批次旁证保留，不作正式比较胜出依据），且共享基线后 LEAF2 无法与 G₁/G₃ 区分 → **Evolver 无可靠优势于 SkillOpt**。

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

→ **Pro 排序：Evolver(.805) ≈ S₀(.797) > SkillOpt(.777)**。证据：`results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/`（`verify_offline.py` CHECK 2f）；Evolver arm 实际消费的 skill = **Dec 运行的 iter3**（`unique path: outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036/skill_iter3.md`，3525 字符 / 3552 字节，md5 `06ed548f7126`，iter3_state accepted=true；包内副本 `evolved_arm_skill/skill_iter3_DEC_FORMAL_RUN.md`）。**⚠️ 2026-12-17 更正**：原包内 `evolved_arm_skill/skill_iter3.md`（md5 `238530fa93b1`，3494 B）是 **Nov 25** run_20261125_154821 的 iter3，且其 Verdict 为 **rejected**，不是正式运行的技能——已另存为 `skill_iter3_NOV25_REJECTED_iter3_WRONG_BINDING.md`。依据：正式运行的 `evolver.launch.log` 只记 `skill=skill_iter3.md(3525B)`（Python `len(str)` = 字符数，Dec iter3 恰 3525 字符），与 Nov 25 的 3494 字符不符；Dec run 的 `iter3_state.json` accepted=true。详见 `docs/review_round3_flash_pro_trace_correction_20261217.md`。⚠️ 该正式 run 无 prompt_bytes 哈希收据，且 Dec run 文档记有 resume-parent 漂移（iter3 父本为被拒的 iter2）→ 标 **UNRESOLVED-但高置信（A/K 证据；缺 prompt 哈希）**。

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

✅ **口径已复核（2026-12-16）**：全量 2765 的有效配对（同 2765 题、同模型、temp0、非 thinking、同 `_evaluate_d5`）显示 **SkillOpt(0.7074) 点估计低于 S₀(0.7244)**（−1.70pp，**仅描述性**——包内 `flash_audit.json` sensitivity 只有 arm1 vs S₀ 与 arm1 vs SkillOpt 两组 McNemar，**没有 SkillOpt vs S₀ 的配对显著性检验**，故不宣称显著）。`appsplus_skillopt_flash/` 的 cap 子集其 S₀ 基线 n=100 实为 **val 395 的头 100 题**（与 test2765 零重叠，`train/selection_eval_baseline/results.json` 已核），因此 0.7033 不可与 test2765 混比，**不构成"SkillOpt > S₀"的反证**。结论：Flash 全量下 SkillOpt ≤ S₀，与"强基线依模型而变"一致（GLM 强 / Pro Evolver≥S₀>SkillOpt / Flash SkillOpt<S₀）。
⚠️ Evolver +2.68pp 的 per-item cache（`arm1_test_combined.json`）**不在包内**，只能从 `flash_audit.json` 的重算表读；CASE_STUDIES 已注明。

> **⚠️ 2026-12-17 溯源更正（第三轮 Review）**：① 正式 Arm1 的轨迹是 **A/K/K：只接受 iter1**（val +0.1067，导出 iter1，md5 `9cd6d602e4e6…`，3683 B，`tf48-arm1-full-20261117/run_20261118_091052`）；不是 11-13 试验的 A/A/A / iter3（md5 `3abc15e8cf1a…`）。本包 `results/crossmodel_appsplus/flash/appsplus_evolver_flash_tf_run_log.json` 实为 11-13 试验日志（已改名 `appsplus_evolver_flash_tf_run_log_20261113_pilot.json`）。② 删除「0.7982 / +7.38pp」——那是 Pro 旧 Arm1 的数，与 Flash 无关。③ +2.68pp 是 **D5 判题下的历史成绩**；第三轮 Review 指出 D5 的 fn-call 路由在 native SkillOpt 接口下可能错喂参数、且 Arm1 继承了旧 S₀ 缓存，故该数**标「历史分数、待复核评分/材料绑定」**，不作契约更正后的估计。详见 `docs/review_round3_flash_pro_trace_correction_20261217.md`。

**结果解释边界（§五.9）**：Flash 上 **Evolver arm1 相对 S₀ 的正向收益（+2.68pp, 275救/201退, McNemar p=8.0e-4；剔除 15 道 guarded_fail 缺陷题后 +2.69pp, 273救/199退）在 D5 判题口径下成立（历史分数、待复核评分/材料绑定，Round 3）**，其意义**独立于 SkillOpt**。SkillOpt 在 Flash 全量上点估计低于 S₀（0.7074<0.7244，描述性）是**另一方法在弱基线上的表现**，**不能**用来解释或否定 Evolver 的 +2.68pp——Evolver 的正收益来自它自己的逐题救回，而非"SkillOpt 退化"的镜像。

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
| **V3.2 S₀ 臂 65 题**（select71, k=1, 32K, reasoning_effort=high） | 66 行/65 qid（`202512:25` 重复两次，去重取末条）, 去重后 stop 49/length 16, **hard pass 14/65≈0.2154**（原 15/65 含重复行）, ct 1,321,066 | ✅ **已算完（包外）**，原始产物 `outputs/overnight_thinking_20261215/s0/s0_results.jsonl`（mtime 12-15 15:34），**未打入本包** |
| V3.2 Evolver smoke2 | 1105 req, 1026 trunc, 0 晋升, best=S₀ | 已结束 |
| GLM-5.2 NB v2-full | iter1 4 候选，iter2 中断 | ⏹ 止于 iter1 并放弃（用户决定不重跑） |

**关键发现**："Thinking 不可用"是**字段写法 bug**（GLM `enable_thinking`、Flash `chat_template_kwargs.thinking` 被静默忽略；正确是 `thinking.type` enabled/disabled + 强制流式）+ **非流式**，非模型行为（`process_evidence/rootcause/`）。

> **三层必须分开（§五.12：客户端协议 / 服务端实际生效 / 最终实验表现）**：① **客户端协议修复** = 我们在请求体里改成 `thinking.type: enabled` 并强制流式（`process_evidence/rootcause/` 的代码 diff）——这是我们控制的、可核验的；② **服务端实际生效** = 修复后响应里**真的出现** reasoning/reasoning_content 字段且能正常 stop（例：V3.2 6 题门禁 5 stop/1 length、Flash S₀ 可结束可评分）——这是服务端行为的观察，**非由客户端代码保证**；③ **最终实验表现** = pass rate / 截断率等结果指标。三者**不是同一件事**：客户端修对**不必然**保证服务端生效，服务端生效**也不必然**转成任务性能（如 V3.2 S₀ 65 题 hard pass 仅 14/65≈0.2154（去重）、Stop 50/Length 16 仍有 16 条截断）。**不能**用"客户端已修"去断言"服务端已生效"或"Thinking 已带来性能提升"。

### 3.3.7 不可比的历史实验（单列，勿与上表混比）

- **12-02 版 Pro −0.71pp**：旧口径，已被 12-15 三臂更正取代。
- **旧 "GLM Routed > SkillOpt"**：已撤回（Soft 误标）。
- **"Flash Thinking 全截断 = 模型推理太长"**：部分撤回（字段 bug + 非流式）。
- **"LEAF2 最好"**：**不被支持**（共享基线无法区分）。
- **AIME24 +10.0**：历史，原始证据缺失。


---

# 第二部分：代表性案例研究（单 run 深挖）

> 4 个代表性案例，全部来自真实实验产物。每个案例标注证据文件路径。缺失数据如实说明，不补造。目的：让独立研究者理解 Skill 自进化的成功/失败模式，区分候选质量、门控限制与评测噪声。

## 案例 1：APPS-Plus Flash Evolver Arm1 — 显著正收益 + 材料溯源更正（+2.68pp, p=8e-4）

> **⚠️ 2026-12-17 溯源更正（第三轮 Review 发现，本版已改）**：本案例原先把 11-13 路线试验（A/A/A，导出 iter3，skill md5 `3abc15e8cf1a…`）的轨迹当成了 11-18 正式 Arm1 的轨迹。两者是不同 run。正式 Arm1 的真实轨迹见下表（A/K/K，仅 iter1 接受，导出 iter1，md5 `9cd6d602e4e6…`）。原 `appsplus_evolver_flash_tf_run_log.json` 实为 11-13 试验的日志，保留为历史原件并改名标注。原文中「0.7982 / +7.38pp」是 **Pro 旧 Arm1** 的数值（`archive/20261202/README.md`），与 Flash 无关，已删除。

### 背景

这是 APPS-Plus 代码生成线上**唯一**有统计显著正收益的 Evolver 实验。模型 = DeepSeek-V4-Flash，数据集 = APPS-Plus capped seed42（test 2765 题）。正式 Arm1 跑的是 D5 引擎的 routing 版（与 11-13 旧引擎不同），3 轮进化，**只接受 iter1**。

### 证据链（正式 Arm1 = `tf48-arm1-full-20261117/run_20261118_091052`）

**进化轨迹**（`results/crossmodel_appsplus/flash/appsplus_evolver_flash_tf_run_log.json` 已改名 `..._20261113_pilot_run_log.json`；正式 Arm1 的原件在本仓库 `rl/train/verl1/outputs/crossmodel_baseline/tf48-arm1-full-20261117/run_20261118_091052/tf_run_log.json`，包内未收录，以下数值取自该文件）：

| 轮次 | val_new_delta | val_pass | 字符数 | 接受? |
|---|---|---|---|---|
| S₀ 基线（旧路由口径） | 0.0 | 0.695（D5 重建后 65/100） | 1796 | — |
| Iter 1 | +0.1067 | 0.8017 | 3652 | ✅ accepted |
| Iter 2 | +0.0717 | 0.7667 | 3604 | ❌ rejected |
| Iter 3 | +0.0833 | 0.7783 | 3278 | ❌ rejected |

- 训练失败池 = 27 题（train_used=27），train_n=80，max_pool=12，num_exp=3，g=4。
- **只接受 iter1**：val +10.67pp；iter2、iter3 均低于 iter1 的峰值，未晋升；导出技能 = iter1（`tf_global_skill.md`，3683 B，md5 `9cd6d602e4e6…`，sha256 前缀 `03c2cc8a832b`）。
- 配置：`g=4`（每轮 4 候选），`iters=3`，**整段重写**（与 SkillOpt 同族，不是 facet_tree，无 crossover/overlay/expand）。

**test 静态对照**（`results/crossmodel_appsplus/flash/appsplus_static_s0_2765/run_summary.json`）：
- S₀ test（2765 题）：hard_rate = **0.7244**（2003/2765）
- SkillOpt test（2765 题）：hard_rate = **0.7074**（1956/2765）— SkillOpt **低于** S₀

**SkillOpt 优化轨迹**（`results/crossmodel_appsplus/flash/appsplus_skillopt_flash/summary.json`）：
- baseline_selection_hard = 0.58，best_selection_hard = 0.64（+6pp on val 100 题）
- **test_hard = 0.7033** vs baseline_test_hard = 0.6933 → SkillOpt test Δ = +1.0pp（n=300，不显著）
- 8 步中仅 1 步 accepted（step 4），7 步 rejected。
- 总成本：2325 calls，8.8M tokens，10301s（~2.9h）。

**+2.68pp 的口径**（`results/crossmodel_appsplus/flash/flash_baseline/flash_audit.json`）：
- 全量 2765 题配对（Arm1 2077/2765 = 0.7512 vs S₀ 2003/2765 = 0.7244）：Δ = **+2.68pp**，275 救 / 201 退，McNemar p = 8.0e-4。
- 剔除 15 道 guarded_fail 缺陷题后 n=2750：+2.69pp，p = 7.6e-4。
- 这是 **D5 判题下的历史成绩**；第三轮 Review 指出 D5 的 fn-call 路由（native 接口 mismatch）可能影响训练/选优反馈，故该数字标为「历史分数、待复核口径」，不作契约更正后的估计。

**⚠️ 缺失说明**：Arm1 的 2765 题逐题 test 数据（`arm1_test_combined.json`）不在本包内，`flash_audit.json` 只存重算表；+2.68pp 可从重算表复算（`verify_offline.py` 2j/2k），但不能逐题重判。

**对照 11-13 试验（已归档，不再作正式成绩解释）**：`tf-appsplus-routing-formal-20261113/run_20261113_101637` — A/A/A 三轮全接受（+0.0467/+0.0467/+0.0600），导出 iter3，md5 `3abc15e8cf1a…`（3599 B）。它早于 D5 采用（#78, 11-17），是旧路由引擎的路线试验，其技能文本与正式 Arm1 的 iter1 不同。

### 发生了什么

正式 Arm1 在 27 题失败池上做了 3 轮整段重写，Val100 上 **iter1 一次性提升 +10.67pp 并晋升**，iter2/iter3 均未超过 iter1 峰值（拒绝）。导出技能 3683 字符（S₀ 1796 字符的约 2 倍）。晋升只发生在 iter1——这在其他模型上也常见（Pro 正式 3 轮同样仅 iter1 accepted），不应再讲成「三次连续晋升」。

### 为什么成功

1. **模型弱 → 基线低 → 改进空间大**：Flash S₀ test 0.72，远低于 Pro 0.80。弱模型上 skill 的边际效应量更大。
2. **val 分辨率与噪声同阶**：Val100 上 1 题 = 1pp；iter1 的 +10.67pp 是全 3 个接受 run 中最大的首轮增益，后续轮次全部未能超过它。
3. **失败池干净**：27 题真实失败（非 infra，见 `docs/p0_1_flash_integrity_review.md`），为候选生成提供了诊断信号。
4. **对照**：同一模型上 SkillOpt（整段重写 + 贪心）只拿到 +1.0pp（n=300，不显著）；Flash 上 Evolver 正式 v1 与 SkillOpt 均为**整段重写**，其 +2.68pp 的具体优势来源未经独立消融，不作机制归因。

### 研究启示

唯一强正结果出现在**最弱模型 + 最低基线**上。这既是方法的成功证据，也界定了方法的适用边界：当模型足够强、基线足够高时（Pro 0.80），候选边际效应量可能低于统计分辨率。**不能将 Flash 的 +2.68pp 外推到更强模型。** 同时：Gate 只在 Val100 上测（1 题 = 1pp），且 D5 判题口径对 fn-call 路由仍有争议（第三轮 Review），这两个限制都写进了本案例的引用边界。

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
- **L/G 双路的代价**：局部正 delta 无法累积到全局，导致"有改进但无晋升"。这是 Run E 原版能靠一次 expand 晋升（`Meta-Option Literal-Text Matching` 一节，最终 skill = S₀ + 该节，+6.92）而 Run F（L/G 双路）12 候选 0 晋升的设计层面原因。⚠️ 不要把 Run E 原版讲成「单链局部 patch」——它的唯一晋升是 expand。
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
3. **SkillOpt 在 Pro 上显著负**（−1.82pp）→ SkillOpt（整段重写）在 Pro 上显著有害；Evolver 至少不害（+0.79, n.s.），但也不显著有益。⚠️ Pro 上 Evolver 正式 v1 **同样是整段重写**（v2 增量补丁未启用），差异的具体机制未经独立消融，不作"分轴局部 patch 更安全"的归因。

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

---

## 2026-12-24 ~ 12-27 增量结果（正文快照为 12-16；以下为之后的新证据）

> 完整叙述、口径注与不能 claim 列表见 `docs/update_20261227.md`。此处只列权威表行。

### E1. APPS-Plus 周末实验 A0fix-AR1（GLM-5.2, test2765, 正式；12-26 完成）

| 臂 | Test2765 hard | rate | 来源 |
|---|---:|---:|---|
| S₀（手工初始 skill） | 1607/2765 | 58.12% | 历史 Stage 5 |
| A0（全文重写 Evolver） | 1657/2765 | 59.93% | 历史 Stage 5 |
| A1（局部条款 patch） | 1591/2765 | 57.54% | 历史 Stage 5 |
| **P = A0fix R1**（`dafd3d69779d`） | 1705/2765 | 61.66% | 同协议 P 对照（mini241 143 + test1965 1211 + test559 351） |
| **AR1**（`39bfe7c19d2e`, 5557 chars） | **1728/2765** | **62.50%** | mini241 154 + test1965 1222 + test559 352 |
| SkillOpt（强基线） | 1888/2764 | 68.31% | 历史 Stage 5（1 题 infra） |

| 配对（test2765 共同有效） | diff | 95% CI | p |
|---|---:|---|---:|
| AR1 − S₀ | +4.38pp | [+2.75, +5.97] | 2.22e-7 |
| AR1 − A0 | +2.57pp | [+0.94, +4.27] | 2.63e-3 |
| AR1 − P | +0.83pp | [−0.80, +2.46] | 0.329（不显著） |
| AR1 − SkillOpt（n=2764） | −5.82pp | [−7.42, −4.20] | 1.95e-12 |

- Gate337：AR1 236/337 vs P 223/337（救回 54 / 回退 25 / net +29）→ 晋升；Mini559 AR1 361 vs P 347；Mini241 AR1 154/241（P 143、S₀ 140、SkillOpt 163）。
- 诊断 P0「class Solution I/O 协议缺失」→ AR1 新增 `LeetCode-Style I/O Protocol` 等章节；但 260 道 class-Solution 题 AR1 3/260 vs P 2/260，**无收益**；逐条规则未做因果隔离。
- 证据：`outputs/weekend_20261226/appsplus/{WEEKEND_REPORT.md,main_table.csv,paired.csv,preregistration.md}`、`memory/appsplus-weekend-a0fix-ar1-20261225.md`。

### E2. APPS-Plus A2 操作保真知识选择（GLM-5.2, Mini559, 负结果）

| 臂 | Mini559 | vs S₀ |
|---|---:|---:|
| S₀ | 325 | — |
| A0fix（A0 + 共同修复） | 347 | +3.94pp |
| A2（operation 记录替代泛化过滤） | 306 | **−7.33pp vs A0fix** |
| A0fix-Extended（R3/R4） | 344 | 与 R1 347 n.s. |
| P = A0fix R1 | 347 | — |

- 证据：`outputs/stage5_agent_a/FINAL_REPORT_20261225.md`、`outputs/stage5_a2_main_v1/skills/{A2_final.md,A0fix_final.md}`、`memory/agent-a-a2-operational-knowledge-20261224.md`。

### E3. Flash LiveMath：Evolve v2（探索性）与 Evolver-AR（负结果），k=3, 32K ON

| 臂 | Val53（n=159） | test106（n=318） | 备注 |
|---|---:|---:|---|
| S₀ `68571cb2a6` | — | 113 (0.3553) | Stage 4 统一评测 |
| Evolver 赢家 E `a650639fd7`（1823B） | 75 (0.4717) | 148 (0.4654) | 父本 |
| SkillOpt 赢家 P `b6e74a10`（9039B） | 72 (0.4528) | 167 (0.5252) | R 的实际父本 |
| R（anti-override, 12692B） | 88 (0.5535) | 179 (0.5629) | **探索性**：用 test106 错误模式诊断（隔离违规） |
| AR1 `2071eb06`（6953B） | 67 (0.4214) | — | 未晋升（严格 train18 诊断） |
| AR2 `7834a8b7`（7485B） | 75 (0.4717) | — | 未晋升（Meta −0.0864 / Normal +0.0897 抵消） |

| 配对 | diff | 95% CI | 备注 |
|---|---:|---|---|
| R − P（Val53） | +0.1006 | [+0.038, +0.164] | 显著 |
| R − P（test106） | +0.0377 | [−0.016, +0.094] | 不显著；Meta +0.130 / Normal −0.033 |
| AR1 − E（Val53） | −0.0503 | [−0.1258, +0.0189] | 未晋升 |
| AR2 − E（Val53） | 0.0000 | [−0.0818, +0.0881] | 未晋升（严格 n_pass > 75） |

- Meta 标签：全 split 177 题 = 85 Meta（train 12 / val 27 / test 46）；Val53 为 27 Meta / 26 Normal（旧"Val53 全普通题"已修正）。
- 证据：`outputs/flash_thinking_study_20261216/evolve_v2/REPORT.md`、`outputs/weekend_20261226/livemath/WEEKEND_REPORT.md`、`memory/task1-parent-audit-20261225.md`、`memory/meta-label-audit-20261225.md`、`memory/meta-perq-audit-and-r-isolation-20261225.md`、`memory/evolver-ar-final-result-20261225.md`。

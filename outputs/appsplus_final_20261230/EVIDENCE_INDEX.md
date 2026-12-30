# EVIDENCE_INDEX — APPS-Plus 最终科研收尾（2026-12-30，0 API）

> **更新 2026-12-30（第二轮任务）**：新增 6 份交付物 + 2 个脚本（见 §0）；修正 Q 编号（原 Q09 是数学线 AIME T-G，不重定义）、
> 修正 8 态贡献口径（§4.4）、修正 Pool 消融成本（旧 1,938/676/12.76M 作废，改为 969/339/~5M）、P 身份核验与 GLM Review 状态。

## 0. 本轮新增交付物（第二轮）

| 文件 | 内容 |
|---|---|
| `APPSPLUS_ALGORITHM_LINEAGE_AUDIT.md` | 历史算法谱系、真实运行身份（Pro 80.50% = Dec iter3 net_gate `06ed548f`；Flash Arm1 `03c2cc8a`）、模块 L1–L4 结论、D5→C0 复用预检 |
| `ALGORITHM_MODULE_MATRIX.csv` | 32 行 × (M1, M2, M3a, M3b, M4, M5) × (L1 执行, L2 输出进入下游, L3 进入冻结 Skill, L4 独立性能证据) × 6 个实际运行 |
| `HISTORICAL_VS_A0FIX_DIFF.md` | 历史 `tf_skill_optimizer_appsplus.py` vs A0fix 的实际源码/行为差异 + 7 类归因 |
| `CORE_ABLATION_PREFLIGHT.md` | No-Distill / No-Aggregation / No-Historical-Pool / Local Update 的合法分叉点、统一预检表、成本（按实测 usage/吞吐）、评价原则、建议 |
| `PAPER_MAIN_EXPERIMENT_MATRIX.csv` | 四模型主实验矩阵（GLM-5.2 / Flash / Pro / V3.2 × S0 / SkillOpt / 统一 Evolver），已有/待复用/缺失/选择性 |
| `PAPER_ABLATION_MATRIX.csv` | 统一算法模块级消融矩阵（Full / No-Distill / No-Aggregation / No-Historical-Pool / Local Update / No-Exploration / No-Selection / No-AR），优先级与成本 |
| `states8_contributions.csv` / `.json` | 三模型 × 三分层统一八态 + 001−010 / 101−110 两项贡献（`build_states8.py`） |
| `verify_p_identity.py` → `p_identity_check.json` | P 身份核验（file sha、clause digest、final_skill、正式 2765 请求注入文本逐条核验） |
| `A0FIX_ALGORITHM_SPEC.md` (v1.1) | 补充 §6b–6f（状态更新细则/历史对照/compose 输入/池作用位置/三种继承）+ §10 13 项 B 交付清单 |

> 本目录 `/data/zhuldz/lunwen/outputs/appsplus_final_20261230/` 的全部交付物、数据源、复现脚本与哈希。
> 所有数字均可由 `bash reproduce.sh` 在无网络、无模型请求的条件下从真实回执重新得到。

## 1. 交付物 → 对应任务

| 交付物 | 任务节 | 内容 |
|---|---|---|
| `APPSPLUS_FINAL_RESEARCH_SUMMARY.md` | 1, 6 | 总体结论、Q01–Q14 对照、Flash 四臂面板、决策链、GLM C0 对照、成本、缺口 |
| `APPSPLUS_EXPERIMENT_MATRIX_UPDATED.csv` | 1 | 115 行：原 Q01/Q02/Q03/Q13/Q14（映射）+ 扩展 E01–E14 + Q00 说明行（`unverifiable_original`）；E09 唯一 open_analysis |
| `CROSS_MODEL_KNOWLEDGE_RETENTION.md` | 2 | GLM/Flash 统一 S0→P、P→R、S0→F；八状态；救回/回退/保持/净收益；分层；Q08 17/23 检验；行为 vs 知识 |
| `EXPERIENCE_POOL_LINEAGE.md` | 3 | 每轮训练/变体/救回/蒸馏/池增删/合并/Skill 结构/Gate/晋升；证据链；`pool` 冻结语义 |
| `APPS_POOL_ABLATION_PREFLIGHT.md` | 4 | 池在探索/蒸馏/Merge/Compose 实测作用；仅移除池的可行性；P 来源；R2 回执；成本；建议 |
| `A0FIX_ALGORITHM_SPEC.md` | 5 | 代码入口/函数/模板/数据流/池状态/回退/晋升/可复用模块/版本哈希；核心 vs 适配边界 |
| `EVIDENCE_INDEX.md` | 6 | 本文件 |
| `reproduce.sh` | 6 | 一键复现（6 个脚本，0 API） |

## 2. 脚本（本目录）

| 脚本 | 输出 | 说明 |
|---|---|---|
| `stats_flash_c0.py` | `stats_flash_c0.json` | Flash 四臂：总体/面板(stdin 2474, class 260, fn 31, excl13 2752, no_fn 2734)/strata/配对 bootstrap CI(10000, seed42)+精确 McNemar/敏感性/known13 |
| `stats_transitions.py` | `stats_transitions.json` | 三模型（glm_orig, glm_c0, flash_c0）八状态 + S0→P→R/F 转移的 rescue/regression/decomp 及分层 |
| `extract_lineage.py` | `lineage_flash.json`, `lineage_glm.json` | 每轮 accepted/net/rescues/true_regressions、skill/candidate 长度、池条目数与增删改、蒸馏 op 数与标题 |
| `ablation_preflight.py` | `ablation_preflight.json` | 各角色 prompt 池标记计数、R1/R2 rewrite 含池率、merge current_pool 条目、R2 gate/Test 回执、P 的 section 匹配、**修正成本块 `ablation_cost_est_corrected`**（旧 `ablation_cost_est` 标 SUPERSEDED） |
| `build_matrix.py` | `APPSPLUS_EXPERIMENT_MATRIX_UPDATED.csv` | 原始 Q01/Q02/Q03/Q13/Q14 映射行 + 扩展 E01–E14 行（Q_ID, subject, model, item, value, unit, source, status, note） |
| `build_states8.py` | `states8_contributions.{csv,json}` | 统一八态 + 两项贡献（§2.3 口径） |
| `verify_p_identity.py` | `p_identity_check.json` | P 身份核验（见 §5b） |
| `build_per_item.py` | `per_item/per_item_2765_merged.csv`, `per_item/flash_c0_transitions_2765.csv` | 逐题 2765 合并表（Flash 4 臂 + GLM C0/orig）+ Flash 逐题转移 |
| `glm_flash_pair_stats.json` | （数据文件） | GLM C0 / orig 与 Flash C0 的统一配对 bootstrap 统计 |

## 3. 数据源（只读，未改动）

| 路径 | 内容 |
|---|---|
| `outputs/flash_appsplus_c0_20261227/eval/scores_{S,K,P,R}.json` | Flash 四臂 Test2765 逐题（2765 条，0 infra；stdin 2474 + fn_call 291） |
| `outputs/flash_appsplus_c0_20261227/freeze/FREEZE.json` + `{S0,K_skillopt,P_skill,R_skill,final_skill}.md` | 冻结臂与身份哈希（F=P） |
| `outputs/flash_appsplus_c0_20261227/state/state.json`, `quota.json` | 控制状态（finished, phase=analyze）、累计请求 15,727 / tokens 80,978,573、t0 2026-12-28T08:32:07Z |
| `outputs/flash_appsplus_c0_20261227/state/ledger_EVO.sqlite` | EVO 2,078 条回执（含 R1/R2 全部请求 prompt、usage、artifact） |
| `outputs/flash_appsplus_c0_20261227/state/ledger_S0.sqlite` (1122), `ledger_AR` (2), `ledger_CTRL`, `ledger_FORM` (11060), `ledger_SMOKE` (7), `ledger_SUP` (0) | 其他阶段回执 |
| `outputs/flash_appsplus_c0_20261227/evolve/rounds.json`, `round_{1,2}_{candidate,committed}.md`, `round_qids.json`, `s0_train785/`, `s0_gate337/` | A0fix 两轮产物 |
| `outputs/flash_appsplus_c0_20261227/analysis/{FINAL_READY.json,FLASH_APPSPLUS_C0_FINAL.md,tables/}` | 官方分析输出（06:35Z） |
| `for_review/review_glm52_appsplus_complete_20261229/core/data/glm52_appsplus_per_item_2765.csv` | GLM 逐题（orig_* / c0_* / r2_* / gate337_ar1） |
| `for_review/review_glm52_appsplus_complete_20261229/manifests/{coverage_cost.json,evolver_ar1_timeline.md,skillopt_timeline.md,stats_recompute.md}` | GLM 清单/成本/时间线 |
| `for_review/review_glm52_appsplus_complete_20261229/raw/evolver/stage5_a2_main_v1/A0fix/{rounds.json,journal.sqlite}` | GLM A0fix 原始轮次与 2078 回执 |
| `outputs/offline_20261228_appsplus/{APPSPLUS_FINAL_MECHANISM_AND_COMPLEMENTARITY.md,results_c0_final.json,results_c0_sensitivity.json}` | 12-28 离线研究（GLM C0 统计复用） |
| `outputs/stage5_agent_a/{evidence_flow.csv,experience_pool_evolution.csv}` | GLM A0fix 轮次 1–4（含扩展 R3/R4）经验池演化 |

## 4. 逐题统计文件

- `per_item/per_item_2765_merged.csv`：列 `qid, kind, flash_S, flash_K, flash_P, flash_R, glm_c0_s0, glm_c0_skillopt, glm_c0_p, glm_c0_ar1, glm_c0_a0fix, glm_orig_s0, glm_orig_p, glm_orig_ar1, glm_orig_skillopt`。
  校验：Flash S/K/P/R 合计 2085/2137/2266/2238，与 `stats_flash_c0.json` 一致；GLM C0 s0/p/ar1 = 1626/1768/1891（ar1 为 GLM C0 AR1 口径，skillopt 2764 有效）。
- `per_item/flash_c0_transitions_2765.csv`：`S_to_P / P_to_R / S_to_R / S_to_K ∈ {newly_passed, lost, stable_pass, stable_fail}`，`P_minus_K`。
- 八状态计数（`stats_transitions.json`）：Flash C0 000:256, 001:76, 010:90, 011:258, 100:69, 101:98, 110:112, 111:1806；GLM C0 646/161/134/198/100/135/117/1274；GLM orig 698/135/129/196/96/131/114/1266。

## 5. 关键数字索引（与报告一致）

| 指标 | 值 | 来源 |
|---|---|---|
| Flash S0 | 2085/2765 (0.7541) | `stats_flash_c0.json` |
| Flash SkillOpt K | 2137/2765 (0.7729) | 同上 |
| Flash A0fix P | 2266/2765 (0.8195) | 同上 |
| Flash AR1 R | 2238/2765 (0.8094) | 同上 |
| Flash F | =P | `FREEZE.json` |
| P−S | +181 (+6.546pp), CI [4.919, 8.137], McNemar p=1.10e-15 | `stats_flash_c0.json::key_contrasts.P_vs_S` |
| K−S | +52 (+1.881pp), CI [0.398, 3.327], p=0.0134 | 同上 |
| P−K | +129 (+4.666pp), CI [3.146, 6.184], p=2.73e-9 | `stats_flash_c0.json::pairs.K_vs_P`（K 侧为 −129） |
| P−R | +28 (+1.013pp), CI [−0.362, 2.351], p=0.164（不显著） | `stats_flash_c0.json::pairs.P_vs_R` |
| R−S | +153 (+5.534pp), CI [3.906, 7.089], p=1.51e-11 | 同上 |
| GLM C0 S0/P/AR1/SkillOpt | 1626/1768/1891/1723（skillopt n=2764） | `glm_flash_pair_stats.json` |
| GLM C0 P−S0 | +97 (+3.508pp), CI [1.808, 5.208], p=5.33e-5 | 同上 |
| GLM C0 AR1−P | +45, p=0.0598 | 同上 |
| GLM orig AR1−P | +23 (p=0.329) = 救回 +6 + 回退减少 +17 | `stats_transitions.json::glm_orig` |
| Flash 历史池存在 | R1 无池，R2 rewrite 280/280 含池 | `ablation_preflight.json` |
| No-Pool-R2 最小成本（修正） | **969 calls**（复用 70 parent；含 parent 1039）/ ~5.0M tok（上限 7.75M）/ ~1.7–2.5h | `ablation_preflight.json::ablation_cost_est_corrected` |
| merge+compose+gate 探针（修正） | **339 calls** / 1.83M tok | 同上 |

## 6. 未完成 / 缺口

- **E09（open_analysis）**：行为收益 vs 真实知识获取的因果区分（需机制性实验，未做）；其余 E01–E14 均 closed；原始 Q01/Q02/Q03/Q13/Q14 closed，其余原始编号 unverifiable。
- **《12-28实验现状》原文件未在磁盘找到**：Q01–Q14 编号按任务清单与研究问题 Q1–Q6 重建，定义见 `build_matrix.py` docstring 与 summary §1。
- **Pool 消融 / 核心消融**：仅离线预检（`CORE_ABLATION_PREFLIGHT.md`），未执行（等待授权；新 API 预算与 run 目录）。
- **GLM 独立 Review**：尚未收到最终报告（材料包已发，pending），见 §6.2。
- **GLM C0 a0fix 列（`c0_a0fix`）**：仅在 per-item 合并表保留原值，未纳入新统计（GLM 正式 A0fix = P 口径见 summary §4 注）。

*本索引不改变任何冻结产物；不发起任何模型请求。*


## 6. 2026-12-30 第二轮补充

### 6.1 P 身份核验（`verify_p_identity.py` → `p_identity_check.json`）

- `freeze/P_skill.md` 文件字节 sha256 = `3fd67b5dfced73e55e277ecfd2e95e3f2b7742f1c86bca69f73bac051d8b6956`（8037 字节含末尾换行；文本 7981 字符）。
- clause digest（`parse_skill(P).sha256` = A0fix `committed_sha256` = `FREEZE.json` 的 P 身份）= `979b1229e4424cfa5bdf2b8a70232821a63015f9c34a08911cdc0625c28a5b08`。
- `final_skill.md` 与 `P_skill.md` 字节相同；`round_1_candidate.md`/`round_1_committed.md` 与 P 文件相同；`rounds.json` R1 `candidate_skill`/`skill` 文本 == P 文本。
- **正式终评实际注入的 Skill**：`ledger_FORM.sqlite` 中 `FORM/979b1229e442/*` 的 2,765 条请求，`## Skill` 段全部 == P 文本（0 条不同）；
  `FORM/c8c7bf6d1678/*`（R）2,765 条同样 == R 文本；S/K 前缀为 `FORM/40c8886c…`、`FORM/a4f8518c…`。→ **无内容不一致**，差异仅为哈希定义（文件字节 vs 章节 digest）。
- R1 rewrite prompt 的 `S_0` 段 == S0 原文（1797 chars）；R2 rewrite 的 `S_0` 段 == P 原文（7981 chars）；R1 gate 337 注入 == P；
  R1/R2 compose 的 base 分别是 S0+`\n\n` / P+`\n\n`。

### 6.2 GLM 独立 Review 状态

- GLM-5.2 + SkillOpt 完整实验的独立 Review **尚未拿到最终报告**：`for_review/review_glm52_appsplus_complete_20261229/` 是审查**材料包**
  （README/REVIEW_GUIDE/资产，12-29 打包），`for_review/incoming/` 下无对应回执；`for_review/review_followup/` 只有 12-17 的 round3 目录。
  → 状态保留为 **待完成（pending）**。本目录的机制分析（`APPSPLUS_ALGORITHM_LINEAGE_AUDIT.md` 等）是 Agent 内部分析，**不是**独立 Review。

### 6.3 原始 Q 编号与不可核验项

- 总控给定的原始定义：Q01 Flash C0 完整演化及冻结映射；Q02 Flash C0 完整评价面板；Q03 GLM C0 旧回答重判；Q13 统计复现、实际成本及有效题分析；
  Q14 历史开发暴露与近重复审计（均可核，已写入矩阵 `subject=original_qid` 行）。
- 原始 Q04–Q12、Q15–Q19：原件不在磁盘 → `unverifiable_original`（不覆写）；**原 Q09 = 数学线 AIME T-G**。
- 上一轮自建的 Q01–Q14 已重命名为 **E01–E14**（见 `APPSPLUS_FINAL_RESEARCH_SUMMARY.md` §1）。

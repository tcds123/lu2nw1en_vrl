# Evidence Index — 2026-12-28 APPS-Plus offline study (0 API calls)

All files under `outputs/offline_20261228_appsplus/` unless stated otherwise. Every number in the two reports traces to one of the files below; the raw per-item data are the `data/*.csv` files.

## Task book
- `outputs/stage5_agent_a/Agent-A_APPS-Plus_Offline_20261227.md` — **not found on disk** (searched `/`, `outputs/`, `docs/`, `for_review/`); the six research questions + deliverable names were taken from the user's 2026-12-28 instruction. Recorded as evidence gap E1.

## Scripts (reproduce in order: `bash reproduce_all.sh`, ~4 min, no network)
| script | purpose |
|---|---|
| `build_datasets.py` | `data/test2765_arms.csv`, `data/eval_glm_dev.csv` (559 formal-dev set, 13 GLM K=1 columns), `data/gate337.csv` |
| `tokens.py` | `data/token_usage.csv` (completion tokens, finish=length per arm; GLM journals + Flash/Pro sample files) |
| `analysis_glm.py` | `results_glm.json`, `out/analysis_glm.txt`: full-test accuracy strata, paired McNemar + bootstrap (10k, seed 42), AR1↔P transitions, 559-set repeat-sampling reliability, complementarity oracles |
| `analysis_q1.py` | `out/q1_decomposition.json`: S0-fail/S0-pass decomposition of AR1/P/SkillOpt gains (559 set + Test2765), exchangeability test |
| `analysis_crossmodel.py` | `results_crossmodel.json`: Flash/Pro panels (truncation decomposition, two-run agreement, repeat-sampling noise, skill∪skill vs sample∪sample oracles, Meta/Normal) |
| `analysis_harness.py` | `out/harness_rescore.csv`, `out/results_harness.json`: re-score stored responses of the 291 non-stdin items under a function-call harness (chroot jail, no network) |
| `../../scripts/offline_harness_audit.py` | `harness_audit/*.json` + `summary.json`: reference-solution pass under official vs function-call harness for the 291 non-stdin items |
| `crossmodel_data.py` | loader + consistency check of Flash/Pro `.samples.jsonl` files |

## Data files
- `data/test2765_arms.csv` — 2765 rows: `kind` (stdin 2474 / class_solution 260 / fn_style 31), `n_cases`, hard for s0/a0/a1/skillopt (TEST_EVAL 12-19) and p/ar1 (weekend formal, composed mini241+test1965+559rt).
- `data/eval_glm_dev.csv` — 559 formal-dev rows: base S0/A1/A0/SkillOpt, P hist (A0fix_dev), EXT, A2, AR1 dev, AR1 formal re-test, P formal re-test.
- `data/gate337.csv` — Gate337 rows: S0 reference + AR1.
- `data/token_usage.csv` — per-arm token/truncation stats.
- `tables/*.tex` + `tables/cross_model_table.csv` — paper tables (main, pairs, dev559, repeat-sampling, complementarity, truncation, Meta/Normal, budget).

## Source artifacts (read-only)
- `outputs/stage5_formal_20261219/TEST_EVAL/{result_*,journal_*}` — S0 1607, A0 1657, A1 1591, SkillOpt 1888/2764 (68.31%), Test2765.
- `outputs/weekend_20261226/appsplus/` — AR1 (sha 39bfe7c19d2e) dev 361, formal 352; P (sha e532394be865) hist dev 347, formal 351; Gate337 net +29; `freeze/FREEZE.json`, `cost.csv`, `mechanism.md`, `WEEKEND_REPORT.md`, `diagnosis/` (diagnosis_output.txt, skill_diff_vs_P.txt).
- `outputs/stage5_a2_main_v1/{mini_eval/A0fix_dev, mini_eval/A2_dev, A0fix/journal.sqlite}`; `outputs/stage5_a2_ext_v1/mini_eval/A0fix_ext_dev`.
- `outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md` (GLM SkillOpt 17598 chars).
- `outputs/flash_thinking_study_20261216/{unified_eval, unified_eval_off, evolve_v2, pro_3arm, stage1_evolver, stage4_skillopt, meta_set.json}`.
- `outputs/flash_thinking_study_20261216/evolver_ar/` (math line, read-only; AR1/AR2 val53 not promoted).
- `memory/{evolve-v2-test106-result, task1-parent-audit, meta-perq-audit-and-r-isolation, evolver-ar-final-result, pro-skillopt-complete, glm-fix-and-task5-status}-2026122*.md`.

## Evidence gaps
| id | gap | handling |
|---|---|---|
| E1 | `Agent-A_APPS-Plus_Offline_20261227.md` not on disk | six questions + required deliverables taken from the user message verbatim; recorded here |
| E2 | No per-question GLM K=1 scores for Flash/Pro math skill texts (they were never solved with the GLM APPS-Plus pipeline; would cost API calls) | cross-skill complementarity on GLM uses only the 6 Evolver skills + S0/A0/A1/SkillOpt; Flash/Pro complementarity measured on LiveMathBench K=3 |
| E3 | SkillOpt GLM run summary exists (`outputs/skillopt_appsplus_glm-5.2_20261206_202150/summary.json`: 20 steps / 6 accepts / 14 rejects / 1 epoch / train 785 / seed 42 / baseline selection 0.414 → best 0.535) but per-call journals / token counters are not in that dir | summary stats used; per-call cost comparison not done |
| E4 | Pro Evolver APPS-Plus 3-arm (.805/.797/.777) comes from a different evaluation package (`for_review/results/crossmodel_appsplus/pro`, `_recover_20261214` not present here); Pro 3-arm live math has S0+SkillOpt only | quoted only as secondary reference in report 2, not mixed into any table |
| E5 | Direct ablation (evidence-synthesis) not run (pre-registered trigger Mini559≥365 not reached); AR1 gain cannot be attributed per-rule | stated as limitation |
| E6 | GLM 3-arm LiveMathBench S0 run crashed (317/318 exception) and Enormal26 recheck is in progress (Agent B) | GLM LiveMath rows excluded from all tables |

## 2026-12-28 复核修订（v2）新增文件
| file | purpose |
|---|---|
| `crossmodel_appsplus.py` | APPS-Plus Flash/Pro 资产恢复 + 重算 → `data/flash2765_arms.csv`, `data/pro2765_arms.csv`, `results_crossmodel_appsplus.json`, `tables/table_flash_pro.tex`（Flash S0 2003/Arm1 2077/SkillOpt 1956；Pro _recover 三臂 2672；六臂 2667） |
| `harness_v2.py` | C0 判题 harness v2（D5 语义，chroot 逐对子进程，依赖注入，正负对照）→ `harness_v2/reference_validation.json`（class 249/260, fn_style 29/31）、`harness_v2_glm_rescore.csv`（4 臂 × 291）、`results_harness_v2.json` |
| `analysis_oracle559.py` | 等预算 Oracle Pass@2（PP 394 / AA 402 / 混合 400.5）、3×3 状态转移、优势回放 354 vs 随机 351.6 → `results_oracle559.json`, `tables/table_oracle559.tex`, `out/oracle559.txt` |
| `results_test2206_1965.json` | Test2206（2765−Mini559）/ Test1965 配对 CI + McNemar + 历史暴露审计 |
| `identity_check.json` | P(dafd3d69779d clause ↔ e532394be865 file) 与 AR1 身份/有效 system prompt 逐 journal 核验（全部相等） |
| `APPSPLUS_CROSS_MODEL_WINNING_MECHANISM_v1_superseded.md` | 旧版（LiveMathBench 主体）报告存档，不再作为正式证据 |
| `results_glm.json` 修订 | repeat_sampling 的 phi 公式修正（标准 phi 0.636 / 0.671，旧 −0.089/−0.129 作废）；kappa 0.648/0.657；ar1_formal_vs_p_formal 方向修正（49/48, net +1）；conditional_phi_by_S0 |
| `out/harness_rescore.csv`, `out/results_harness.json`, `harness_audit/` | 第一版 harness（有缺陷：依赖注入缺失、期望值解码错误）——作废，仅留档对照 |
| `reproduce_all.sh` | 补充 `crossmodel_appsplus.py`、`analysis_oracle559.py`、`harness_v2.py`（需要时）|

## 2026-12-28 总控复核后新增（C0 最终统计 / 13 题审计 / 收益分解 / Flash 预检；全部 0 API）
| file | purpose |
|---|---|
| `analysis_ref_audit.py` → `results_ref_audit.json`, `out/ref_audit.log` | 13 道参考解失败题逐题分类（8 expected 错 / 1 参考解类型错 / 1 harness 强制转换 / 3 缺 numpy·scipy）+ 独立对照程序（仅审计用，不计分） |
| `analysis_c0_final.py` → `results_c0_final.json`, `out/c0_final.txt`, `tables/table_c0.tex` | 原协议 vs C0 总表与配对（AR1 vs S0/A0/A0fix/SkillOpt/A1；Test2206/Test1965；stdin/class/fn），4 格、CI、精确 McNemar；C0 总 1626/1723/1768/1891 与总控反算一致 |
| `analysis_c0_sensitivity.py` → `results_c0_sensitivity.json`, `tables/table_c0_sensitivity.tex` | 排除 13 题 / 3 缺库题 / class 260 题的敏感性（结论不变） |
| `analysis_flash_decomp.py` → `results_flash_decomp.json`, `tables/table_flash_decomp.tex` | Flash 收益按题型精确分解（class +87/others −13/+74；class +104/others +17/+121；−17/−30/−47）；Pro 2672 三臂 + 2667 六臂分列 |
| `harness_v2_glm_rescore_extra.csv` | A0/A1 两臂在 291 少非 stdin 题上的 harness_v2 重评（供 C0 A0/A1 总数） |
| `preflight_fixtures.py` → `results_preflight_fixtures.json` | 合成 fixture：已知答案的 class-Solution 程序经 harness_v2 通过（3/3）；D5 路由题数 = 291 |
| `FLASH_UNIFIED_APPSPLUS_PREFLIGHT.md` | Flash 完整 A0fix-AR 统一算法验证预检（首页 7 问 + 10 点核验 + 成本/进程/阻塞项） |
| `c0_maps.json` | 原协议/C0 逐题 hard map（s0/a0/a1/p/ar1/skillopt） |

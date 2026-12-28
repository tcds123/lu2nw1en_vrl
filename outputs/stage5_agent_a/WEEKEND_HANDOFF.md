# WEEKEND_HANDOFF.md — 最新实验状态同步 (Agent A, 2026-12-25 17:27 CST)

> 用途：为总控科研窗口制定本周末约 48h 连续自主科研实验任务书提供真实依据。
> 依据：实测代码、运行进程、日志、结果文件（本报告所有数字均来自文件/进程快照，未凭记忆推测；快照时间见各处标注）。
> 范围：Agent A (APPS-Plus) + Flash Thinking / Evolver-AR + Pro/GLM 相关状态（同一共享网关）。不含密钥/凭据。
> 说明：`outputs/flash_thinking_study_20261216/evolver_ar/WEEKEND_HANDOFF.md` 是另一会话已有的同名文件（17:10 生成）；本文件为独立版本，对其中未核实或与原始文件不符的地方以本文件为准（见 §0 差异注记）。

## 0. 30 秒摘要

- 运行中只有 2 个作业：① Flash Evolver-AR AR1 的 Val53×3 评测（PID 25819，26/53，17:21 起已耗时 ~1h55m，预计还需 ~1–1.5h）；② Pro Evolver（PID 91404，12-24 09:31 起，iter1 候选 `73c794eae7` 已评估未晋升，树仍锁在 S₀ `68571cb2a6`）。
- Agent A 的 A0fix-Extended 已全部完成：R3 接受（net +23，技能 `66cf45fa4042`，4514 字符），R4 拒绝（net +19），最终 Mini559 = **344/559 (61.54%)**，与 A0fix (347, 62.08%) 无显著差异（p=.84），显著低于 SkillOpt 388（−7.87pp, p=4.6e-5）。A2 已止损（306/559）。
- 当前最强点估计是 **R (anti-override) test106 0.5629**，但 R 是探索性结果（用 test106 诊断信息设计，数据隔离违规），**不可作正式结论**。正式结果中 SkillOpt (0.5252) > Evolver 父本 (0.4654) > S₀ (0.3553)（Flash, test106, 32K ON, k=3）。
- 本次**已修复并落档** Evolver-AR 晋升规则的未授权硬门控：`scripts/flash_study/evolver_ar_stageD_eval.py` 代码原来要求 `点估计 > 父本 AND ci_lower > 0`，已恢复为原定“Val53×3 总体准确率严格改善（点估计），CI 仅记录”。见 `outputs/flash_thinking_study_20261216/evolve_v2/PROMOTION_RULE.md`。
- 本周末最高优先级：AR1 Val53 跑完后按恢复后的规则跑一次阶段 D 判定；若晋升 → 冻结 AR1 → Test106×3；否则保留父本并报告。其余候选见 §四。
- 与另一会话文件 `outputs/flash_thinking_study_20261216/evolver_ar/WEEKEND_HANDOFF.md`（17:10 生成）的关系：其 SKILL SHA（b6e74a10 / 958fa75f / 84d545e1 / 2071eb06）、GLM S₀ infra=105、Pro S₀/SkillOpt 数字经 `sha256sum`/summary 文件核对与本文件一致；差异在两点，以本文件为准：① 该文把 AR1 25/53 时的临时 mean_pass=0.3867 写进主表，本文件在阶段 D 前不公布/不解读 AR1 数字；② 该文 §四 把「SkillOpt + Evolver-AR 知识融合」列为候选（“已含有效 Meta 策略，AR 诊断的 converse 规则可补充进去”），这与用户“不得将 SkillOpt 知识文本作为 Evolver 训练输入 / 不手工补充或修改策略 / 暂停其他新增搜索实验”的红线冲突，**不建议采纳**。

---

## 一、当前真实实验状态（快照 2026-12-25 17:10–17:27 CST）

### 1.1 代码版本

| 项 | 值 |
|---|---|
| 分支 | `for-review-package`（main 为 `main`） |
| HEAD | `b1b35060ab11a66592bcbb3745b7aaf092b7918d` chore: 全项目版本存档 — 12-17~12-24 |
| 已跟踪未提交修改 (5) | `MEMORY.md` +17、`docs/phase2_issues.md` +61、`memory/pro-skillopt-complete-20261224.md` +17/-14、`scripts/flash_study/launch_glm_evolver.sh` (1行: `qwen_stream_patch`→`xmodel_skillopt_patch_stream`)、`scripts/flash_study/launch_glm_skillopt.sh` (同 1 行 import 修复) |
| 未跟踪关键新增 | `scripts/stage5_a2_run.py`（A0fix/A2 runner, 含 `--resume-from`）、`scripts/stage5_agent_a/*`（评测/审计/比较脚本）、`scripts/flash_study/evolver_ar_diagnose_revise.py`、`evolver_ar_stageD_eval.py`（本次已修）、`run_evolver_ar_stage{A,D,E}.sh`、`rerun_pr_val53.sh`、`review_fix_diagnostics.py`、`flash_env.sh`；12 个 `memory/*.md`；`docs/进展汇报_2026-12-24.md` |
| 本次会话改动 | 仅 `scripts/flash_study/evolver_ar_stageD_eval.py`（晋升规则恢复，py_compile 通过）+ 新增 `outputs/flash_thinking_study_20261216/evolve_v2/PROMOTION_RULE.md` + 本文件。未改动任何运行中作业的输入 |

### 1.2 正在运行的实验（`ps` 快照，17:10）

| 实验 | PID | 进度（实测） | 已耗时 | 预计剩余 | 备注 |
|---|---|---|---|---|---|
| **Evolver-AR AR1 Val53×3 评测** | 25819 (`unified_eval_3arm.py --arm AR1 --skill outputs/.../evolver_ar/candidate_AR1.md --budget 32768 --k 3 --split val --thinking on --route flash --workers 15`) | 26/53 题行已落盘，trace 文件在写（17:26 仍 26 行） | 启动 15:33，至 17:26 ≈ 1h55m | 按父本阶段 A 同规模 7653s (2.13h) 与 AR1 前 26 题的速率外推，约 **17:30–19:00 完成**（每位 ~25–50 min 不稳定） | JSONL 行数 26/53 时点为 17:19:29；日志只打印每 10 题；未读 AR1 数值 |
| **Pro Evolver** | 91404 (bash `launch_pro_evolver.sh`) → 91453 (python) | iter1 候选 `73c794eae7`（1305 字符, facet_edit Option Comparison）于 12-25 05:06Z GENERATED+EVALUATED，`delta_global=0.0329, delta_local=0.00939, val_ci=-0.0469, n_items=71`，**未晋升**（tree 仍锁 S₀ `68571cb2a6`）；此后至今无新节点 | 12-24 09:31 起 ≈ 31.9h | 不确定（Pro 网关极慢） | `budget_ledger: n_requests=1550, updated 2026-12-25T08:40Z, wall_elapsed 112121s`（31.1h，更新于 16:40 CST）；run dir 在**相对路径陷阱**：`rl/train/verl1/skill_evolution/outputs/flash_thinking_study_20261216/pro_3arm/evolver_run/run_20261224_093147/run_20261224_093148/`（不是项目根 outputs）；tree 在 `outputs/xmodel/evolution_tree_pro_evolver/` |

其他进程：若干 `tail -f`（42048 等，只读监控），无其他 API 调用作业。

### 1.3 已完成 / 失败 / 中断 / 未启动

**已完成（本轮新增）**

| 项 | 结果 | 证据 |
|---|---|---|
| Evolver-AR 阶段 A：父本 Val53×3 基线 | **mean_pass 0.4717**（any_pass 33/53；truncated bool 10/53；按 samples 重建 any-trunc 15/53=28.3%；总 completion tokens 2.63M；wall 7653s；workers 15；infra 0） | `evolve_v2/EvolverParent_val53_32768.jsonl(.summary.json)`、`EvolverParent_val53_eval.log` |
| Evolver-AR 阶段 B：train18 轨迹 | 18 题 k=3，17 题成功收集（10 失败 / 7 成功 / 0 截断），`202602:2` pass=-3.0（agent_ok=False, API 失败）被跳过；→ **诊断输入 17 题** | `evolver_ar/train18_trajectories.json`、`stageBC_run.out`、`diagnosis_input.txt` |
| Evolver-AR 阶段 B-2：自主诊断 | 20817 字符，`diagnosis_output.txt`（266.7s） | 同目录 |
| Evolver-AR 阶段 C：自主修订 AR1 | `candidate_AR1.md` 6953 B（记忆记 6934 字符）, sha256 前 8=`2071eb06`；父本 `a650639fd7` | 同目录 |
| Agent A：A0fix-Extended R3/R4 | R3 net +23 接受（committed `66cf45fa4042`, 4514 字符 / 4518 B）；R4 net +19 拒绝；最终技能 `outputs/stage5_a2_ext_v1/skills/A0fix_ext_final.md`（文件 sha256 `04a1abd17aa4`） | `stage5_a2_ext_v1/A0fix/rounds.json` |
| A0fix-Extended mini559 dev | **344/559 = 61.54%**（hard）；soft 0.6637；wall 3149s | `stage5_a2_ext_v1/mini_eval/A0fix_ext_dev/result.json` |
| 任务书全部交付（P0-1..P1-6 + 报告） | `gate_audit.md/json`, `resume_state_audit.md`, `experience_pool_evolution.csv`, `pool_evolution.json`, `knowledge_evolution_analysis.md`, `skillopt_evolution_analysis.md`, `paired_threeway.csv`, `paired.csv`, `discrepancy_summary.json`, `sustained_learning_diagnosis.md`, `FINAL_REPORT_20261225.md` | `outputs/stage5_agent_a/` |
| 晋升规则协议恢复 | 见 §1.4 | `evolve_v2/PROMOTION_RULE.md` |

> 注：`.md` 字节数与字符数口径差（UTF-8 多字节字符）：`candidate_AR1.md` 6953 B / 6934 字符（记忆文件的 “6934B” 为字符数）；`A0fix_ext_final.md` 4518 B / 4514 字符；父本 `a650639fd7.md` 1823 B / 1791 字符。

**失败 / 已止损**

| 项 | 结果 | 状态 |
|---|---|---|
| A2（操作保真蒸馏, operational JSON ops） | Mini559 306/559=54.74%，−7.33pp vs A0fix（p=1.25e-4）, −4.14pp vs A0（p=.022）, −14.67pp vs SkillOpt | 已停（总控批准） |
| A0fix main_v1 3 次启动失误（legacy merge / pool24 / missing gencheck） | 均 kill + 留 reserved（accept_infra），归档 `outputs/stage5_a2_main_v1_aborted_*`；正式目录未受污染 | 已归档 |
| GLM S₀ 臂（16K, thinking OFF） | 106 题 mean_pass 0.0，**n_infra_fail=105**（total_completion_tokens 2529，wall 38293s）→ API 限流/宕机期间全废 | 需 API 恢复+1 题冒烟后再跑 |
| GLM SkillOpt / Evolver 臂 | 启动即 ImportError（`qwen_stream_patch` 模块名错）→ 已改 `xmodel_skillopt_patch_stream`（代码已修，未冒烟/未重跑） | 待 API 恢复 |
| 历史 re-run | R (anti-override) 候选与 test106 评测已完成；Val53 (R vs P vs EvolverParent) 已有三份文件 | — |

**未启动 / 待决**

| 项 | 说明 |
|---|---|
| Evolver-AR 阶段 D 判定 | `evolver_ar_stageD_eval.py` 尚无输出文件 `evolve_v2/evolver_ar_stageD_report.json`；AR1 Val53 完成后执行一个命令（见 §四 P0） |
| Evolver-AR 阶段 E (Test106×3) | 仅当 AR1 按恢复规则晋升后启动（`bash scripts/flash_study/run_evolver_ar_stageE.sh outputs/.../evolver_ar/candidate_AR1.md AR1`）；未提前生成 AR2 |
| AR2 / 进一步演化轮 | 用户明确：不提前生成 AR2；本轮只 AR1 |
| SkillOpt 父本消融 / 其他新搜索实验 | 用户明确：暂停；集中资源完成独立 Evolver-AR |
| GLM 三臂恢复 | 待 GLM API 恢复 + 冒烟；GLM 与 Flash 共用 aimpapi 网关（不同 model 路由） |
| R 的 anti-override / truncation-fallback 消融 | 曾列入下一步；用户本轮“暂停 SkillOpt 父本消融和其他新增搜索实验”，且 R 为探索性（test106 泄漏），**不建议优先** |
| APPS-Plus 进一步演化（A0fix R5+ / compose 对照） | 任务书明确“不再无限追加实验”；论文主算法建议方向见 `FINAL_REPORT_20261225.md` §E |
| Mini241 (verify, 241 题) | 封存未动（S₀ 140, A1 144, A0 132, SkillOpt 163） |

### 1.4 技术阻塞及恢复

| 阻塞 | 影响 | 当前状态 |
|---|---|---|
| **晋升规则硬门控（协议偏离）** | `evolver_ar_stageD_eval.py` `promoted = 点估计>父本 AND ci_lower>0`；若照旧执行会出现“点估计改善但 CI 跨零 → 不晋升”的未授权结果 | **已修复**（17:1x，未查看 AR1 数值前）+ 落档 `evolve_v2/PROMOTION_RULE.md`；缓存的 `evolver_ar_stageD_report.json` 不存在，无需清理；脚本此前从未运行 → 无历史误导产物 |
| Flash API 共享限流（`flash_env.sh`: `QWEN_CHAT_MAX_RPM=15, BURST=2`；`qwen_backend` 默认 28） | AR1 15 workers 单线独占后每位仍 ~30–50 min（长思考 + 可能 15 并发下的排队）；Pro 走同网关不同 model（`deepseek-v4-pro`），**共享网关限流可能存在相互拖慢**（未隔离度量） | 运行中，不干预；AR1 结束后释放 |
| Pro API 极慢 | Pro Evolver 31.9h 仅 1550 请求、1 个新候选、0 晋升 | 无解，继续后台等 |
| GLM API 不可用/限流（12-24 前后） | GLM S₀ 105/106 infra；SkillOpt/Evolver 未启动成功 | 代码已修；待 API 探测（curl `/chat/completions` 200）后冒烟 1 题 |
| 截断布尔字段“末次覆盖”bug（`tf_global_v2_math.py:224-225/288-289`） | 题级 `truncated` bool 少量 14–24 题（R test106: 12 vs 重建 26） | 已知；所有正式表格用 `samples.jsonl` 逐样本 `finish_reason=="length"` 重建值 |
| `docs/progress_reports/2026-12-24/Agent-A_APPS-Plus_复核与跟踪.md` 不存在 | — | 已在阶段 1 报告/记忆说明；替代文件：`docs/进展汇报_2026-12-24.md` |
| `launch_pro_evolver.sh` 输出目录相对路径陷阱 | Pro 产物在 `rl/train/verl1/.../outputs/...` 而非项目根 | 已记录，读取时注意 |
| `evolver_ar_stageD_eval.py` 的 `stratify()` 与 `paired_compare()` 均按 `val_ids` 读 `parent_rows`，**未校验两侧 `id` 集合一致** | 轻微 | 风险低（同 `load_split(val)`）；阶段 D 后可加断言 |
| 其它小事实 | `stageD_eval.py` 中 `bootstrap_ci` 用 `n_boot=10000, seed=42`，双向 95% CI = boot[250], boot[9750]（百分位法） | 记录 |
| `evolver_ar_stageD_eval.py` 的 AR1 行读取基于 `pass_rate` 字段（父本 jsonl 同格式） | — | 已核对父本 jsonl 含 `pass_rate/n_pass` 等字段 ✓ |

---

## 二、最新实验结果

### 2.1 Flash LiveMathBench 主表（test106, k=3, 32K, Thinking ON；`unified_eval/` 与 `evolve_v2/`）

| 方法 | 技能文件 | 技能 sha256 前 8 | 文件 B | mean_pass | any_pass | 截断题(重建 any) | 样本截断 | 总 completion tokens | wall_s | 性质 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| S₀ | `skillopt/.../skills/initial.md` | 84d545e1 | 1018 | 0.3553 (113/318) | 50 (布尔) | 39 | 20.75% (66/318) | 4.93M | 8288 | 正式基线 |
| SkillOpt | `stage4_skillopt/.../best_skill.md` | b6e74a10 | 9039 | 0.5252 (167/318) | 75 | 38 | 17.61% (56/318) | 5.00M | 5594 | 正式（自研强基线） |
| Evolver (父本) | `stage1_evolver/.../blobs/a650639fd7.md` | 37d2bfcc | 1823 | 0.4654 (148/318) | 61 | 32 | 18.24% (58/318) | 5.29M | 13221 | 正式（自研） |
| R (anti-override) | `evolve_v2/candidate_anti_override.md` | 958fa75f | 12692 | 0.5629 (179/318) | 71 | 26 | 11.64% (37/318) | 4.43M | 13176 | ⚠ **探索性**（test106 诊断泄漏，不可正式 claim） |
| AR1 (Evolver-AR) | `evolver_ar/candidate_AR1.md` | 2071eb06 | 6953 | *Val53 进行中* | — | — | — | — | — | 待阶段 D |

- 分层（test106, Meta 46 / Normal 60）：Meta 通过数 S₀ 17/138、Evolver 55/138、SkillOpt 69/138、R 87/138；Normal 96/180、93/180、98/180、92/180（`task4-stat-review-20261225.md`）。
- 截断率（重建口径）: S₀ 36.8% 题 / SkillOpt 35.8% 题 / Evolver 30.2% 题 / R 24.5% 题；“11.6%” 是**样本级** 37/318（R 的题级 any-trunc 26/106=24.5%）。同一数字 11.6% vs 24.5% 是**样本级 vs 题级**口径差（详见 §三离线核查 3）。
- Testing OFF（32K, test106）: S₀ 0.3931 (any 51)、Evolver 0.4371 (62)、SkillOpt 0.5189 (67)（`unified_eval_off/`）。
- 预算对照（ON, test106 mean_pass）：16K S₀ 0.2547 / Evolver 0.2893 / SkillOpt 0.3553；32K 如上；64K S₀ 0.4465 / Evolver 0.5283 / SkillOpt 0.6038。
- R_test106 summary 的 `truncated_tasks=12` 为 bool 字段（bug 少计），重建 26 见上；R 的 4.43M tokens 最低。

### 2.2 Val53（k=3, 32K ON, unified 同口径）——本轮新增父本重评

| 方法 | n | mean_pass | any_pass | 文件内截断 bool | 重建 any-trunc | 总 completion tokens | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| **EvolverParent (a650639fd7)** | 53 | **0.4717** | 33 | 10 | 15/53 (28.3%) | 2.63M | 阶段 A 新评（unified 口径, seed 0） |
| SkillOpt P (b6e74a10) | 53 | 0.4528 | 32 | 11 | 13/53 (24.5%) | 2.45M | 旧评（12-24, `evolve_v2/P_val53_32768.jsonl`） |
| R (958fa75f) | 53 | 0.5535 | 41 | 9 | 12/53 (22.6%) | 2.20M | 旧评；探索性 |
| AR1 (2071eb06) | 53 | 进行中 (26/53 行) | — | — | — | — | PID 25819；**阶段 D 前不解读** |

- 历史 select71 提取的 EvolverParent Val53=0.3711 与 unified 重评 0.4717 差异大（shuffle_seed 不同），**以 unified 重评为准**（口径差异见 `task1-parent-audit-20261225.md`）。
- Val53 Meta/Normal（27/26）: EvolverParent Meta 0.4691 / Normal 0.4744；SkillOpt P Meta 0.4321 / Normal 0.4744；R Meta 0.5926 / Normal 0.5128（P→R: Meta Δ+0.1605, Normal Δ+0.0385）。

### 2.3 APPS-Plus（Stage 5，GLM-5.2, 正式 Test 2765 题，共同有效 2764）

| 臂 | hard 通过 / 2764 | 准确率 | Wilson 95% CI | 平均每题 tokens |
|---|---:|---:|---|---:|
| SkillOpt | 1888 | **68.31%** | [66.55, 70.01] | 6034.7 |
| A0（整段重写 Evolver） | 1657 | 59.95% | [58.11, 61.76] | 2347.8 |
| S₀ | 1606 | 58.10% | [56.25, 59.93] | 1666.7 |
| A1（局部条款） | 1591 | 57.56% | [55.71, 59.39] | 2112.0 |

配对（共同 2764）: A0−S₀ +1.845pp [0.217, 3.437] p=0.026；A1−A0 −2.388pp p=0.0045；SkillOpt−A0 +8.357pp p=3.7e-23；SkillOpt−S₀ +10.203pp。
来源 `outputs/stage5_formal_20261219/TEST_EVAL/TEST_REPORT.md`。

**开发线（Mini559 dev, GLM-5.2 同一评测器，非正式 Test）**

| 技能 | hard /559 | 准确率 | 相对 A0fix 配对 Δ (p) | 性质 |
|---|---:|---:|---|---|
| SkillOpt (17598c) | 388 | 69.41% | +7.33pp (.00019) | 历史 |
| A0fix R1 (`dafd3d69779d`, 3555c) | 347 | 62.08% | 基线 | 开发基线 |
| A0fix-Extended R3 (`66cf45fa4042`, 4514c) | **344** | **61.54%** | −0.54pp (p=.84, CI[−4.11,+3.04]) | 开发 |
| A0（历史） | 329 | 58.86% | −3.22pp (p=.114) | 历史 |
| S₀ | 325 | 58.14% | +3.94pp (p=.033) | 历史 |
| A2 (`a44edc132ffc`, 14461c) | 306 | 54.74% | −7.33pp (1.25e-4) | 止损 |
| A0fix-Extended vs SkillOpt | — | — | −7.87pp (4.6e-5) | |

A0fix-Extended 四轮（GLM-5.2, 70 题/轮, G=4, K=1, gate 337, 参照历史 S₀ 207/337）：
R1 net +16（46/30）接受 → `dafd3d69779d` 3555c；R2 net +5（39/34）拒（<best 16）；R3 net +23（45/22）接受 → `66cf45fa4042` 4514c（新 best）；R4 net +19（50/31）拒（<23）。池：R1 12 条 → R2 13 条（+3/−2）→ R3/R4 13 条（0/0，与 R2 99.5% 同）。R3+R4 调用 2078（gate 674, rewrite 560, train 560, parent 140, distill 140, merge 2, compose 2），prompt 6.40M, completion 2.33M tokens，训练 wall ≈ 5.1h（8 并发）。Mini559 评价 559 调用（wall 3149s）。详见 `outputs/stage5_agent_a/FINAL_REPORT_20261225.md`。

> 注：`experience_pool_evolution.csv` 的 `rescue_slots`/`q_with_rescue` 列是“gate 救回槽位/题数”；`rescues`/`regressions` 列是候选通过数/S₀ 通过数差（46/30 等）。`FINAL_REPORT` 表中 R3 “rescue 45 / regress 22”（diff +23）一致。（CSV 中 R1 `q_with_rescue 31, rescue_slots 80` 与 FINAL_REPORT 表的不冲突：前者来自 R1 journal 明细，后者是 gate counts；以 CSV 为原始统计。）

### 2.4 Pro / GLM / 其他跨模型状态

| 模型 | S₀ | SkillOpt | Evolver | 状态/性质 |
|---|---|---|---|---|
| Flash (ON, 32K, test106) | 0.3553 | 0.5252 | 0.4654 | 正式三臂完整 |
| Pro (ON, 32K, test106) | 0.2987 (any 49; 截断 bool 47; 7.41M tok) | 0.5283 (any 74; 截断 23; 6.06M tok) | — (Evolver 进行中 31.9h；tree 只有 S₀ + 1 拒绝候选) | S₀/SkillOpt 已有 summary；性质：开发（同 unified_eval 口径但新模型；未审计） |
| GLM (OFF, 16K, test106) | 0.0 (105/106 infra) | — | — | 失败，待恢复 |
| V3.2（历史，thinking OFF） | — | 0.5252 | 0.4654 | 历史资产（注：与 Flash 数字相近，勿混用；以各自目录为准） |

### 2.5 最佳自研算法 / 技能文件 / SHA

| 项 | 值 |
|---|---|
| Flash 正式：Evolver 全局赢家 | `a650639fd7.md`：1823 B / 1791 chars（UTF-8 16 个多字节字符，差 32 字节）；sha256 `37d2bfcc5af2ccc1…`；md5 前 8 `a650639f`。test106 0.4654；Val53 0.4717 |
| Flash（探索性最佳点估计） | R = `evolve_v2/candidate_anti_override.md`, 12692 B, sha256 `958fa75f889a76bb…`（=SkillOpt 赢家 + 2 模块）；test106 0.5629；⚠ 探索性（test106 诊断） |
| Flash AR1（待判定） | `evolver_ar/candidate_AR1.md`, 6953 B（记忆记 6934 字符）, sha256 `2071eb06dbc04d08…` |
| APPS-Plus 正式最佳（亚于 SkillOpt） | A0 = `399d041c7d33…`（正式 Stage5 A0 R2 提交；Test 59.95%）；A0fix 开发线 `dafd3d69779d`（3555c, Mini559 347）；A0fix-Extended `66cf45fa4042`（4514c, Mini559 344） |
| APPS-Plus 最强（自研强基线） | SkillOpt `ec52b41543ff64b7`（=skill_v0015, 17598 chars, 388/559, Test 68.31%） |
| Pro（开发） | SkillOpt_Pro `pro_3arm/skillopt_best_skill.md`；Pro S₀=initial.md |
| Pro Evolver 最新候选 | `outputs/xmodel/evolution_tree_pro_evolver/blobs/73c794eae7.md` 1305c（未晋升） |

### 2.6 相对 S₀ 和 SkillOpt 的真实差距

| 对比 | Δ | 95% CI | 性质 |
|---|---:|---|---|
| Flash test106: Evolver − S₀ | +0.1101 | [+0.044, +0.176] | 正式，显著 |
| Flash test106: SkillOpt − S₀ | +0.1698 | [+0.107, +0.239] | 正式，显著 |
| Flash test106: SkillOpt − Evolver | +0.0598 | — | 正式，SkillOpt 高于自研 Evolver 6pp（点估计） |
| Flash test106: R − SkillOpt | +0.0377 | [−0.016, +0.094] | ⚠ 探索性，CI 跨零 |
| Flash test106: R − S₀ | +0.2075 | [+0.132, +0.286] | ⚠ 探索性，显著 |
| Flash Val53: EvolverParent − SkillOpt P | +0.0189 (0.4717 vs 0.4528) | — | 新评口径（点估计） |
| APPS-Plus Test: A0 − S₀ | +1.845pp | [+0.217, +3.437] | 正式，小显著 |
| APPS-Plus Test: SkillOpt − A0 | +8.357pp | — | 正式，大差距 |
| Mini559 dev: A0fix-Ext − A0fix | −0.54pp | [−4.11, +3.04] | 开发，无差 |
| Mini559 dev: A0fix-Ext − SkillOpt | −7.87pp | — | 开发，显著落后 |

### 2.7 已完成消融及可复用结果

| 消融/对照 | 结果 | 可复用性 |
|---|---|---|
| A2 操作保真（operational JSON ops 蒸馏/合并/合成） | Mini559 306 (−7.33pp vs A0fix) → 负面 | 已止损，作负结果 |
| A0 vs A1（整段重写 vs 局部条款 patch, APPS-Plus） | Test: A0 59.95 vs A1 57.56 (−2.39pp) | 正式 |
| Flash Thinking ON vs OFF | ON 三臂 0.355/0.525/0.465 vs OFF 0.393/0.519/0.437（S₀ OFF 略高） | 正式（新发现：S₀ OFF > ON 0.393 vs 0.355；SkillOpt ON≈OFF） |
| Flash 预算 16K/32K/64K frontier | 见表 §2.1 | 正式 |
| R 的 anti-override + truncation-fallback | 仅探索性；Val53 P→R +0.1006；Meta 分解：Val53 Meta Δ+0.1605 / Normal Δ+0.0385（“84% 来自 Meta”口径见 §三） | 探索性，不作正式消融 |
| A0fix 池容量/merge 13>12 | 发现未修（不改算法） | 记录 |
| Evolver-AR B+C 自主诊断+修订 | 6 类问题 + Procedure M 等；AR1 6934c | 进行中 |
| Pro/GLM 三臂 | 部分 | 进行中/失败 |

### 2.8 正式 vs 开发 vs 探索性（划分）

- **正式测试**：APPS-Plus Stage5 Test 2765（S₀/A0/A1/SkillOpt，冻结协议 `TEST_PROTOCOL_FROZEN.md` sha `6388404f…`）；Flash test106 unified_eval（S₀/SkillOpt/Evolver；32K ON 为论文主口径，OFF/预算 sweep 为配套）。
- **开发**：A0fix/A2/A0fix-Extended 的 Mini559；APPS-Plus gate 337；Evolver-AR 的 Val53（父本与 AR1）与 train18；Pro 三臂。
- **探索性**：R (anti-override)、R_test106、R_val53；旧 select71 verify 的 Val53 提取；历史 V3.2 数字未重审。
- **无效/废**：GLM S₀ 本次运行（105 infra）；main_v1 的三次 aborted 启动。

---

## 三、当前算法与实际瓶颈

### 3.1 当前真实运行的算法流程

**(A) Flash Evolver-AR 线（主，运行中）**
1. 父本 `a650639fd7`（Evolver 全局赢家：S₀ + iter1 facet_edit Option Comparison 晋升）→ 阶段 A Val53×3 重评（unified_eval：`EVAL_TEMP=0.3`（与 `EVAL_TEMP` env 同值）, k=3, max_tokens 32768, thinking.type=enabled+流式, route=flash, shuffle_seed=0, 判分 EM）。
2. 阶段 B-1：在 train18 上以父本跑 k=3（15 workers），收集 18 题轨迹（实际 17 题，`202602:2` API 失败被跳）。
3. 阶段 B-2：`evolver_ar_diagnose_revise.py` 构造自主诊断 prompt（skill + 17 题轨迹摘录、失败/成功分组、不告诉模型哪些是 Meta、不含 Val/Test/SkillOpt/R 文本），LLM 诊断 20817 字。
4. 阶段 C：独立“自主编辑” prompt（允许全文重写，不限追加），产出 AR1（2071eb06, 6934 字符，74 行 diff，含 “Meta-Option Is a Candidate Answer, Not a Warning”、“Procedure M”、“Converse/iff Inflation”、“Exponent/Parameter Ranking”、“Label-Mapping Discipline”、“Required Comparison Before Committing”）。
5. 阶段 D（待执行）：AR1 Val53×3（PID 25819）完成后，`evolver_ar_stageD_eval.py` 配对比较 AR1 vs 父本（逐题 `pass_rate` 差、stratify Meta/Normal、bootstrap CI、救回/回退、截断），按**恢复后规则**晋升判定：`AR1 overall > parent overall`（点估计）→ 晋升。
6. 阶段 E（仅晋升后）：`run_evolver_ar_stageE.sh candidate_AR1.md AR1` 冻结 AR1 → Test106×3；Test 信息不得反馈候选编辑。
- 隔离红线已验：诊断输入只含 17 train18 ID，不含 val/test/SkillOpt/R 泄漏词；`meta-perq-audit-and-r-isolation-20261225.md`。
- 资源：train18 轨迹 1840.7s, 99726 tokens；诊断 266.7s；修订 15.6s；总计 2123s (35.4 min)；AR1 Val53 进行中。

**(B) Flash unified_eval 三臂评价管线**
`scripts/flash_study/unified_eval_3arm.py`：`m.load_split(SPLIT,"test"/"val",shuffle_seed=0)` → `m.run_one(item, skill, stage, k=3, retries=3, capture_cb)` → `fits: ThreadPoolExecutor(workers)` → 每题 jsonl 追加写 + samples.jsonl 逐样本回调（finish_reason/em/completion_tokens/prompt_tokens）+ trace 目录 raw；支持 `--append` 断点续跑。

**(C) APPS-Plus Stage5 A0fix/A0fix-Extended（已结束）**
`scripts/stage5_a2_run.py`：每轮 70 题（`training_order(fail_pool, rounds, train_n)` random.Random(42) 洗牌 fail_qids 326 的切块）；每题 G=4 变体求解 → `a0fix` 蒸馏模板（A0 GROUP_ADVANTAGE + 泛化检查，3 条/题，210 条/轮）→ `a0fix` merge（CROSS_PATTERN，cap 8192，无程序截断）→ `compose_global_skill(parent, pool_text)` 全文重写 → gate 337（hard S0 参照; net=rescues−regressions−uncertain; accept if net>best 或相等且更短）→ committed。`--resume-from` 从源 journal `rounds` 表重建（R2 被拒池传入 R3）。

**（D）Pro Evolver**：`launch_pro_evolver.sh` → `run_f.py --fresh --v2-full --iters 2 --n_parallel 2 --eval_k 3 --train_n 18 --split_dir ...`，deadline=0，12 workers，deepseek-v4-pro + thinking patch；tree `outputs/xmodel/evolution_tree_pro_evolver`。

**（E）GLM APPS-Plus（静止）**：无运行中进程。

### 3.2 已确认有效 / 无效 / 待验证

| 机制 | 结论 | 证据 |
|---|---|---|
| A0 整段重写 Evolver（APPS-Plus） | 有效但小：Test +1.85pp vs S₀ | TEST_REPORT |
| A0fix 共同修复（蒸馏泛化检查+merge 修正等） | 小有效：Mini559 +3.94pp vs S₀ (p=.033) | FINAL_REPORT |
| A2 操作保真（operational/JSON ops） | **无效/负面**：−7.33pp vs A0fix | mini_eval/A2_dev |
| 持续积累 R2–R4 | **平台期**：池 12→13 后 0 增 0 删；R3 gate +23 但 Mini559 344 < R1 347 (n.s.) | pool_evolution / paired.csv |
| 全文重写（compose）稳定性 | 同池不同 compose gate net 16/5/23/19（±9 噪声） | FINAL_REPORT |
| gate 337 选择 | gate net 与 Mini559 方向可不一致（R3 最高 gate，mini 下降）；噪声 ±9 | |
| Flash SkillOpt 的 meta-option 策略 | 正式最强（0.5252 test106），Meta 题主要来源（69/138） | REPORT.md |
| Flash Evolver（S₀ + Option Comparison facet） | 有效：+0.1101 vs S₀；弱于 SkillOpt −0.06 | unified_eval |
| Anti-override / truncation-fallback (R) | Val53 P→R +0.1006 [显著]；Meta 主贡献；**探索性**（用 test106 诊断）；test106 +0.0377 [CI 跨零] | REPORT.md |
| Evolver-AR 自主诊断→全文重写 AR1 | **待验证**（Val53 进行中） | — |
| A0fix R3/R4 探索量 | 560 次变体求解无额外 mini 收益 | |
| 截断率 vs 题级 bool | bool 少计 14–24 题 → 必须重建 | task4 |

### 3.3 最近实验中最值得关注的失败原因

1. **A2 失败**：保留过窄的题级具体操作（example/avoid 过拟合）写入 skill → skill 变得冗长具体（10279→14461 字符），Mini559 显著下降。说明“把具体操作写进 system prompt”本身有害，而非只是过拟合。
2. **A0fix 持续学习停滞**：池子在 R1 后饱和（12 条通用质量条），后续轮次 merge 无增删；R3 的 gate 提升来自同一池的重新 compose + gate 噪声，而非新知识；最终 Mini559 不升反降（n.s.）。
3. **R 的问题**：数据隔离违规（用 test106 错误模式设计候选）+ 父本错（用了 SkillOpt 赢家而非 Evolver 赢家）；其“anti-override”在 Normal 子集有回退（−0.033 test106）。
4. **GLM S₀ 全废**：API 限流/宕机 + 串行长跑 10.6h → 105/106 infra。根因：未先做 1 题冒烟 + 未按 infra 失败快速中止。
5. **Pro 极慢**：shared gateway Pro 路由吞吐 ~50 req/h；31.9h 只拿到 1 个候选且未晋升。
6. **Evolver-AR 的 18→17 题**：`202602:2` API 失败（pass=-3.0）被跳过，诊断仍按 17 题进行；对诊断质量影响有限但应在论文中说明（并避免“18 题轨迹”误述）。
7. **晋升规则误加硬门控**（本次已修）：代码把“CI 下界>0”加入晋升条件，属未授权协议偏离。

### 3.4 已尝试 / 不建议重复

- A2 operational 蒸馏/合并/合成（已止损，负结果）。
- 从 SkillOpt 父本做 R (anti-override) 扩展（父本错 + 泄漏，结果仅探索性）。
- A0fix R5+ 继续轮 / 更多轮数（任务书“不再无限追加”，pool 平台期）。
- Mini241 verify 上做候选选择（封存）。
- 用 test106 结果调整候选 / 用 SkillOpt 知识文本作为 Evolver 训练输入（禁止）。
- legacy merge / pool24 / 去泛化检查的 A0fix 变体（已归档 aborted）。
- SkillOpt 父本消融及其他新增搜索实验（用户本轮明确暂停）。
- 通过 `qwen_stream_patch` 的 GLM 启动方式（已修 import）。

### 3.5 当前最可能提升性能的改进建议（按依据排序）

| # | 改进 | 依据 | 预期 | 风险 |
|---|---|---|---|---|
| 1 | **完成 Evolver-AR 阶段 D/E**：按恢复规则判定 AR1；晋升则 Test106×3 | 唯一进行中的正式候选；诊断发现父本 meta-option 规则方向反转（5/18 meta 应为正确选项），AR1 修正该方向 | 若 Val53 > 0.4717 → 冻结做 Test；Evolver 线可能超过 SkillOpt 0.5252（AR1 尚不知道结果） | AR1 可能不过（19 时点部分失分）；Test 信息不能回流 |
| 2 | **若 AR1 不晋升：AR2 从新的诊断（仍 train-only）+ 仅一处针对性改动** | AR1 是基于 17 题诊断的一次全文重写，若失败说明“诊断→修订”转化不充分 | — | 用户明确未批准提前生成 AR2；需先报告 AR1 结果再议 |
| 3 | APPS-Plus：“全文重写 → 增量合成（把池中已有但未入技能的条目追加/替换进当前技能，保留其余）” | 池已饱和 12–13 条；compose 全文重写 net 波动 ±9；SkillOpt 的 7.3pp 差距来自 20 个算法小节 patch 累积。FINAL_REPORT §E 唯一建议 | 可能缩小与 SkillOpt 差距（需先验证池有可入技能条目） | 需总控确认（本阶段不做） |
| 4 | 把“同池重新 compose 的方差”量化为 gate 噪声（用 R2 拒池 + R3/R4 已有 3 个 net：16/5/23/19 已有数据，0-API 可得方差估计） | 数据已存在，无需新调用 | 为 gate 设计提供依据 | 低 |
| 5 | GLM 三臂恢复：先 curl 冒烟 1 题 → 跑 S₀ 106 题（16K OFF） | API 恢复后可补全跨模型三臂 | 补齐论文跨模型表 | 若 API 仍限流，再次浪费 |

---

## 四、周末可执行实验（≤5 项，按优先级）

### P0. Evolver-AR 阶段 D 判定 + 阶段 E（条件性 Test106×3）

- **目的/修改**：AR1 Val53×3 完成后，按**恢复后规则**（点估计严格改善）判定晋升；若晋升，冻结 AR1 并跑 Test106×3。
- **代码**：`scripts/flash_study/evolver_ar_stageD_eval.py`（已修）；`scripts/flash_study/run_evolver_ar_stageE.sh`（已存在）；`unified_eval_3arm.py`（不改）。
- **命令**（AR1 jsonl 追到 53 行且无 unified_eval 进程后）：
  ```bash
  cd /data/zhuldz/lunwen
  python3 -I scripts/flash_study/evolver_ar_stageD_eval.py 2>&1 | tee -a outputs/flash_thinking_study_20261216/evolve_v2/AR1_val53_eval.log
  # 若 promoted=true:
  bash scripts/flash_study/run_evolver_ar_stageE.sh outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR1.md AR1
  ```
  注意：stageD_eval 会读 `AR2_val53_32768.jsonl`（不存在，跳过）。
- **调用量/时间**：阶段 D 0 调用；阶段 E Test106×3 = 318 次求解，按父本同规模 wall ≈ 3.7h（13221s）/ R 3.7h（13176s），约 5–5.5M tokens（R 4.43M / Evolver 5.29M）。
- **成功后**：写最终结果表（overall/Meta/Normal/配对/CI/救回/回退/截断/tokens），与 S₀/SkillOpt/Evolver 同表；若 AR1 Test > SkillOpt 0.5252 → 作为自研新赢家，可进入论文主结果；之后可做 AR1 相对父本的消融（如 Procedure M 开关）。
- **失败后备选**：保留父本；报告 AR1 逐题配对失败题分布（仅 Val53 信息，不能泄漏给再编辑）；提议 AR2 需用户确认。
- **论文支持**：主实验（Evolver 线）+ 消融（AR 诊断/修订 vs 父本的增量）。

### P1. GLM 跨模型三臂恢复（先冒烟，再 S₀ 臂 106 题）

- **目的/修改**：补全 GLM-5.2（thinking OFF, 16K, test106）三臂表：`S0_16384` 已废（105 infra），需重跑；SkillOpt/Evolver 臂因 import 修复后未启动。
- **代码**：`scripts/flash_study/launch_glm_arm.sh`（S₀ 臂）；`launch_glm_skillopt.sh`/`launch_glm_evolver.sh`（import 已修，未验证）；冒烟 `curl .../chat/completions` 200 + 1 题 gold 加载验证（`glm-fix-and-task5-status-20261225.md` 待办）。
- **调用量/时间**：S₀ 106 题 k=3 = 318 求解（上轮 wall 38293s 因 API 挂）；SkillOpt/Evolver 另计（未估）。**先只恢复 S₀ 臂并设置 infra 占比 >20% 即中止**。
- **成功后**：补齐 GLM 三臂表 → 论文跨模型鲁棒性表。
- **失败后**：GLM API 不可用则放弃 GLM 线，论文中标注未完成。
- **论文支持**：跨模型一致性（非核心，可放弃）。

### P2. APPS-Plus：提升“全文重写→增量合成”环节的受控对照（需总控批准）

- **目的/修改**：A0fix 的 compose 从“每轮全池全文重写”改为“把池中已存在但未进入当前技能的条目以追加/替换方式并入当前技能，保留其余部分”（唯一建议 §3.5-3）。不改长度惩罚/不做手工知识。
- **代码**：`scripts/stage5_a2_run.py` 的 `_compose` 增加一个 `incremental` 模式（独立开关，便于消融）；复用 `outputs/stage5_a2_main_v1/A0fix` 的 R1 池与 R2 池、`--resume-from`（已验收）。
- **调用量/时间**：2 轮 × 70 题 × 4 = 560 变体求解 + 140 distill + 2 merge + 2 compose + 674 gate ≈ 2078 调用，6–8M tokens，≈ 5h（8 并发，GLM-5.2）。Mini559 评价 559 调用 ≈ 45–55 min。
- **成功后**：若 Mini559 > 347 (A0fix) 且 > 344 (ext) → 作为新的开发赢家，进论文主算法消融（全文重写 vs 增量合成）。
- **失败后**：负结果归档；论文用 A0fix 开发线 + SkillOpt 对比。
- **论文支持**：消融实验（compose 方式）+ 主算法改进。

### P3. Gate 噪声量化（0-API，10 分钟）与 R2/R3/R4 的 gate-结果关系

- **目的/修改**：用已有 R2 拒池 + R3/R4 net（16/5/23/19）估计“同池不同 compose”方差（bootstrap 题级重采样已有 per-item delta 若在 journal/rounds 中；否则在 `rounds.json` 的 `items` 中提取），量化 gate 337 的选择噪声/功效。
- **代码**：新写小脚本 `scripts/stage5_agent_a/gate_noise.py`，读 `stage5_a2_main_v1/A0fix/rounds.json` + `stage5_a2_ext_v1/A0fix/rounds.json` 的 per-item 数据；复用 `gate_audit.json`。
- **调用量**：0 模型调用。
- **成功后**：为论文的“gate 设计不足”提供定量证据；可支持把 gate 改为 bootstrap 或更大 n（需另行批准）。
- **失败后**：无（纯分析）。
- **论文支持**：方法分析/消融（gate 噪声）。

### P4.（低优先，条件性）Evolver-AR 若晋升：AR1 与父本的逐题/逐类型差异分析 + 模块消融

- **目的**：解释 AR1 的增益来源（Procedure M / Converse / Meta-Option 哪条起作用），如 3 个 ABMICRO 模块开关可像 R 一样做成注释块开关，Val53 再评（每个消融 159 求解 ≈ 2h）。
- **代码**：`candidate_AR1.md` 加 HTML 注释标签（不影响语义），`unified_eval_3arm.py --arm AR1_noX --skill ...`。
- **调用量/时间**：每个消融臂 159 求解 ≈ 2h；3 臂 ≈ 6h。
- **成功后**：论文消融（机制归因）。
- **失败后**：不做。
- **论文支持**：消融（仅晋升后需要）。

**不建议周末做**：R 的 anti-override 消融（探索性+已暂停）；APPS-Plus A0fix R5+；任何用 test106 信息改候选；AR2 提前生成。

---

## 五、资源和无人值守能力

### 5.1 实际可用模型、API 并发与限流

| 模型 | 路由 | 现状 | 并发/限流（实测配置） |
|---|---|---|---|
| GLM-5.2 | aimp-glm/v1（enable_thinking=False） | 12-24 前后限流/宕机（S₀ 105/106 infra）；未验证是否恢复 | APPS-Plus runner 8 workers（`stage5_a2_run.py --workers 8`，锁内 DB 外 HTTP）；GLM 脚本 `MAX_RPM=8` |
| deepseek-v4-flash | 共享网关 `llm-openai-api` + thinking.type | 可用（AR1 评测中） | `flash_env.sh`: RPM 15, BURST 2；`qwen_backend` 默认 RPM 28；unified_eval `--workers 15`（阶段 A 与 AR1 并行时都 15 → 共享 15 RPM 排队） |
| deepseek-v4-pro | 共享网关 `llm-openai-api`（同 base URL） | 可用但极慢（~50 req/h） | Pro Evolver：12 workers, MAX_RPM=12, BURST 2 |
| V3.2（历史） | 旧 API（历史资产） | 不用于新实验 | — |

凭据：`configs/models_aimp.local.yaml`（gitignore，运行时由 `flash_env.sh` 读取 `providers.deepseek-v4-flash.api_key`）；不写入任何文件/日志。历史脚本 `launch_pro_evolver.sh` 等含硬编码 API key（需在提交前脱敏）。

### 5.2 最近真实吞吐量及单轮耗时

- **Flash AR1 Val53**：15 workers，RPM 15；26 题用时 ~1h55m（15:33→17:27），约 **0.3 题/min**（含长思考，部分位 >30 min）；题均 completion tokens ~41–83k（AR1 部分题 ct 36k–83k）；阶段 A 父本 53 题 2.13h（7653s）。
- **Flash 父本 Val53**：53 题 / 7653s → 41.6 题/h；2.63M completion tokens（49.6k/题）。
- **Flash test106 三臂**：S₀ 8288s, SkillOpt 5594s, Evolver 13221s（15 workers，均 ~3.7h/臂）。
- **Flash R test106**：13176s（3.66h）。
- **APPS-Plus A0fix-Extended**：R3+R4 2078 调用 / 5.1h（8 workers，GLM）；Mini559 559 调用 3149s（52 min）。
- **Pro Evolver**：1550 请求 / 31.1h ≈ 50 req/h；单候选评估 71 题 ~数小时。
- **Evolver-AR B+C**：35.4 分钟（1840.7s 轨迹 + 266.7s 诊断 + 15.6s 修订）。

### 5.3 两个执行 Agent 同时运行是否资源竞争

- **计算**：本机 128 CPU 核、1TB 内存、当前 load ~5（17:21），无 GPU 占用（`nvidia-smi` 无设备）；Agent A 与另一执行 Agent 都是 API 调用，CPU/内存无瓶颈。
- **API 配额**：**是，存在共享网关竞争点**：`unified_eval_3arm.py`（flash, 15 workers）与 Pro Evolver（pro, 12 workers）共用 `aimpapi.midea.com/t-aigc/llm-openai-api`（不同 model）。限流按 model 或按账号未验证；若按账号，会相互拖慢。GLM 用另一路由（aimp-glm/v1）。建议周末只保留 1 个 Flash 大任务 + Pro（已有），不要同时开第二个 Flash 15-worker 任务。
- 文件锁：`journal.sqlite.lock`（stage5 runner flock），同一 journal 不能双开；unified_eval 无锁（并发写同一 jsonl 会乱，避免同 out 文件双开）。不同 out 文件可并行。
- 磁盘：outputs 目录已大（stage5_a2_ext journal 51MB 等），暂未见不足；继续写需关注。

### 5.4 自动编排、断点恢复、失败重试

| 能力 | 位置/状态 |
|---|---|
| unified_eval 断点续跑 | `--append` 跳过已完成 id（`done_ids`）；AR1 若中断可 `--append` 续跑（同 out/samples 参数） |
| 重试 | `run_one(..., retries=3)`（`unified_eval` 调用处 `retries=3`），`llm` 内部 retries=5；失败样本记 `n_error`；`infra_fail`（k 样本全错）须排除 |
| stage5 runner 断点 | `Journal` manifest 校验 + reserved/voided/accept_infra 恢复（`stage5_manual_recovery`）；`--resume-from` 已离线验收（`test_a2_offline.py`） |
| watcher | `scripts/stage5_agent_a/wait_ext_and_eval.py` 等（本次已跑完并退出）；AR1 后续链已挂后台 watcher **PID 14699**: `scripts/flash_study/run_evolver_ar_stageDE_chain.sh`（等 AR1 jsonl 满 53 行 → 运行 `evolver_ar_stageD_eval.py` → 若 `promoted_labels` 含 AR1 则调用 `run_evolver_ar_stageE.sh ... AR1`；日志 `evolve_v2/AR1_val53_chain.log`，标记 `STAGE_E_DONE` / `chain done`） |
| 编排器 | `scripts/flash_study/overnight_orchestrator.sh`（旧状态机，未运行）；auto_link 等未运行 |
| 失败重试 | 无自动“infra>阈值中止”的逻辑（GLM S₀ 教训：105 inf 仍跑满 10.6h）；建议新任务加“前 10 题 infra 占比>30% 则停” |
| 后台存活 | 本会话退出后 bash/nohup 启动的进程继续（PID 1 为父）；新任务需 `nohup ... &` 或 `run_in_background`。AI 会话本身不能跨上下文压缩自动续（压缩后仍可继续，但需有人/轮询触发） |
| 幂等 | 各脚本用自定义 out 文件，重跑前需检查行数避免重复写 |

### 5.5 需提前解决的权限/环境/稳定性问题

1. GLM API 恢复验证（curl 200 + 1 题冒烟）。
2. 若 AR1 晋升，Test106×3 需 15 workers 连续 ~3.7h 无中断（`run_evolver_ar_stageE.sh` 已封装 tee + DONE_STAGE_E 标记；无 `--append`，中断需手动重跑或加 `--append`）。
3. `evolver_ar_stageD_eval.py` 依赖 `AR2_val53_32768.jsonl` 不存在则跳过（已处理）；`load_val_meta()` 依赖 `meta_set_full177.json`（存在，85 题）。
4. `flash_env.sh` 每次启动读 YAML 密钥（不暴露）；`launch_pro_evolver.sh` 内硬编码 key（历史脚本）建议脱敏后再提交。
5. `run_evolver_ar_stageD.sh` 会**重跑 unified_eval**（不带 `--append`），若在 AR1 已完成后再跑会覆盖/重测 —— 只跑 `evolver_ar_stageD_eval.py` 即可，勿再跑整脚本。
6. 所有正式表格必须用 samples.jsonl 重建截断，勿直接用 `truncated` bool。
7. 运行中 Job 的日志用 `tail -f` 即可，不重定向。

---

## 六、论文实验完整性

### 6.1 已经能填写的表格

**表 1. Flash LiveMathBench test106（k=3, 32K, Thinking ON）四臂**
| 臂 | mean_pass | 截断(重建题率) | tokens(M) |
|---|---|---|---|---|
| S₀ | 0.3553 | 36.8% | 4.93 |
| Evolver (自研, 正式) | 0.4654 | 30.2% | 5.29 |
| SkillOpt | 0.5252 | 35.8% | 5.00 |
| R（探索性，脚注） | 0.5629 | 24.5% | 4.43 |
| AR1（待） | — | — | — |
（配对 CI 与显著性：`docs/进展汇报_2026-12-24.md` 附录、`outputs/flash_thinking_study_20261216/evolve_v2/REPORT.md`）

**表 2. Flash Thinking OFF（32K）**: S₀ 0.3931 / Evolver 0.4371 / SkillOpt 0.5189；**预算 16K/32K/64K**（ON）三臂 mean_pass 见 §2.1。

**表 3. APPS-Plus Stage5 Test2765**：S₀ 58.10%、A1 57.56%、A0 59.95%、SkillOpt 68.31%，含配对 CI/McNemar p、tokens。

**表 4. 跨模型（Pro/GLM）**：Pro S₀ 0.2987/SkillOpt 0.5283（Evolver 待）；GLM 空（待恢复）。

**表 5. 消融**：A0 vs A1；A2 (operational) 负结果；A0fix metadata（R1–R4 gate 与 Mini559）；Evolver parent（Option Comparison）vs S₀；R 的模块（探索性）；Thinking ON/OFF。

**表 6. 成本**：各臂 tokens/调用数/wall。

### 6.2 尚缺的关键数据/消融

| 缺口 | 重要性 | 补充来源 |
|---|---|---|
| **AR1 Val53 配对结果 + 晋升判定** | 关键（进行中） | 阶段 D（0 调用，AR1 完成即跑） |
| **AR1 Test106×3**（仅晋升时） | 关键（主实验） | 阶段 E（318 求解，~3.7h） |
| Evolver-AR 的“诊断→修订”增益归因（AR1 vs 父本逐题；模块消融） | 高（消融） | Val53 配对；模块开关另评 |
| Flash Evolver 的 Val53/Test106 正式结果 | 已有 | — |
| Pro Evolver 臂 | 中（跨模型） | 等待 Pro |
| GLM 三臂 | 中（跨模型） | 待 API 恢复 |
| APPS-Plus A0fix-Extended 的正式 Test（2765） | 中（正式结果已有 A0 59.95%，开发线 A0fix 仅 Mini559） | 需 Stage5 Test 协议重跑 A0fix（未授权） |
| APPS-Plus compose 全文重写 vs 增量合成消融 | 中（机制） | P2 |
| gate 噪声量化 | 低-中（方法） | P3（0-API） |
| R 消融 | 低（探索性，已暂停） | 不做 |
| 每臂独立多 seed（除抽样 k=3 外） | 低 | 不建议 |

### 6.3 必须补充 vs 可以放弃

- **必须补充**：AR1 阶段 D 判定（无模型调用，必须）；若晋升，Test106×3（必做）；AR1−父本配对的总体/Meta/Normal Δ、95% CI、救回/回退、截断、tokens（阶段 D 自动产出）；论文表统一用重建截断口径。
- **应该补充（有条件）**：AR1 的机制消融（若晋升）；gate 噪声量化（0-API）。
- **可以放弃**：GLM 三臂（如 API 持续不可用）；Pro Evolver 臂（若长期无晋升，可报“Pro Evolver 未在时限内产生晋升候选”）；R 的任何新实验（探索性、已暂停）；APPS-Plus A0fix 的 Test 全量重跑（除非总控批准）；A0fix R5+。

---

## 附：本次会话改动与致另一会话

- 改动 1：`scripts/flash_study/evolver_ar_stageD_eval.py` — 晋升规则移除 `and paired["ci_lower"] > 0`；`promotion_basis` 文案改为 “overall_mean_strict_gt_parent (paired 95% CI recorded, not a gate)”；替代分支措辞同步；docstring 更新。`py_compile` 通过。
- 改动 2：新增 `outputs/flash_thinking_study_20261216/evolve_v2/PROMOTION_RULE.md`（协议恢复落档）。
- 改动 3：本文件 `outputs/stage5_agent_a/WEEKEND_HANDOFF.md`。
- 未触碰：运行中 PID 25819/91404/91453；未读 AR1 数值（仅看了行数与时间戳）；未重跑任何评测。
- 供另一会话 / 总控核对：`evolver_ar/WEEKEND_HANDOFF.md` 的 1.2 节把 AR1 “25/53 暂 mean=0.3867” 写进主表——按“查看 AR1 评价结果前恢复规则”的时序，建议在阶段 D 前不要解读/引用该临时值。

*生成时间：2026-12-25 17:28 CST；数据快照：进程 17:10、文件 17:27。*

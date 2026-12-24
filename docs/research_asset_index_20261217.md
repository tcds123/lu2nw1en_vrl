# 研究资产复用索引（2026-12-17 维护轮）

> 目的：让下一个 agent 30 秒内回答「这个实验做过没 / 有没有现成代码 / 缓存能不能复用 / 为什么停了 / 这数还能不能引」。
> 本文件只做**索引**，不替代权威文档：结果以 `for_review/EXPERIMENTS.md` 与 `for_review/results/README.md` 为准，
> 算法以 `for_review/ALGORITHM_MATH.md` / `for_review/ALGORITHM_APPSPLUS.md` 为准。**不要**再新建第二套索引。

## 0. 先读什么

1. `for_review/RESEARCH_STATUS.md` — RQ1~RQ8 假设→证据→结论。
2. `for_review/README.md` §3.2.0（两条线机制不同，避免混述）、§3.9（三条主线速览）。
3. `docs/phase2_issues.md`（最近的坑：评测算子、deadline、max_tokens 单例、溯源）。
4. `memory/` 最近 10 条（`MEMORY.md` 顶部）。
5. 本文件 §3/§4 查「已有资产 / 缓存能不能用」。

## 1. 推荐入口（当前仍在使用）

| 用途 | 入口 | 备注 |
|---|---|---|
| 新算法本地 pilot（当前主线） | `scripts/skill_local_pilot.py`（主 agent 在改） | 12-17 起；GLM Bolton 历史 Val 40 题，四臂，193 调用上限 |
| 新算法 dry-run 自测 | `scripts/skill_local_pilot_mock.py`, `scripts/test_skill_local_pilot.py` | 0 API |
| APPS-Plus 评测（统一契约） | `scripts/stage5_52_evaluator_parity.py`（离线夹具） + Stage 5 jail | D5/v2/独立契约差异见 round3 |
| APPS-Plus 单臂 Test 评测（历史） | `scripts/rq3_run_eval_test_s0.py`（`--arm s0/skillopt/evolved`） | 写 `arm_{arm}_test_cache.json` + summary（skill_path/skill_bytes） |
| APPS-Plus Val S0 重新判 | `scripts/p0_val395_s0_runner_v2.py` | v1 已被 v2 替代 |
| LiveMath 判题/评测 | `rl/train/verl1/skill_evolution/runf_lib/tf_global_v2_math.py`（+ `eva/tf_global_v2_aime.py`） | `EVAL_DEADLINE_S=5400` 对 Thinking 过短（issue 12-17） |
| SkillOpt 真臂训练 | `for_review/code/skillopt_core/engine/trainer.py`；APPS-Plus 适配 `rl/train/verl1/skill_evolution/code/json2parquet_skillopt.py` | ⚠️ native APPS-Plus rollout 接口用 `evaluate(response, test_code)` 无签名 → fn-call 可能错喂（round3） |
| APPS-Plus Evolver（D5） | `rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py` | D5 逐用例子进程、全过才 hard=1 |
| Stage 5（付费 NO-GO 待批） | `scripts/stage5_formal_run.py A1`（在跑）+ `scripts/stage5_run.py` | 账本/Audit 口径见 `docs/stage5_*_20261216.md` |
| 离线复核（包内） | `for_review/verify/offline_check.py`（29 PASS/0 FAIL/1 SKIP）、`verify/verify_offline.py`（28/0） | 改 MANIFEST 后必须重跑 |

**已废弃 / 别再用**：`rq3_b_eval_test_s0.py`（缺 GLM 流式补丁，被 `rq3_run_eval_test_s0.py` 取代）、`p0_val395_s0_runner.py`（v2 取代）、`outputs/rq3/_superseded_netgate_wrongscale_20261206_181251/`、`outputs/livemath_midL2_eval_20261209_092940_INVALID_budgetbug/`、`for_review/archive/20261202/`（旧包，仅历史）。

## 2. 判题器：实际用途与限制

| 判题器 | 位置 | 用途 | 限制 |
|---|---|---|---|
| `_evaluate_d5` | `tf_skill_optimizer_appsplus.py:384-532` | APPS-Plus 生产判题：list 参数还原、类/函数入口、返回值比对 | 旧 run 的 D5 在 native SkillOpt 接口下可能错喂（round3）；`runner_v2_contract_route` 只改路由，不改 D5 fn-call |
| `appsplus_eval_v2.evaluate_v2` | `for_review/code/appsplus/appsplus_eval_v2.py`（镜像） | 独立契约 v2：stdout/入口/参数/比较都不同 | 与 D5 只在函数题 hard 上全量一致（213/861）；类型/入口/长度/fallback 不等价 |
| `appsplus_eval_runner.runner_v2_contract_route` | `for_review/code/appsplus/appsplus_eval_runner.py` | 统一评测层（路由/元数据） | 不是新判题器 |
| 独立契约 scorer | round3 `scripts/replay.py` + `judging/contract_replay_summary.json` | 第三轮参考；23 夹具 | 只用于离线复核 |
| Stage 5 沙箱 evaluator | `scripts/stage5_52_evaluator_parity.py` | 生产同款（chroot+seccomp no-net） | 与历史 evaluator 有 1 题（4367）分歧（issue 12-16） |
| LiveMath choice/numeric judge | `runf_lib/tf_global_v2_math.py` | LiveMath/AIME | 不经过 APPS-Plus D5 路径 —— 不受 fn-call 错喂影响 |

## 3. 各模型/任务的已有 S₀ 与关键结果（「做过没」）

| 线 / 模型 | S₀ | 最好结果 | 是否可继续引用 | 来源 |
|---|---|---|---|---|
| LiveMath × V3.2 test106 | `68571cb2a6`（1017 字符） | Run E 原版 +6.92、Run B +6.60、G₃ +5.66、LEAF2 +8.18（回顾择优） | ✅ 可引用（注：LEAF2 共享基线不可区分） | `for_review/results/livemath_v32/` |
| LiveMath × V3.2 select71 | 同上 | SkillOpt P0-D +7.23（1,481 calls 下限） | ✅ 可引用 | 同上 |
| LiveMath Run F | 同上 | 12 候选 0 晋升 | ✅ 负结果资产 | `results/runF_evolution_tree/` |
| APPS-Plus × GLM-5.2 test2765 | `glm-5.2/test_s0_cache.json` | 真 SkillOpt .6864、Routed .6429、Soft .5931 | ⚠️ **历史分数，待评分/材料绑定复核**（round3）；排序 SkillOpt>Routed>S₀≈Soft | `for_review/results/crossmodel_appsplus/glm-5.2/` |
| APPS-Plus × V4-Pro test2765 | `pro/formal_test/.../test_s0_cache.json`（_recover_20261214） | Evolver .8050 vs S₀ .7972（+0.79 n.s.）；vs SkillOpt +2.79（n2689）/ +2.66（三臂 n2672） | ⚠️ 历史分数；Evolved 技能 = Dec iter3 `06ed548f7126`（已更正，无 prompt 哈希收据） | `for_review/results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/` |
| APPS-Plus × Flash test2765 | `flash/flash_baseline/flash_audit.json` | Arm1 2077 vs S₀ 2003 = +2.68pp p=8e-4；vs SkillOpt +4.38 | ⚠️ 历史分数（D5 判题）；正式 Arm1 = A/K/K iter1 `9cd6d602e4e6` | 同上 |
| Flash Select71 基线（Thinking） | `flash_s0_k5_cache.json`（mean 0.2366） | k=3@32K mean 20.66% | ✅ 描述性（RQ2 锚点） | `for_review/results/thinking_3arm/` |
| Flash RQ2 预算扫描 | 16K/32K/64K | acc 8.5%→20.7%→23.9% | ✅ | `outputs/flash_thinking_study_20261216/` |
| Pro SkillOpt/Train | `for_review/results/crossmodel_appsplus/pro/skillopt_train/` | S0 组件空文件（`skills/skill_v0000.md` 0 字节）；配置 initial.md 1797 字符**未加载** | ✅ 身份已澄清（round3） | `round3/skills/skill_diffs.md` |

## 4. 缓存能不能复用？（先答这几个问题再决定）

**复用前必须核对 6 项**：模型版本｜实际完整 prompt（skill 哈希）｜题目 ID 与数据版本（split 文件）｜生成参数（temp/max_tokens/thinking/stream）｜判题协议（D5? v2? legacy?）｜历史使用状态（是否被用作选择/门控/训练反馈）。

| 分类 | 含义 | 例子 |
|---|---|---|
| **直接复用评分** | 同模型、同 prompt、同数据、同判题协议、同参数 | `p0_3_expansion` 的 Val 395 S0（v2 runner）；`flash_s0_k5_cache.json`（select71 k5 32K） |
| **可复用回答，需重判** | response 仍在（非只存 response_chars），判题协议要换 | `s0_results.jsonl`（V3.2 65 题，有 content）；GLM Val S0（有 response 缓存） |
| **仅历史分析，不能当新实验公平对照** | 判题/选择口径不纯或被历史使用（Val 已用于门控、Test 已用于选择） | 所有**历史 Val 重判**（如 round3 的 Pro Step3 62/99）；`appsplus_skillopt_flash` cap-300；`p2_mechbucket` 旧批 |
| **必须重新生成** | response 未落盘（只有 response_chars）或不满足上述任一 | Flash Arm1/S₀ chunks（只 response_chars）；任何要用新 skill 的 run |

**已知「不能直接复用」的坑**
- 相同题号 ≠ 相同题集：见 `for_review/README.md` §8 已知缺陷（split 原文件 test_code 未 truncate，Issue #152）。
- 相同模型名 ≠ 相同模型：`skillopt_smoke_model_identity_20261215.md`（trainer 默认回退覆盖）。
- 相同 run 的不同 cache 目录：`formal_test_20261211` vs `_recover_20261214`；`_backup_*`；`*.pre*.bak`。
- D5 重建缓存（`s0_cache_val_d5.json`）与 legacy harness 缓存口径不同（337 legacy vs 355 D5）。
- `for_review/results/crossmodel_appsplus/flash/appsplus_evolver_flash_tf_run_log_20261113_pilot.json` 是 11-13 试验，不是正式 Arm1。

## 5. 统计 / 配对 / 预算脚本

| 脚本 | 用途 |
|---|---|
| `scripts/bline_test_analysis.py` | GLM 正式 Test 配对 |
| `scripts/pro_test_analysis.py` | Pro 正式 Test 配对（注意它把 06ed 记作 evolver_iter3，现在正确） |
| `for_review/verify/make_glm_paired.py` | GLM 四臂全交叉配对（`glm_all_pairs.json` 的来源） |
| `for_review/verify/verify_offline.py` / `offline_check.py` | 包内离线复核（数字复算） |
| `scripts/stage5_52_budget.py` | Stage 5.2 预算口径（4,156 调用/9.79M token 上限） |
| `scripts/p0_budget_guard.py` | 预算护栏 |
| `scripts/flash_study/budget_compare.py`, `stage_profiler.py`, `samples_profiler.py` | Flash Thinking 计算画像（85.8% 在 paired eval） |
| round3 `scripts/analyze.py`, `replay.py`, `fixtures.py` | 第三轮离线分析/重放（仅 Val） |

## 6. 已经有的重要消融 / 负结果（别再重做）

| 已排除 / 已知 | 来源 |
|---|---|
| expand/overlay/crossover 在 Run E v3、Run F 0 晋升；crossover 在 n=71,k=3 结构封死 | RQ5，`docs/livemath_original_vs_redesign_20261209.md` |
| Run E v3 温启动（从 G₄）0 晋升，40,250 calls 纯开销 | `outputs/livemath_runE_v3_warm_20261207_160553/` |
| Run F 12 候选全 KEEP-PARENT，持久化树 V1–V7 PASS 但 0 提升 | `for_review/results/runF_evolution_tree/` |
| meta 子集增益（n46），非 meta 60 题 10 行 L2 CI 全跨 0 | `for_review/results/livemath_v32/midL2_eval_*` |
| 「Thinking 不可用 = 推理太长」已撤销：字段 bug + 非流式 | `docs/flash_thinking_rootcause_20261214.md` |
| Soft/Net 门控（全有效对 mean delta）无效；Routed（S₀-fail）有效；Routed 对回归结构性盲 | `for_review/RESEARCH_STATUS.md` RQ3 |
| 「GLM Routed > SkillOpt」已撤回（Soft 误标） | `EXPERIMENTS.md` §3.3.2 |
| 「LEAF2 最好」不被支持（共享基线不可区分） | `results/livemath_v32/common_paired/SUMMARY.json` |
| cap=8192 是 token 预算合理默认（8192 vs 16384 不显著） | `for_review/results/aime/token_budget_ablation_aime/` |
| 防截断 skill 主动进化 = tool mismatch，已放弃 | `docs/truncation-defense-final-report-20261123.md` |
| 第二轮 D5↔v2「137 条翻转」归因已撤回（适配器混入先前的 driver） | `review_followup/285be1c/round3/report_round3.md` |
| 候选合并实验：无依据，不做 | `round3/analysis/rule_evidence.md` |
| SkillOpt 在 stdin=list 题退化是机制假说（未验证） | `docs/phase2_issues.md` 12-17 |

## 7. 数据与 split

| 路径 | 内容 | 注意 |
|---|---|---|
| `data/appsplus_seed42_boltonsplit/` | APPS-Plus train 785 / val 394 / test 2765（`split_manifest.json` counts）；原始 790/395/2765 | 契约审计（`docs/p0_3_expansion_contract_audit.md`）；test 原样，仅 S₀/SkillOpt 公平用 |
| `data/appsplus_capped_seed42/` | train 80 / val 100 | **旧 split，cap-300 子集专用，勿与 2765 混** |
| `data/skill_benchmarks/`、`data/offline/` | 其他 | — |
| split 口径 | 见 `docs/p0_3_train_val_expansion_recommendation.md`（包内不含 data/） | 原文件 test_code 未 truncate（Issue #152）→ 复判必须先 `truncate_test_code` |

## 8. 一个 3 分钟清单（新实验前）

1. `grep -rn "<关键词>" for_review/EXPERIMENTS.md for_review/RESEARCH_STATUS.md docs/` — 做过没？
2. 看 `for_review/README.md` §3.2.0 确认这条线的「候选生成机制」是整段重写还是 patch。
3. 判题器用哪个？D5 还是 v2？是不是 native SkillOpt 接口（fn-call 风险）？
4. 缓存：6 项核对（§4 上表）；Test 是否已被历史使用过（若是，只能历史分析，不能当独立测试）。
5. 预算：`docs/next_round_api_budget.md`、`docs/stage5_*`；是否要用户授权。
6. 写结果前：先 `docs/phase2_issues.md` 查同类坑；写完后跑 `verify/offline_check.py`。

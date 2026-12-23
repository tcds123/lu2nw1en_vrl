# Round-3 评审后的论文材料溯源更正（2026-12-17）

来源：`review_followup/285be1c/round3/report_round3.md`、`judging/historical_impact.md`、`analysis/rule_evidence.md`。
本文件只记录**已在本包内落实的更正**与**仍存在的证据缺口**；不重复 round3 的统计与模拟。

## 1. Flash Evolver Arm1：轨迹与技能错配（已更正）

| | 正确（正式 Arm1） | 错误（此前包装的轨迹） |
|---|---|---|
| 运行目录 | `rl/train/verl1/outputs/crossmodel_baseline/tf48-arm1-full-20261117/run_20261118_091052` | `.../tf-appsplus-routing-formal-20261113/run_20261113_101637` |
| 日期 | 11-18（D5 后） | 11-13（D5 前，#78 11-17） |
| 三轮结果 | **A/K/K**（+0.1067 / +0.0717 / +0.0833） | A/A/A（+0.0467 / +0.0467 / +0.0600） |
| 导出技能 | iter1：3683 B，md5 `9cd6d602e4e6`，sha256 前缀 `03c2cc8a832b` | iter3：3599 B，md5 `3abc15e8cf1a` |
| 正式成绩 | 2077/2765 vs S₀ 2003/2765 = **+2.68pp**, p=8.0e-4（`flash_audit.json` 重算表） | — |

- 本包 `results/crossmodel_appsplus/flash/appsplus_evolver_flash_tf_run_log.json` 是 11-13 日志（md5 `2427fef3df2f`，与源文件逐字节相同）→ 改名为 `..._20261113_pilot.json`，保留为历史原件。
- `EXPERIMENTS.md` §3.3.4 / Case 1 与 `MANIFEST.json` 的 `appsplus-flash-evolver-arm1` 已改为正式 Arm1 的 A/K/K 轨迹。
- 「3 轮全部 accepted」的机制叙述已删除；正式 Arm1 只有 iter1 晋升。
- 「Arm1 0.7982 / +7.38pp」是 **Pro 旧 Arm1** 的数（`archive/20261202/README.md`），与 Flash 无关，已删除。
- `algorithm_version` 由错误的 "Run E v2 facet_tree" 改为 APPS-Plus D5 routing evolver（整段重写）。
- **仍限定的范围**：+2.68pp 是 D5 判题下的历史成绩；round3 指出 D5 fn-call 路由在 native 接口下有错喂参数暴露、且 Arm1 继承旧 S₀ 缓存 → 标「历史分数、待复核评分/材料绑定」，不作契约更正后的估计。
- 事实链可复核：正式 `tf_run_log.json`（仓库内，包外副本）`args.out_dir = .../tf48-arm1-full-20261117`、`ablation_arm=full`；`run.log` 首行 `val baseline S₀ (cache): pass=0.6950 (hard=65/100)`（D5 重建后的 65/100），而 11-13 日志 baseline 为 0.6250。

## 2. Pro formal Evolved arm：正式技能哈希（已更正，标 UNRESOLVED-high-confidence）

三个技能：

| md5 | 字节 / 字符 | 归属 |
|---|---|---|
| `238530fa93b1` | 3494 B | **Nov 25** `outputs/rq3/deepseek-v4-pro/arm1/run_20261125_154821/skill_iter3.md`，其 `tf_run_log.json` `accepted=[true,false,false]` → iter3 **rejected**；导出 `tf_global_skill.md` = iter1（`3617ca2e4ec2`） |
| `06ed548f7126` | 3552 B / 3525 字符 | **Dec** `outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036/skill_iter3.md`（= `tf_global_skill.md`），`iter3_state.json` accepted=true |
| `7e2ed4de51da` | 2959 B | 同一 Dec run 的 `skill_iter2.md`（iter2 accepted=false）… 亦是 gate-study recompose 的 iter2 副本 |

更正结论：
- 正式 Test 运行 `outputs/rq3/deepseek-v4-pro/formal_test_20261211/evolver.launch.log` 第 2 行：
  `[rq3test] arm=evolved model=deepseek-v4-pro test_n=2765/2765 skill=skill_iter3.md(3525B)`。
  该 `(3525B)` 是 Python `len(skill)`（字符数，见 `scripts/rq3_run_eval_test_s0.py:218`），Dec iter3 恰为 3525 字符；Nov 25 iter3 为 3494 字符。→ 正式运行消费的是 **Dec iter3 `06ed548f7126`**。
- 时间线：正式 evolved 调用 `calls_arm_evolved.jsonl` 始于 2026-12-12 18:53 UTC（=12-13 CST）；Dec skill_iter3 落盘 12-09；两者吻合。
- 此前包内 `evolved_arm_skill/skill_iter3.md`（`238530fa93b1`）来自 Nov 25 run 的 rejected iter3，**错绑**。已保留并改名 `skill_iter3_NOV25_REJECTED_iter3_WRONG_BINDING.md`；正确文件以 `skill_iter3_DEC_FORMAL_RUN.md` 打包。
- `EXPERIMENTS.md` §3.3.3、`MANIFEST.json`、`verify/build_manifest.py` 已改指 Dec 文件；`MANIFEST.retractions` 增一条。
- **证据缺口（UNRESOLVED-high-confidence）**：正式 run 没有落盘 prompt_bytes 哈希（runner 只写 `skill_bytes = len(str)`，且 evolved arm 无 summary json）。另文档记有 resume-parent 漂移（issue #192/#198：iter3 从被拒的 iter2 重组，非 S₀+exp3）。→「正式运行用的是 Dec iter3 文件」高置信，但不是逐字节收据；若需绝对绑定，需补一条 prompt 哈希收据或重放。

三次运行/候选不要互相替换：
- Nov 25 arm1（iter1 晋升，iter3 rejected）
- Dec restart run（iter3 晋升）——正式 Evolved 臂技能
- gate study recompose iter2（`7e2ed4de51da`）——仅门控研究用

## 3. 其余 round3 结论的适用范围（保留在 round3 原文）

- 第二轮 D5↔v2 的 137 条翻转解释已撤回；修正后的第三轮重放（Validation-only，n=861）为准。
- GLM/Pro 真 SkillOpt 的 native 训练/选优接口错喂参数（暴露，非量化）。
- GLM/Pro 的历史正式分数保留为「历史分数」，评估函数/材料绑定仍待复核。
- Pro 固定回答池上 Step 3 是统一契约冠军（Val 99 题 62/99）；**不得**把 Val 62/99 写进 Test 数表。

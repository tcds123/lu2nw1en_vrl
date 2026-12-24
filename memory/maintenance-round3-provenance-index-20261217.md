# 第三轮评审后的维护轮（2026-12-17，第二个 agent）

范围：不动主 agent 的算法/评测代码（`scripts/skill_local_pilot*.py`、`scripts/stage5_formal_run.py`、`scripts/flash_study/` 在跑）。
只做：论文材料溯源更正、包内文档事实修正、资产复用索引、方向止损清单、资源只读检查。0 API / 无训练 / 未读 Test。

## 已完成（P0）

1. **Flash 正式 Arm1 轨迹更正**（`for_review/EXPERIMENTS.md` §3.3.4/Case 1、`MANIFEST.json`、`verify/build_manifest.py`）
   - 正式 = `tf48-arm1-full-20261117/run_20261118_091052`：A/K/K（+0.1067/+0.0717/+0.0833），只晋升 iter1，导出 iter1 md5 `9cd6d602e4e6`（3683 B）。
   - 原包内 `appsplus_evolver_flash_tf_run_log.json` 是 **11-13 试验** 日志（A/A/A，iter3 `3abc15e8cf1a`，md5 2427fef3df2f）→ 改名 `..._20261113_pilot.json`。
   - 删除「0.7982 / +7.38pp」（那是 Pro 旧 Arm1 的数）与「3 轮全部 accepted」机制叙述；`algorithm_version` 从错误的 "Run E v2 facet_tree" 改为 D5 routing evolver。
2. **Pro 正式 Evolved arm 技能更正**（§3.3.3、`MANIFEST.json`、`build_manifest.py`、包内文件）
   - 正式 run `evolver.launch.log` 第 2 行：`skill=skill_iter3.md(3525B)`，runner 记的是 `len(str)`=**字符数**；Dec restart iter3 恰 3525 字符（3552 B，md5 `06ed548f7126`，iter3_state accepted=true）→ 正式运行消费 Dec iter3。
   - 原包内 `evolved_arm_skill/skill_iter3.md`（`238530fa93b1`，3494 字符）= Nov 25 run iter3，其 run log accepted=[T,F,F] → **错绑**。改名 `..._NOV25_REJECTED_iter3_WRONG_BINDING.md`；正确文件 `skill_iter3_DEC_FORMAL_RUN.md`。
   - 标 **UNRESOLVED-high-confidence**：正式 run 无 prompt_bytes 哈希收据；Dec run 有 resume-parent 漂移（iter3 从被拒 iter2 重组，#192）。
   - 第三技能 `7e2ed4de51da` = 同一 Dec run 的 `skill_iter2.md`（被拒），gate-study recompose 复用。
3. **其余 P0-3 已修**：Thinking V3.2 15/65→14/65（去重后；README/EXPERIMENTS/build_manifest）；GLM Routed 全缓存 0.6429 注共同题集 .6452；Run E expand 归属（RESEARCH_STATUS RQ5、README 3.2.5、EXPERIMENTS）；offline_check G1 标签（arm1−SkillOpt 非 SkillOpt vs S₀）。
   - 已核实无需再改：meta 46（已写 46）、Run E v3 47 候选算子组成、P0-D hash 可复现。

## 遗留
- Pro 正式 run 的 prompt 哈希收据仍缺（需重放或从服务端日志，属不可逆取证）。
- round3 的 D5/v2 137 条旧解释已在 round3 原文撤回，包内 README/RESEARCH_STATUS 尚未逐句翻新（可选）。
- 产物：`for_review/docs/review_round3_flash_pro_trace_correction_20261217.md`；资产索引 `docs/research_asset_index_20261217.md`；止损 `docs/research_stop_loss_20261217.md`。

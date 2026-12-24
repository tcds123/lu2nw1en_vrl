# 第三轮评审后维护报告（2026-12-17）

> 第二个 agent；不动主 agent 的算法/评测代码（`scripts/skill_local_pilot*.py`、`scripts/stage5_formal_run.py`、`scripts/flash_study/*` 正在跑）。
> 0 API / 无训练 / 未读 Test。改动均在文档、`for_review/docs/`、包内文件改名、`verify/`、memory。

## 一、首页回答

**解决了哪些问题**
- P0-1 Flash Arm1 轨迹错配：正式 = A/K/K（只晋升 iter1，`9cd6d602e4e6`）；错绑的 11-13 A/A/A 日志改名保留。
- P0-2 Pro 正式 Evolved 技能：正式 run 日志 `skill=skill_iter3.md(3525B)` = Dec iter3 `06ed548f7126`（3525 字符）；包内 `238530fa93b1`（Nov 25 被拒 iter3）错绑，已改名保留、换正确文件。
- P0-3：Thinking V3.2 15/65→14/65；GLM Routed 全缓存 .6429；Run E 的 expand 归属；`offline_check` G1 标签；Phase-Dec RUN 说明。
- 新增：资产复用索引 `docs/research_asset_index_20261217.md`、止损 `docs/research_stop_loss_20261217.md`、包内更正记录 `for_review/docs/review_round3_flash_pro_trace_correction_20261217.md`。

**可以继续引用（带限定）**
- LiveMath V3.2 test106 的 Run B/E/G₃/LEAF 显著结果（LEAF2 回顾择优）；Run F 负结果。
- Flash RQ2 预算扫描（16K/32K/64K）与 Flash k=3@32K 基线。
- 「Thinking 不可用是字段 bug」「Routed 对回归结构性盲」「LEAF2 不可区分」「cap=8192 合理默认」。

**暂时不能用于论文主张**
- APPS-Plus 跨模型所有正式分数（GLM/Pro/Flash）：均标「历史分数、待复核评分/材料绑定」（D5 判题 + native SkillOpt 接口暴露）。
- Pro Evolved 技能绑定（无 prompt 哈希收据，UNRESOLVED-high-confidence）。
- Flash Arm1 只能在其历史口径下引用；「3 轮连续晋升」不再成立。
- round3 说「Val 62/99」不能写进 Test 数表。

**以后可避免的重复工作**
- 不要重做 expand/overlay/crossover/facet 树扫描（0 采纳）、持久化树（0 贡献）、候选合并、再打包评审、再调 CI 阈值。
- 不要对同一批已用 Val 反复重判。

**建议停止投资的方向**（详见 `docs/research_stop_loss_20261217.md`）：复杂 facet 树及多算子、门控阈值反复调参、合成模拟、LiveMath 特殊选项大规模搜索、多份功能相近 baseline、再审计老问题。

**可直接帮助主 agent 的已有资产**：见 `docs/research_asset_index_20261217.md` 的推荐入口/判题器/缓存复用三张表；尤其是 `scripts/stage5_52_evaluator_parity.py`、`appsplus_eval_v2` 冻结哈希、`skill_local_pilot` 的 dry-run 缓存、以及 `for_review/results/.../` 的各 S₀。

**需要用户决定的问题**
1. Pro 正式 run 是否补 prompt 哈希收据（重放 1 题即可；否则保持 UNRESOLVED）。
2. 是否把 round3 的「APPS-Plus 历史分数待复核」口径写进 README §0 首段（本轮未改 README 首段结论性措辞）。
3. 是否归档/清理重复的 12-16 两个交付归档（28MB+28MB）与旧 `for_review_aime_standalone`（623MB）+两个 zip。

## 二、修改文件清单

包内（`for_review/`）：
- `EXPERIMENTS.md`：§3.3.3 Pro 技能绑定、§3.3.4 Flash 更正、案例 1 重写、V3.2 14/65、Run E 归属、Routed .6429。
- `MANIFEST.json`（由 `verify/build_manifest.py` 重生成）：Flash/Pro 条目更正 + 2 条 retraction。
- `verify/build_manifest.py`、`verify/offline_check.py`（G1 标签）。
- `README.md`：除上面数字外，V3.2 14/65、Routed .6429、Run E 3.2.5。
- `RESEARCH_STATUS.md`：RQ5 expand 归属。
- git mv：`results/crossmodel_appsplus/flash/appsplus_evolver_flash_tf_run_log.json` → `..._20261113_pilot.json`；`.../evolved_arm_skill/skill_iter3.md` → `skill_iter3_NOV25_REJECTED_iter3_WRONG_BINDING.md`；新增 `skill_iter3_DEC_FORMAL_RUN.md`。
- 新增 `docs/review_round3_flash_pro_trace_correction_20261217.md`。

仓库（工作区）：
- 新增 `docs/research_asset_index_20261217.md`、`docs/research_stop_loss_20261217.md`、`docs/maintenance_report_20261217.md`、`memory/maintenance-round3-provenance-index-20261217.md`。
- `MEMORY.md` 索引加一行；`docs/phase2_issues.md` 追加一条。
- 4 个已废弃脚本顶部加 HISTORICAL 注释（无逻辑改动）：`rq3_b_eval_test_s0.py`、`_only.py`、`_retry.py`、`p0_val395_s0_runner.py`。

## 三、验证

- `python for_review/verify/offline_check.py` → 29 PASS / 0 FAIL / 1 SKIP（改前后来回一致）。
- `python for_review/verify/verify_offline.py` → 28 passed / 0 failed。
- `python -m py_compile` 4 个标注脚本通过。
- `build_manifest.py` 重跑后 MANIFEST 与手工态一致（retraction 5 条）。

## 四、资源只读检查（未删除任何东西）

| 项 | 大小 | 风险/建议 |
|---|---|---|
| `for_review_aime_standalone/` | 623 MB | 旧 AIME 独立包（excluded）。**已不在交付范围**；建议用户确认后归档或移出根目录（低风险，非必需） |
| `for_review-delivery-2026-12-16.tar.gz` + `for_review_20261216.zip` | 28 M + 28 M | 两份 12-16 交付归档，内容不完全相同（delivery 多 9 个文件）。保留至少一份 |
| `outputs/_bundles/livemath-protect-20261209.bundle` | 33 M | 12-09 git bundle，保留 |
| `outputs/flash_thinking_study_20261216/` | 286 M | 在跑实验产物，保留 |
| `outputs/stage5_appsplus_jail_20261216/` | 61 M | Stage 5 沙箱（可重建），但在跑，保留 |
| 在途进程 | — | `stage5_formal_run A1`、`skill_local_pilot live v3`、`flash_study/launch_skillopt_flash`、`verify_candidate`、`launch_evolver_traced`、`gpt6-daemon`（用户代理）、两个 `python3 -u -` —— 全部不管 |
| 无可回收明显大件 | — | 未发现可安全删除的、非冻结的大文件；无死循环/轮询调度器 |

## 五、未解决问题 / 最小下一步

1. Pro 正式技能仍无逐字节 prompt 收据 → 若要闭环：在 `rq3_run_eval_test_s0.py` 增加 `skill_sha256` 字段并重放 1 题。
2. `for_review/README.md` §0 与 §3.3 的部分正结论仍按旧口径陈述（如 GLM SkillOpt +8.83 未标「历史/待复核」）；本轮只加了注，未重写首段。建议下一轮小改或留给用户定口径。
3. round3 的 D5/v2 137 条旧解释在 README/RESEARCH_STATUS 中仍以「已复核」出现（尚未全量翻新）。
4. `docs/research_asset_index_20261217.md` 的两处路径待确认（`for_review/data` 引用）。

# 状态恢复核对表（P0-2，2026-12-25，0 API）

源：`outputs/stage5_a2_main_v1/A0fix/journal.sqlite`（run_id `stage5-a2-main_v1-A0fix`，rounds 1–2 已提交）
目标：`A0fix-Extended`（`outputs/stage5_a2_ext_v1/A0fix/`，以 `--resume-from` 接续 R3、R4）

## 核对表

| # | 状态项 | 来源（证据） | 恢复方式 | 核验结果 |
|---|---|---|---|---|
| 1 | R2 结束时最后被接受的 incumbent Skill | `rounds` 表 round=2 行的 `skill`（committed = `dafd3d69779d…`，R1 接受；R2 拒绝 → committed 仍为 R1） | `--resume-from` 读 `rounds` 最后一行 `committed_sha256`+`skill`，`R.skill_from` 并校验 `sha256==committed_sha256` | ✅ 一致（`dafd3d69779d` = `A0fix_final.md` 的 skill sha） |
| 2 | R2 结束时的经验池 | `rounds` round=2 行 `pool`（19301 字符，JSON `[{"legacy_text": "...164??..."}]`），`pool_ops` 1 项 | 读 `pool` 字符串，核验 sha `2b22ce9089c5`；作为 R3 `prev_pool` 传入 `_merge`（同 A0 的 `CROSS_PROBLEM_MERGE_TEMPLATE.current_pool`） | ✅ 存在且为合法 `legacy_text` 包装；R2 被拒但 **pool 仍保留并传入下一轮**（代码：`pool, best = row['pool'], row['best']`，不看 accepted） |
| 3 | incumbent 的 Gate 成绩及有效题集合 | R1 gate dict（337 题）；R1 accepted net=16，best=16；有效题集 = gate 337，infra=0，s0_hard 参照（207/130） | `best=16` 从 R2 行的 `best` 读入（R2 拒绝 → best 不变）；R3 新候选的 gate 用同一 337 题与同一历史 S₀ hard 参照 | ✅ 337 题完整；incumbent pass=223/337（R1 候选）；R2 候选 212/337 |
| 4 | 已使用训练题与下一批采样 | manifest `round_qids`（2×70 unique）。`training_order(fail_pool, 4, 70)` 的 R1/R2 与已运行逐题一致，R3/R4 为新 140 题（四轮 280 unique，两两不交） | `--rounds 4` 调 `training_order(fail_pool,4,70)`，校验 prefix == source `round_qids`；跳过已 completed rounds | ✅ R1/R2 prefix 相等（已断言）；R3 qids = 70 新题（`6029,477,3091,…`），R4 = `5788,4973,2779,…` |
| 5 | 随机种子及可恢复随机状态 | `training_order` 用 `random.Random(42)`（确定性、无状态依赖）；rewrite 温度 `(.7,.8,.9,.7)` 按 slot；API 侧采样随机性不可恢复 | 重新以 `Random(42)` 生成同一顺序；API 采样不宣称可逐位复现 | ✅ 顺序可精确复现；⚠️ 模型 API 随机状态不可恢复（仅温度/slot 约定一致） |
| 6 | 轮次计数、历史记录、拒绝候选 | `rounds` 表有 1,2 两行；R2 行 `accepted=False, net=5, candidate_sha256=bec08f68…` 保留 | 新 journal 的 round 从 3 开始；R1/R2 的 rounds 仍在源 journal；新 journal `resume_state` artifact 记录源路径/prior rounds/pool sha | ✅ 完整；R2 拒绝候选保存在源 `rounds`＋`artifacts`（`2/merge`,`2/compose`,`2/distill/*`） |
| 7 | 影响后续演化的缓存及其身份 | 源 journal `artifacts`（144 条，`{rnd}/distill/{qid}`，`{rnd}/merge`，`{rnd}/compose`）；`legacy_sha256`（引擎/模板）；`inputs.s0.md` sha | 新 journal 独立；`resume_from` 元数据记录源 committed 链（`prior_round_sha256s`, `prior_candidate_sha256s`）；G1 manifest `round_qids` prefix 校验 | ✅ 源 journal 只读引用不修改 |
| 8 | 其他持久状态 | `spent`（源 2078 次 receipt，只读），`fail_pool`（326） | 新 journal 计数从 0 开始；不做历史 replay | ✅ 记在报告 |

## 关键确认（任务书特别问）

- **R2 候选被拒绝后，其产生的经验池是否仍被保留并传入下一轮？** 是。`_run_arm` 中 `pool, best = row['pool'], row['best']` 无条件更新 pool（与 A0/v3 的「n. 拒稿也把 next_pool 带到下轮」一致）；R2 的 pool（19301 字符）是 R3 的 `prev_pool`。
- **能否用原 checkpoint 机制？** 不能直接：`Journal` 的 manifest 含 `round_qids`（2 轮），改成 4 轮会触发「cannot resume with changed manifest」。因此用**完整日志重建状态**（读 `rounds`、`pool`、`best`）＋新 journal 从第 3 轮起跑，manifest 里记录 `resume_from` 绑定（源路径、prior_rounds、incumbent sha、源 committed 链、pool sha）。
- **是否为严格连续四轮演化？** 是，带以下限定：状态（incumbent、pool、best、round 计数、训练题序、fail_pool、模板、种子）全部从 R1–R2 journal 重建并与哈希校验一致；API 侧采样随机性不可恢复（同温度约定，不宣称逐位复现）。R1/R2 未重跑，历史经验未重生成。
- **未修改任何历史/gate 内容**（0 API 复核）。

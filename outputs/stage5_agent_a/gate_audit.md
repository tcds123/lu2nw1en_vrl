# Gate 复核（P0-1，2026-12-25，0 API）

## 0. 版本与配置

| 项 | 值 |
|---|---|
| git commit | `b1b3506`（工作树另有未提交的 `scripts/stage5_a2_run.py`、`scripts/stage5_agent_a/`） |
| runner | `scripts/stage5_a2_run.py`（version `stage5-a2-operational-v1`，run_id `stage5-a2-main_v1-A0fix`） |
| 模型 | GLM-5.2，route `https://aimpapi.midea.com/t-aigc/aimp-glm/v1`，Thinking OFF，solver temp 0，max_tokens 16384 |
| 模板 | A0 legacy `GROUP_ADVANTAGE_TEMPLATE`（A0fix distill，含 Generalization Check）、`CROSS_PROBLEM_MERGE_TEMPLATE`（A0fix merge，cap 8192）、`compose_global_skill(v2=False)` |
| 选项 | `distill=a0fix, merge=a0fix, compose=legacy-v2, pool_max=12, rounds=2, train_n=70, g=4, workers=8` |
| 训练题序 | `training_order(fail_pool, 2, 70)`，与 A0（stage5_formal_20261219）逐题相同 |
| round_stamps | R1 `2026-12-24T07:26:53Z`，R2 `2026-12-24T10:12:24Z`（UTC） |

## 1. Gate 面板与参照

- Gate 面板 = `P.gate_rows_with_s0(prod, HIST_VAL_RUN)`：**337 题**（全部为历史 Val 394 的子集；57 道历史 infra 不在内）。
- 参照 = **历史 S₀ 的 gate 逐题 hard**（`s0_hard`）：`s0_hard=1` 207 题，`s0_hard=0` 130 题。
- 参照技能 = S₀（`FINAL_FREEZE/S0.md` 解析后的 skill sha `607686d272ae`，与 A0/A0fix R1 的 `parent_sha256` 一致）。
- Gate 指标：**net = rescues − regressions − uncertain**；rescues = s0_hard=0 且 candidate=1；regressions = s0_hard=1 且 candidate=0。
- 接受规则：`net > best` 或 `net == best 且 len(candidate) < len(parent)`；`best` 为历次已接受候选的 net（初始 0）。
- 每题一次（temp 0），无重试（除 truncation retry 外）。

## 2. 每轮 Gate 全部数值（绝对通过 = 在 337 题上的 hard 通过数）

| 臂 | 轮 | 参照技能（parent） | 参照 | 参照通过 | 候选 | 候选通过 | 救回 | 回退 | uncertain | net | best(前) | 决定 |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| A0（历史） | R1 | S₀ 607686 | S₀ hard | 207 | a08d1bab | 206 | 35 | 36 | 0 | −1 | 0 | 拒绝 |
| A0（历史） | R2 | S₀ 607686 | S₀ hard | 207 | 399d041c | 228 | 50 | 29 | 0 | +21 | 0 | **接受** |
| A0fix | R1 | S₀ 607686 | S₀ hard | 207 | dafd3d69 | 223 | 46 | 30 | 0 | +16 | 0 | **接受**（best=16） |
| A0fix | R2 | dafd3d69（incumbent） | S₀ hard | 207 | bec08f68 | 212 | 39 | 34 | 0 | +5 | 16 | **拒绝**（5<16） |
| A2 | R1 | S₀ 607686 | S₀ hard | 207 | 63a0604e | 209 | 40 | 38 | 0 | +2 | 0 | **接受**（best=2） |
| A2 | R2 | 63a0604e（incumbent） | S₀ hard | 207 | a44edc13 | 211 | 36 | 32 | 0 | +4 | 2 | **接受**（4>2） |

说明：
- 参照列所有行都是历史 S₀（`s0_hard`）——`rescues/regressions` 按 S₀ 参照计算，不是按当轮 incumbent 参照；`best` 记录的才是 incumbent 的净收益。
- 候选通过数 = 候选在 337 题上的 hard 通过数（由 `rounds.json` 的 `gate` 字典重算）。
- 所有轮 `gate_executed=True`，`candidate_infra=0`。

## 3. 「A0fix R2 +5 被拒、A2 R2 +4 被接受」的原因

- 接受规则比较的是当轮 net 与此前**已接受**候选的 best：
  - A0fix R1 接受后 best = 16；R2 net = 5 < 16 → 拒绝（且候选 4522 字符 > incumbent 3555 字符，同分更短的 tie-break 也不利）。
  - A2 R1 接受后 best = 2；R2 net = 4 > 2 → 接受（候选 14461 > 10279 字符，但 net 严格更高）。
- 即：两条臂的绝对 net 不可直接横向比较（imin的 best 不同）。

## 4. 评价协议可比性（历史 S0 / A0 / SkillOpt ↔ 当前 Mini559）

- 历史基线来自 `outputs/stage5_formal_20261219/TEST_EVAL/result_<arm>.json`（test2765，protocol sha `6388404f...`）。
- 当前 Mini559 评估用 `scripts/stage5_agent_a/mini_eval_parallel.py`，manifest：model glm-5.2, max_tokens 16384, temperature 0, thinking False。
- 对同一 qid（13）逐字段比较：user 题面字符串完全一致；system prompt 除 Skill 段落外模板完全一致；model/temp/max_tokens/thinking 字段一致。
- `mini_dev_baseline_scores.json` 的 S0/A0/SkillOpt 分数 = 对应 `result_<arm>.json` 逐题 hard 的子集（逐题校验通过）。
- 结论：**可比**（同一求解协议、同一 evaluator、同一 qid 集的子集）。

## 5. 题集交集与历史暴露

| 集合 | 数量 | 关系 |
|---|---:|---|
| Train（seed42 boltonsplit） | 785 | 与 test/val 不交 |
| 历史 Val（boltonsplit） | 394 | 与 train/test 不交 |
| Gate 337 | 337 | ⊂ Val；与 dev/verify 交集 0 |
| A0fix 训练 qid（2 轮） | 140 unique | ⊂ Train；与 gate/dev/verify 交集 0 |
| Mini559 dev | 559 | ⊂ test；与 gate/verify 交集 0 |
| Mini241 verify | 241 | ⊂ test；封存 |
| SkillOpt selection_eval（99） | 99 | ⊂ Val；与 dev 交集 0 |

历史暴露提示：Mini559 的 4 臂基线（S0/A0/A1/SkillOpt）据 `docs/mini_benchmark_report.md` 是 Test 全量结果（2765）的直接子集，因此 dev 上的历史 4 臂分数是“已在 Test 上测过”的同一协议值；dev 并未用于挑题（设计 `s0_only`，只按 S0 hard 分层）。

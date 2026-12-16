# results/ — 正式实验结果数据索引

> 所有数字以 `docs/weekly_report_20261215.md` §4 总表为权威。本目录提供可复算的原始产物。
> 口径铁律：test106 ≠ select71 ≠ APPS-Plus test2765。

## livemath_v32/ — LiveMath × DeepSeek-V3.2

| 文件 | 含义 | 口径 |
|---|---|---|
| `midL2_eval_SUMMARY.json` | 6 个中间 skill 的 L2 补评汇总 | test106, k=3 |
| `midL2_eval_G1/`、`G3/`、`LEAF1/`、`LEAF2/` | 各 skill 的逐题 L2 结果 + gate_trace + budget | test106 |
| `common_paired/SUMMARY.json` | **共享基线配对**（同批 S₀ 重评）→ 证明 LEAF2/G₁/G₃/G₄ 两两 CI 跨 0，"LEAF2 最好"无法区分 | test106, k=3 |
| `runE_v3_warm/` | Run E v3 温启（从 G₄ 重启，49 候选 0 晋升）⚠️ 启动于 12-07，但数据在 12-09 分析中消费 | select71 |

**关键结论**：Run B +6.60、Run E +6.92、G₃ +5.66、LEAF1 +5.66、LEAF2 +8.18 均 CI>0 显著优于 S₀；在**排除回顾择优叶节点后的正式结果比较**中，SkillOpt +7.23 是最高点估计，Evolver 无优势（LEAF2 +8.18 来自历史 L2 补评的回顾择优叶节点，作不同基线批次的旁证保留，不作为正式比较的胜出依据；shared 基线下 LEAF2/G₁/G₃ 无法区分）。

## crossmodel_appsplus/ — APPS-Plus 代码题跨模型

| 文件 | 含义 |
|---|---|
| `glm-5.2/test_s0_cache.json` | GLM S₀ test 基线（2765 题） |
| `glm-5.2/skillopt_test/arm_skillopt_test_cache.json` | **GLM 真 SkillOpt** 臂 test 逐题缓存（2752 题；源 `outputs/rq3/glm-5.2/rq3_test_20261207/`） |
| `glm-5.2/skillopt_test/rq3c_paired_skillopt_vs_s0_FINAL.json` | 真 SkillOpt vs S₀ 配对报告（2752 对，独立产物，交叉校验用） |
| `glm-5.2/routed/arm_skillopt_test_cache.json` | GLM Routed 臂 test 逐题缓存（2761 题） |
| `glm-5.2/soft_test_cache.json` | GLM Soft 臂 test 逐题缓存（2765 题）。⚠️ 历史 `formal_test_20261211/arm_skillopt_test_cache.json` 实为**此 Soft 臂**，曾被误标为 SkillOpt |
| `glm-5.2/glm_all_pairs.json` | **GLM 全交叉配对**统计（S₀/SkillOpt/Routed/Soft 两两，参数见 `verify/make_glm_paired.py`） |
| `pro/formal_test/_recover_20261214/` | **Pro 修正后**的三臂缓存（Evolved / SkillOpt / S₀）— 跨模型更正的原始数据（`verify_offline.py` CHECK 2f 读取此路径） |
| `deepseek-v4-pro/rq3c_paired_report.json` | ⚠️ 已 `BLOCKED`（`status: BLOCKED`, 覆盖不完整 Issue #122: n_s0=2694 缺 71），**不是**有效 Pro 配对报告，勿引用。Pro 配对结论以 `pro/formal_test/_recover_20261214/` 三臂逐题缓存复算 + `glm_all_pairs` 式配对为准 |

**关键结论**（2026-12-15 更正）：
- GLM 排序：真 SkillOpt(.686) > Routed(.645) > S₀(.596) ≈ Soft(.593)。**旧结论"Routed > SkillOpt"已撤销**——其把 Soft 臂误标为 SkillOpt。真 SkillOpt vs S₀ +8.83pp（CI +7.12/+10.61，p=6.6e-24），Routed vs 真 SkillOpt −4.22pp（p=1.7e-06）。
- Pro 排序：Evolver(.805) ≈ S₀(.797) > SkillOpt(.777)。Evolver 显著胜 SkillOpt +2.79pp，但仅持平 S₀（+0.79pp, n.s.）。
- 门控口径：routed（hard S₀-fail 救回）有效；soft（全有效对 mean delta）无效；Pro SkillOpt 显著低于 S₀。

### Flash 口径（2026-12-16 复核：全量有效配对，cap-300 为不可比子集）
- **有效全量配对** `flash/flash_baseline/flash_audit.json` → `CD_test2765.inputs`：同一 2765 题、同一模型 deepseek-v4-flash、temp 0、非 thinking、同一 evaluator（`_evaluate_d5`）。S₀ 2003 vs SkillOpt 1956 → **SkillOpt 点估计低于 S₀**（−1.70pp，0.7074<0.7244）；注：包内 `flash_audit.json` sensitivity 只有 arm1 vs S₀（p=8.0e-4）与 arm1 vs SkillOpt（p=3.33e-8）两组 McNemar，**没有 SkillOpt vs S₀ 的配对显著性检验**，故此处仅作描述性比较、不宣称显著。
- **cap-300 子集** `flash/appsplus_skillopt_flash/`（`config.json`：`train_size=80, split_mode=split_dir`，`split_dir=appsplus_capped_seed42`；`train/selection_eval_baseline/results.json` 实为 **val 100 题**，与 test 2765 无重叠）：SkillOpt 受 env_num cap n=300，pass 0.7033；其 S₀ 基线 n=100（val）0.58。**val 子集不可与 test2765 混比**，不构成对 S₀ 的全量对照。
- **结论**：Flash 全量下 SkillOpt ≤ S₀（点估计 0.7074<0.7244，描述性；未做配对显著性检验）。cap-300 不是矛盾，是在 val 子集上的 capped 早停结果，与 test2765 不同题集、不同 n，不可引用为"SkillOpt > S₀"。这与其他模型一致地说明"强基线依模型而变"（GLM SkillOpt 强 / Pro Evolver≥S₀>SkillOpt / Flash SkillOpt<S₀）。

## runF_evolution_tree/ — Run F 持久化进化树

| 文件 | 含义 |
|---|---|
| `evolution_tree.jsonl` | append-only 事件流（44 节点） |
| `evolution_tree.mmd` | Mermaid 可视化 |
| `nodes/` (44) | 不可变节点（skill_hash、parent_id、evidence、events） |
| `formal_run/run_20261209_153855/` | Run F 正式 run 产物（evolver_log、gate_trace、archive、tree_iter、budget） |
| `select_results.json` | 终局 select71 择优结果（Best=LEAF2 0.3192, test106_used=false） |
| `historic_l2_diagnostics.json` | 历史 L2 补评诊断（不进自动选择） |

**关键结论**：12 候选全 KEEP-PARENT，0 全局晋升；持久化树（Fork/Resume/Rollback/Unified Select）V1–V7 验收 PASS；瓶颈是"候选边际效应量 < 统计分辨率"。

## thinking_3arm/ — Thinking 可用性 + 门控因果

| 文件 | 含义 |
|---|---|
| `flash_s0_k5_*` | Flash V4.1 Thinking S₀（select71 × k5, 32K）— 字段修复后 0.2366 |
| `v32_thinking_gate_6q.jsonl` | V3.2 thinking 门禁（6 题） |
| `v32_rest_13q.jsonl` | V3.2 13 题重测（reasoning_effort=high） |
| `gate_study/pro/` | Pro 三门离线复算（net/routed/soft 分歧证据） |
| `gate_study/glm/` | GLM 三臂轨迹 + soft_gate 模拟 |
| `gate_study/livemath_selection_audit.json` | LiveMath 选择审计 |

**关键结论**：Thinking "不可用" = 字段写法 bug（`thinking.type` 而非 `enable_thinking`）+ 非流式，非模型行为。三门 net/routed/soft 在边界候选上系统分歧（hard net=0 但 routed/soft 显著正）。

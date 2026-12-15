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

**关键结论**：Run B +6.60、Run E +6.92、G₃ +5.66、LEAF1 +5.66、LEAF2 +8.18 均 CI>0 显著优于 S₀；但 SkillOpt +7.23 是 LiveMath 最高点估计，Evolver 无优势。共享基线下 LEAF2/G₁/G₃ 无法区分。

## crossmodel_appsplus/ — APPS-Plus 代码题跨模型

| 文件 | 含义 |
|---|---|
| `glm-5.2/soft_test_cache.json` | GLM Soft 臂 test 逐题缓存（曾被误标为 SkillOpt） |
| `glm-5.2/routed/arm_skillopt_test_cache.json` | GLM Routed 臂 test 逐题缓存 |
| `glm-5.2/test_s0_cache.json` | GLM S₀ test 基线 |
| `glm_soft_vs_routed_paired.json` | Soft vs Routed 配对比较 |
| `deepseek-v4-pro/formal_test/_recover_20261214/` | **Pro 修正后**的三臂缓存（Evolved / SkillOpt / S₀）— 跨模型更正的原始数据 |
| `deepseek-v4-pro/rq3c_paired_report.json` | Pro Evolver vs S₀ 配对报告 |

**关键结论**（2026-12-15 更正）：
- GLM 排序：SkillOpt(.686) > Routed(.645) > S₀(.596) ≈ Soft(.593)。**"Routed > SkillOpt" 已撤销**（Soft 误标）。
- Pro 排序：Evolver(.805) ≈ S₀(.797) > SkillOpt(.777)。Evolver 显著胜 SkillOpt +2.79pp，但仅持平 S₀。
- 门控口径：routed（hard S₀-fail 救回）有效；soft（全有效对 mean delta）无效；Pro SkillOpt 显著低于 S₀。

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

# process_evidence/ — 过程证据与问题记录

> 这里是 12-08 之后遇到的问题、根因分析和结论更正的完整记录。区别于 `results/`（最终数据）和 `code/`（实现），本目录记录**得出结论的中间推理过程**，体现科学严谨性（含被撤销的旧结论）。

## rootcause/ — 根因分析（Thinking 字段 bug 为核心）

| 文件 | 核心结论 |
|---|---|
| `flash_thinking_verified_20261214.md` | **决定性发现**：Flash Thinking 真实可用，此前"全截断"是字段写法错（`thinking.type` 而非 `chat_template_kwargs.thinking`）+ 非流式。修好后流出/可结束/可评分。 |
| `glm_thinking_field_bug_20261214.md` | GLM `enable_thinking` 字段被网关忽略；真实开关是 `thinking.type`。 |
| `phase3_thinking_usable_conclusion_20261214.md` | 第三阶段总结：科研模型仅支持 Chat Completions；Thinking 通道可用，问题在 Flash 对定理题的推理长度（**含用户纠正后的严谨表述：根因未完全确认**）。 |
| `flash_thinking_rootcause_20261214.md` | Flash 根因 10 次受控对照（A/B/C/D + optimizer on/off）：8/8 solver 无答案边界；失败与 skill 无关。⚠️ "模型推理长度"定性后被用户部分撤销。 |
| `glm_thinking_on_validation_20261214.md` | GLM Thinking ON 验证计划。 |
| `group_responses_api_thinking_acceptance_20261214.md` | Responses API 能力矩阵（仅 gpt-6.2-sol 支持，科研模型不支持）。 |
| `reasoning_mode_agent_compatibility_audit_20261214.md` | 推理模式与 Agent 兼容性审计。 |
| `overnight_thinking_research_20261215.md` | 隔夜 Thinking 研究汇总。 |
| `proxy_fix_20261214.md` | 代理修复。 |

## issues/ — 问题清单、算法对比与结论更正

| 文件 | 核心内容 |
|---|---|
| `cross-model-summary-correction-20261214.md` | **跨模型结果更正**（2026-12-15 二次更正）："routed>SkillOpt" 撤销根因 = Soft 误标为 SkillOpt。含 GLM/Pro 真排序 + McNemar + bootstrap。 |
| `formal-test-routed-beats-s0-20261212.md` | GLM Routed 臂显著超 S₀ + 四臂正式配对总表 + 三门离线复算分歧。 |
| `pro-gate-causal-arm-20261209.md` | **Pro 门控因果三臂**（A_net/A_routed/A_soft）同候选对照：iter1 首次分歧（routed 独晋升），iter2 三臂同向但量级差 34 倍。 |
| `livemath_original_vs_redesign_20261209.md` | **核心研究假设**：Original（单链 patch）vs Full Redesign（facet 树）的机制对比；expand/overlay/crossover 本周期 0 采纳；建议 Arm-Orig-lite 受控对照。 |
| `xmodel_gate_unified_report_20261209.md` | 跨模型门控统一报告。 |
| `glm_gate_causal_budget_20261209.md` | GLM 门控因果 + 预算。 |
| `resguard-gate-and-regression-finding-20261214.md` | 回归保护门发现。 |
| `p1b-resguard-evidence-20261214.md` | P1b 回归保护证据。 |
| `runF_design_20261209.md` | Run F 设计（持久化树 + Unified Select，冻结配置）。 |
| `runF_usage_20261209.md` | Run F 用法。 |
| `runF_crossmodel_20261210.md` | Run F 跨模型启动。 |
| `runF_flash_thinking_20261210.md` | Run F Flash Thinking 方向。 |
| `global_edit_experiment_design.md` | Global Edit 实验设计。 |
| `long-running-runs.md` | **长任务运行登记表**（含 2026-12-14 GLM NB 静默死亡事故教训）。 |
| `flash-ccr-pilot-20261215.md` | Flash Solver/CCR 单题对照（鉴权阻塞，0/4 有效）。 |
| `livemath-thinking-evidence-snapshot-20261215.md` | LiveMath Thinking 证据快照。 |

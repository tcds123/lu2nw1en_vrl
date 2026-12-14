# Reasoning Mode & Agent Compatibility Audit（2026-12-14）

- 范围：科研实验 OpenAI-compatible 与 Claude Code Agent Anthropic-compatible 独立取证；优先离线，0 模型 API，不改运行配置、不启动实验。
- 决议：分别登记 requested / effective / wire-observed / answer-completed / tool-continuation，不用 UI 或返回字段推断 effective；硬预算、软 effort、输出可见性、工具续接是不同维度。
- Flash B 走查：归档含原始 SSE 与 completion ID；32768/length/空 content；本地聚合没有吞答案，仍需平台提供有效模板、effort 映射、stop/EOS 和 parser 前结束边界。Optimizer OFF 内联草稿且结构护栏误放行，不作干净候选；ON 个案通过。
- 当前 Claude Code 活动 endpoint 为本地 GPT bridge 而非同机 GLM CCR；bridge 固定请求 Responses medium，不读 Claude Code Thinking/effort，不转推理状态，并有结束状态降级风险。未验证集团 effective 档或历史逐请求设置；无生产修改。
- 论文先验收部署，再做冻结 Skill×Thinking 同模型配对交互；另行验证 Thinking 下自主进化。历史已冻结 Non-Thinking 工况保持有效，不将其外推至所有推理档。
- 交付：`docs/reasoning_mode_agent_compatibility_audit_20261214.md`，包含能力矩阵、平台核查单、Agent 最小工具测试及科研 2×2 设计。

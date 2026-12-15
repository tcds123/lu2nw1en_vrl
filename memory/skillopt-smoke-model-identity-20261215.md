# SkillOpt Thinking 冒烟模型身份取证（2026-12-15）

零 API 检查确认：外部 SkillOpt 默认 `qwen_chat` 模型为 `Qwen/Qwen3.5-4B`；旧冒烟未向 trainer 传两端模型，trainer 覆盖初始环境中的 V3.2。历史 P0d 的实际保存配置明确使用 `/model/DeepSeek-V3.2`，不受该冒烟入口的默认回退影响。修复只限 `--arm skillopt`，明确两角色模型和路由、绝对 S₀ 路径；不改当前 GLM 与 V3.2 S₀。

唯一实网核实计划：通过修复后的 SkillOpt trainer→生产 rollout→qwen_chat→urllib，对一题合成选择题仅发一次请求（禁止重试和重定向），记录脱敏 HTTP 出站体、状态、响应模型、请求 ID 与原生 Thinking，首次 rollout 后终止，不运行训练或正式题目。输出 `outputs/diagnostics/skillopt-model-identity-20261215/`。

完成：仅 1 条实际 HTTP POST，200，出站及 SSE 回显均为 `/model/DeepSeek-V3.2`；`reasoning_effort=high`，独立 reasoning 非空（133 reasoning tokens），`stop`、`[DONE]`，Solver 返回正确答案。completion ID `81a983ac7ef9416dafa1dd1f97b220a2`，无网关 `X-Request-Id`。旧冒烟缺历史原始 HTTP 证据，不能判断服务端权重。修后仅验 Solver；两角色解析配置已离线验证。见 `docs/skillopt_smoke_model_identity_20261215.md`。

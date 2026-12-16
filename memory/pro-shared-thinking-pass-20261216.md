# Pro 共享网关原生 Thinking 通过 (2026-12-16, 可复现)

扩大目标后重探：找到 DeepSeek-V4-Pro 共享网关 `llm-openai-api` 的可靠原生 Thinking 开关。两次实测通过、可复现。

## 成功配置（候选 F）

- URL：`https://aimpapi.midea.com/t-aigc/llm-openai-api/chat/completions`
- model：`deepseek-v4-pro`；`stream=true`；`stream_options.include_usage=true`
- **开关：顶层 `thinking: {"type": "enabled"}`（对象，非布尔、非嵌套）**
- `temperature=1.0`、`top_p=1.0`、`max_tokens=32768`
- 头：`Authorization: Bearer <Pro Key>`、`AIGC-USER: liuchen21`、`Content-Type: application/json`
- 无 Skill，抽球题。
- 脚本：`scripts/diag_pro_thinking_type_enabled.py`（候选 F/G/H/I，遇非空推理即停）。

## 关键诊断与对齐

- 布尔 `thinking=true` 顶层 → **HTTP 422**「Input should be a valid dictionary or object」→ 网关把 `thinking` 当对象，证明字段被识别。
- `reasoning_effort=high`、`chat_template_kwargs.thinking=true`、`chat_template_kwargs.enable_thinking` → HTTP 200 但**独立推理字段为空**（被静默忽略）。
- 与 Flash 代码库证据对齐：`scripts/flash_thinking_patch.py` + `docs/flash_thinking_verified_20261214.md` 已证同一 `deepseek_v4` 部署真正开关是顶层 `thinking:{type:enabled}` + 流式；Pro 共享网关回显同为 `deepseek_v4`。Pro 配置文件早已用 `thinking:{type:disabled}`（关），只是从未测过 `enabled`+流式。

## 两次实测（F 原测 + F 复测，同配置）

| 次序 | HTTP | model | finish | done | 非空 delta.reasoning_content | reasoning.txt | usage | 答案 | 耗时 |
|---|---|---|---|---|---|---|---|---|---|
| 原测 | 200 | deepseek_v4 | stop | true | 78/163 块 | 660 字符 | ct468/tot503 | 15/28 | 16.5s |
| 复测 | 200 | deepseek_v4 | stop | true | 84/172 块 | 605 字符 | ct502/tot537 | 15/28 | 17.6s |

原始 SSE 证 `delta.reasoning_content` 与 `delta.content` 是服务端分发的两个独立字段通道，逐块交替（`{"delta":{"reasoning_content":"我们"}}` vs `{"delta":{"content":"要"}}`）；未见 `reasoning`/`reasoning_text` 别名；两轮均收 `[DONE]` 与独立 usage。

## 结论与边界

- **Pro 共享网关原生 Thinking 验证通过**，开关 = 顶层 `thinking:{type:enabled}` + 流式，2/2 可复现。
- 未做显式 OFF（`{type:disabled}`）与 DEFAULT 对照（用户在对照组发出前叫停，停止条件已满足）。
- 未碰专属路由 `aimp-deepseek-v4-pro/v1`；其真实开关仍待实测，但共享网关已闭合核心目标。
- `max_tokens=32768` 对简短抽球题非必需（推理仅数百 token），但对 LiveMath 难题按 Flash 经验必需（9k-15k token）。
- 正式接入须先冻结预算并保留流式聚合路径；未改任何正在运行的实验。

## 原件

- 成功配置原测：`outputs/thinking_protocol_20261216/pro_type_enabled/F/`
- 复测：`outputs/thinking_protocol_20261216/pro_type_enabled_recheck/F/`
- 失败对照：`outputs/thinking_protocol_20261216/pro_explore/{A,B,C,D,E}/`（A/B/C/E 无推理；D 422）。
- 已回填手册 §5.2、§10.2、§10.3、§10.4、v2.2。

关联 [[thinking-protocol-four-models-20261215]]、[[pro-shared-gateway-thinking-liuchen21-20261215]]。

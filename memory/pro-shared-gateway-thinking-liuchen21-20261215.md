# Pro 共享网关原生 Thinking 复测 (AIGC-USER=liuchen21, 2026-12-15)

用户指定复核账号 `liuchen21`，验证 DeepSeek-V4-Pro **共享网关** `llm-openai-api` 是否支持原生 Thinking。单次非流式请求，无重试，不改正式配置。

## 请求与响应

- URL: `https://aimpapi.midea.com/t-aigc/llm-openai-api/chat/completions`
- model: `deepseek-v4-pro`；`stream=false`；`max_tokens=8192`；`chat_template_kwargs={"thinking":true}`；无 Skill；抽球题。
- Key: 现有共享网关 Pro Key（`configs/models_aimp_flash_newgw.local.yaml` → `providers.deepseek-v4-pro`）。`AIGC-USER: liuchen21`。
- 脚本: `scripts/diag_pro_shared_native_thinking.py`（复用 `diag_flash_native_thinking.run_case`，证据布局与手册一致）。
- 原件目录: `outputs/thinking_protocol_20261215/pro_shared_on_liuchen21/`。

## 结果（HTTP 200, finish_reason=stop, 10.171s, model=deepseek_v4, 答 15/28）

| 字段 | 状态 |
|------|------|
| `message.reasoning_content` | **null**（键存在，值为 null） |
| `message.thinking` | null |
| `message.reasoning` | 缺失 |
| `message.content` | 非空（含完整正文推导） |
| `usage.reasoning_tokens` | 缺失（usage: prompt 35 / completion 304 / total 339） |
| `reasoning.txt` | 空（0 字节），无 `reasoning`/`reasoning_text` 别名文件 |

## 结论

**共享网关本次未验证通过原生 Thinking。** 但**不判定模型不支持**：

1. 出站请求确实携带 `chat_template_kwargs.thinking=true`，服务器 HTTP 200、无 error、`stop`、答案正确 → 参数未被网关以未知字段拒绝。
2. 响应 `message` 显式保留 `reasoning_content`/`thinking` 键且值为 null → 非普通聚合层把非标字段整体剥离；字段槽位在，只是未被上游填充。
3. 无法从外部观测判断共享网关 `llm-openai-api` 是否把 vLLM 嵌套 `chat_template_kwargs` 透传上游。手册中 `chat_template_kwargs.thinking` 的文档依据来自**专属** `aimp-deepseek-v4-pro/v1` 路由（§5），不适用共享网关。
4. 正文推导不是原生 Thinking 证据。

可能成因：网关未透传嵌套参数 / 上游未在该路由暴露独立字段 / 二者兼有。需切到专属路由 `aimp-deepseek-v4-pro/v1`（已授权）才能闭合；本次未做。

与前次 `pro_shared_on_once/`（本地账号）结论一致；两轮证据口径分别保留，未互相覆盖。累计 Pro 共享网关 2 次请求（含本次 1 次），专属路由仍 0 次。已回填手册 §10.3「复测：AIGC-USER=liuchen21」段。关联 [[thinking-protocol-four-models-20261215]]。

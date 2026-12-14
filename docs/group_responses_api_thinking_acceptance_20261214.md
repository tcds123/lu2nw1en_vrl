# 集团 Responses API Thinking 能力验收 (2026-12-14, 真实探测)

> 更新审计 `reasoning_mode_agent_compatibility_audit_20261214.md` §2 的保守假设: **集团 mip-chat-app Responses 接口实测支持官方 Responses 核心特性**。

## 端点
`POST https://aimpapi.midea.com/t-aigc/mip-chat-app/openai/v1/responses`
Headers: Authorization Bearer <token>, aimp-biz-id: gpt-6.2-sol, aigc-user

## 实测能力矩阵
| 能力 | 状态 | 证据 |
|---|---|---|
| `reasoning.effort: low/medium/high` | ✅ 生效并回显 | resp.reasoning.effort |
| `reasoning.summary: auto/detailed` | ✅ | output reasoning item.summary[] |
| **reasoning output item** (id + **encrypted_content** + summary) | ✅ | output[].type=="reasoning" |
| `reasoning_tokens` 明细 | ✅ | usage.output_tokens_details.reasoning_tokens |
| **`previous_response_id` 续接** | ✅ **真正续接对话状态** | turn2 正确回忆 "42" |
| `store` 服务端存储 | ✅ (默认 true, prompt_cache_retention 24h) | resp.store |
| **`status:incomplete` + `incomplete_details.reason=max_output_tokens`** | ✅ **预算截断可区分** | 极小 max_output_tokens 探测 |

## 关键含义 (对比审计保守假设)
- 审计曾说"不假设集团接口一定支持官方 Responses API 所有特性" → **实测支持**: reasoning item + encrypted_content + previous_response_id + store + incomplete 全部可用。
- 这意味着**推理状态续接可实现**: 用 `previous_response_id` 或回传 encrypted_content reasoning item。
- **结束状态可正确映射**: incomplete→max_tokens, failed→error, completed→end_turn, 有 function_call→tool_use。当前代理把 failed/incomplete 全映射 end_turn 是错误。

## effort 档位映射 (待代理实现)
- 集团支持 low/medium/high (实测)。
- Claude Code 发送: `thinking`(enabled/disabled + budget_tokens) 或 `output_config.effort`。
- 正确映射: 需把 Claude Code effort 映射到 low/medium/high, 不静默忽略。

## 未验证 (诚实边界)
- 未取得服务端真实渲染模板/权重版本 (审计 §3 部署方核查单仍有效)。
- 未验证 encrypted_content 回传是否被服务端接受为 reasoning state (仅验证 previous_response_id)。
- 未验证 effort 各档对实际 reasoning_tokens 的定量影响 (仅验证字段生效)。

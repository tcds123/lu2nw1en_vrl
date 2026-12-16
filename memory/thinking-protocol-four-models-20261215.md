# 公司四模型 Thinking 手册核验（2026-12-15）

启动：Flash 复用既有原件（0 新请求）；V3.2 文档路由与现有生产路由不同，未找到文档路由授权，不试混 Key。GLM 使用已有同路由配置及其既有实验账号绑定，按手册做四组抽球题（`enable_thinking=true/false` × `stream=false/true`，`temperature=top_p=1.0`, `max_tokens=8192`），顺序、无重试、授权/限流错误即停，间隔至少 15 秒；不改任何实验。证据目录 `outputs/thinking_protocol_20261215/`，结果回填统一手册。

完成：整批 4 次新增（均 GLM、HTTP 200、无重试）。GLM `enable_thinking=true/false` 在 JSON/SSE 的独立字段差异成立，四组 `stop` 且正确，SSE 均 `[DONE]` 并带 usage，四组 `reasoning_tokens` 缺失。Flash 4 条原件重放通过；V3.2 生产路由复用 1 条原始流式 ON 证据；文档 V3.2 路由和 Pro 专属路由均缺已确认的授权绑定，未试调。未修改或重启正式实验。结论已回填 `docs/DeepSeek Flash 原生 Thinking 调用与验收手册.md` 第 10 节。

V3.2 追加实测（用户明确要求）：同路由配置 `aimp-deepseek/v1`、`/model/DeepSeek-V3.2`，无 Skill 抽球题，`temperature=0.7`、`top_p=1.0`、`max_tokens=8192`；`reasoning_effort=high` 与省略字段 DEFAULT × JSON/SSE。仅两条流式加 `stream_options.include_usage=true`。串行间隔至少 15 秒，无重试，阻塞即停；输出 `outputs/thinking_protocol_20261215/v32_production/`。不换路由或凭据，不改正式任务。

V3.2 完成：新增 4 次、全 HTTP 200，回显 `/model/DeepSeek-V3.2`，全 `stop` 且答 15/28。`high` 的 JSON/SSE 均有原生推理字段、计数 121/102；DEFAULT 均 `null`、0。SSE 有 usage 和 `[DONE]`。生产路由 ON / DEFAULT 通过；显式 OFF 未验，另一文档路由仍未发请求。原件与结论已回填统一手册。

Pro 共享网关单次诊断（用户明确要求）：沿用已绑定 `llm-openai-api` 的 `deepseek-v4-pro` 配置与本地账号，单次非流式无 Skill 抽球题；将 `extra_body` 对应的 `chat_template_kwargs.thinking=true` 直接放入最终 HTTP JSON，8192 上限。不重试、不重定向，不改正式任务或向专属路由发送。原件 `outputs/thinking_protocol_20261215/pro_shared_on_once/`。

Pro 共享网关单次完成：HTTP 200 / `stop`，响应 `deepseek_v4`，`reasoning_content=null`、`reasoning` 缺失、`thinking=null`，正文非空。本次未获得原生轨迹；直连 HTTP 已排除本地 SDK/解析器原因，无法确定网关下游行为。专属路由未调用；无重试。已回填统一手册 §10.3。

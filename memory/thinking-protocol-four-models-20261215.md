# 公司四模型 Thinking 手册核验（2026-12-15）

启动：Flash 复用既有原件（0 新请求）；V3.2 文档路由与现有生产路由不同，未找到文档路由授权，不试混 Key。GLM 使用已有同路由配置及其既有实验账号绑定，按手册做四组抽球题（`enable_thinking=true/false` × `stream=false/true`，`temperature=top_p=1.0`, `max_tokens=8192`），顺序、无重试、授权/限流错误即停，间隔至少 15 秒；不改任何实验。证据目录 `outputs/thinking_protocol_20261215/`，结果回填统一手册。

完成：整批 4 次新增（均 GLM、HTTP 200、无重试）。GLM `enable_thinking=true/false` 在 JSON/SSE 的独立字段差异成立，四组 `stop` 且正确，SSE 均 `[DONE]` 并带 usage，四组 `reasoning_tokens` 缺失。Flash 4 条原件重放通过；V3.2 生产路由复用 1 条原始流式 ON 证据；文档 V3.2 路由和 Pro 专属路由均缺已确认的授权绑定，未试调。未修改或重启正式实验。结论已回填 `docs/DeepSeek Flash 原生 Thinking 调用与验收手册.md` 第 10 节。

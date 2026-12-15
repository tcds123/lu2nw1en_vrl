# 公司四模型 Thinking 手册核验（2026-12-15）

启动：Flash 复用既有原件（0 新请求）；V3.2 文档路由与现有生产路由不同，未找到文档路由授权，不试混 Key。GLM 使用已有同路由配置及其既有实验账号绑定，按手册做四组抽球题（`enable_thinking=true/false` × `stream=false/true`，`temperature=top_p=1.0`, `max_tokens=8192`），顺序、无重试、授权/限流错误即停，间隔至少 15 秒；不改任何实验。证据目录 `outputs/thinking_protocol_20261215/`，结果回填统一手册。

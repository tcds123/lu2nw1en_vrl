# Flash 专属路由原生 Thinking 最小验收 — 2026-12-15

## 启动口径

只验证公司文档列出的 `aimp-deepseek-v4-flash/v1/chat/completions`，不同于旧共享网关；模型请求 `deepseek_v4`。普通抽球题，无 system、无 Skill；`max_tokens=8192`，`temperature=top_p=1.0`。A/B 非流式，C/D 流式，各一条，顶层 `reasoning_effort=high/none`。顺序执行，不重试；鉴权、限流或重定向错误时停止。独立 urllib，无项目补丁。输出 `outputs/flash_protocol_20261215/`，不记录凭据。既有 GLM / V3.2 任务不动；不启动新正式实验。

## 完成

4/4 HTTP 200，均 `stop`，正文答案 15/28；ON 的 JSON / SSE 均有独立 `reasoning_content`（服务端分别报告 65 / 48 reasoning tokens），OFF 为 `null` 且报告 0。两条 SSE 均有独立 usage 和 `[DONE]`，从未将正文推导作模式证据。验收止于四条。SkillOpt 独立流式补丁的推理→正文回填与合成 finish 已修；5 项离线回归和两条真实 SSE 重放通过。生产五路径尚未取得同模型完整证据，GLM / V3.2 S₀ 继续运行。详见 `docs/flash_native_thinking_acceptance_20261215.md`。

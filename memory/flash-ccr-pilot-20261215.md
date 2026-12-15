# Flash Solver / CCR 单题对照（2026-12-15）

- 用户显式授权本次隔离诊断，范围仅 Flash；不修改正式实验、缓存或 CCR 全局配置。
- 产物：`outputs/diagnostics/flash-ccr-20261215/`。题目 `202512:25`（历史可结束）和 `202602:41`（历史 32K 截断），固定 split、seed0 选项、S₀ 和题面，不发送金标。每臂每题一采样；Solver 顶层 thinking enabled + SSE，32K；CCR 指定 aimp-flash 路由，新会话单轮禁工具，请求 32K，实际参数以记录为准。
- 状态：实跑阻塞，0/4 有效样本；不并入正式指标。Solver 两题均为 wrapper 错误，控制题捕获状态重试证实 HTTP 403；CCR 控制题先 `spawn claude ENOENT`，显式二进制重试通过本地启动但鉴权 HTTP 401（合成事件不是 Flash 终止），难题 CCR 未发。
- 隔离产物和续跑条件见 `outputs/diagnostics/flash-ccr-20261215/README.md`。未改共享配置、未复制凭证、未启动独立 CCR；先解决两条链路的权限，再做有效配对。当前不能比较可答率或归因 32K 截断。

# APPS-Plus 非空 S₀ Flash 独立队列｜2026-12-23

- GLM 冻结与续跑入口未改；Flash 复用验收过的原始 S₀、相同三组各 100 道 Train、四轮 A/B/C、相同角色预算与正式判题/统计/H 条件。独立入口 `scripts/skill_nonempty_flash.py`、输出 `outputs/skill_nonempty_flash_20261223/`、主报告计划 `FLASH_NIGHT_REPORT.md`。
- Flash solver/editor 均仅用 `aimp-deepseek-v4-flash/v1/chat/completions`、wire `deepseek_v4`、温度 0、流式、顶层 `reasoning_effort=none`、16384/4096 输出 cap。归档的真实 OFF SSE 离线验收通过，实际正式角色仍待出站；额外通过错误回显/缺 DONE 拒收、两角色请求字段、精确回执复用。无重复通用验收。
- 调度改为 GLM+Flash 主模型，Pro 后续强模型验证、V3.2 补充。全局 12 是研究旧约束，不是网关通告。仅在独立配额获证后解除跨模型 12。当前已确认 Flash 与 GLM/Pro 凭据不同、路由不同，但账户 ID/共享上界不可见；12-02 共享路由文档明确是各自限流器、共用网关的历史形态，不能替专属路由证明独立。Pro 有后台后续任务，不凭当前本机 TCP 数估可用。无获证容量，未出站，不静默等待整窗。
- 更新：用户撤销自设跨模型 12 和先证槽位，遵循 `docs/research_model_concurrency.md`。Flash 任务 `b243mp8oi` 与 GLM 任务 `bum84i7qu` 以 8 路上限独立启动，真实响应驱动减流/恢复，不重发未决。Flash 训练输出 `outputs/skill_nonempty_flash_20261223_adaptive/`，GLM `outputs/skill_nonempty_night_20261223/`。首次检查 Flash 19 条有效 `deepseek_v4`、1 预留；GLM 首波 8 预留。不读 Test，Val64 不解封。
- Flash 队列 12:19:08 正常退出；G1/G2 都因 editor 冻结 40,000 字节护栏缺臂，G1 B/C 与 G2 C 完成、均无接受，未触发完整终评、G3 或 H。409 有效回执、846,302 实耗 tokens、8,706,118 预留、4 length，0 infra/未决。GLM 截至同轮核验 G1/G2 A 受阻，B/C 各组完成且无接受，544 回执、1,001,659 实耗、11,763,439 预留、2 length、0 infra/未决；无完整终评。不能把无完整比较作增益为零或算法排名。续版优先重新预注册证据大小和同预算上界，而非调大冻结护栏。两份报告在各自输出根目录。

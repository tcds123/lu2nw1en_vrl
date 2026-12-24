# 2026-12-21 · 评审主线与历史完整技能正对照

启动前冻结：[进度矩阵](../REVIEW_PROGRESS.md)、[资产 hash/逐步 diff/设计](../docs/historical_skill_assets_20261221/README.md)。原生 GLM Step 15、Pro Step 8；两历史 v0000 都为空，用同一新明确接口外壳作 S₀。Run E S₀/最终原文独立冻结，不发数学调用。

APPS-Plus Train Bolton seed42，40 题（24 stdin / 10 class_method / 6 top_function），按哈希抽取并通过参考预检，禁止 Test、64 留存 Val。GLM-5.2 / DeepSeek-V4-Pro，各 3 臂 × 2 次，最多 480 内部零计费请求，温度 0 / cap 16384 / stream / 显式 `chat_template_kwargs.enable_thinking=false` / 总并发 8 / 无自动重试。实际服务端推理行为不从字段直接推断。区间按题，主要是 GLM 对 GLM 历史技能，两批同正且合并下界 >0 才允许考虑条款试验；Train 接触过，不能作独立泛化。任务保持平台授权限制。

准备阶段已完成：离线 40 题通过参考预检、8 个扫描案例排除，编译、请求体及配对夹具通过；真实 Bash 被 Auto mode `[Data Exfiltration]` 在发送前拦截，0 新 API、无绕过。见 [REVIEW_PROGRESS](../REVIEW_PROGRESS.md)。前一行为审计已结束：234 次、189,660 tokens、0 基础设施失败；两个目标机制仅各 1 道适用题，不扩大。

初始化补充：[完整证据](../docs/historical_skill_assets_20261221/initialization_audit.md)。历史正式测试一般是非空 `initial.md`（GLM 启动头有文件名/长度，Pro 仅源码链重建）；与近期 pilot 1797 字符技能文件同字节，外围 system/user 与解码不等同。原 480 保持冻结；用户要求重试后平台放行原命令，后台已启动 `bhuo6ku5a`，输出 `outputs/skill_historical_positive_live_20261221/`。队列因 Pro 共享网关回显 `deepseek_v4` 触发身份断言停止；56 个完整回执（48 GLM、8 Pro 路由）保留，无未决预留，未形成结果。12-15/16 已有同路由同请求标签的回显证据。附加 160 的独立脚本已通过配对/迁移/缺测夹具，原 480（复用 56）和附加 160 已按顺序完成，0 infra、9 次 length、2,033,655 tokens。GLM 空/初始/Step15/Step8：63/58/66/60（/80）；Pro 69/69/65/63。Step15 对初始 GLM +10.00 pp [0,+21.25]，Pro −5.00 pp [−12.50,+2.50]；对空 GLM +3.75 pp [−3.75,+12.50]。不晋升；优先查外围提示×固定回复双判。[分层与配对结果](../docs/historical_skill_assets_20261221/positive_control_result.md)。

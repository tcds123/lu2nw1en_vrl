# Execution-Guided v2（2026-12-23）

- 旧 E2 对 S₀ 开发正向仍标探索性，不改旧规则或原产物。冻结 S₀、原生 SkillOpt、E0/E1/E2 完整文本、配置和 24×2 逐槽结果；`outputs/skill_execution_guided_v2_20261223/assets.json`。不读 Test 或预留 Val64。
- GLM-5.2 Thinking off、动态并发 8：P0 五臂 96 Train×2；多稿为四个不同来源/轮次或选择行为初稿（G1/B1、G2/B2、G1/C4、G2/C2），真实父子反馈＋原 v1 修订算法；48 Train×2 测 E0/E1/E2/E1-L/E3，同题联合 bootstrap。原反馈面板 24 条 S₀ 精确匹配回执可复用。
- 新十轮将父本/初稿/修订稿同时选择，父本满分时补成对题并保护原主面板；最终技能和独立 Train 确认隔离。只有跨稿趋势或 E3 明确优势才触发；与旧门槛无关。
- 上一次 Auto mode 拒绝 `--stage p0`，未发送；本次用户明确授权冻结全链，平台已放行原命令 `PYTHONPATH=. lunwen/bin/python -u scripts/skill_execution_guided_v2.py --stage all`。启动前确认源码 pin、`protocol_final.json` 和无重复实例/旧请求账本；任务 `bzjj24u00`（PID 66169），已看到有效 P0 回执。只读汇总任务 `bbzhzxg4w`，输出 `outputs/skill_execution_guided_v2_20261223/analysis/`。见 [协议与执行交接](../docs/appsplus_execution_guided_v2_20261223.md)。
- **正式开发实验已完成**：[结果、案例与机制分析](../docs/appsplus_execution_guided_v2_results_20261223.md)。96×2 冻结 E2 114/192 vs S₀ 119/192（−2.60 pp [−9.38,+4.17]），E2−E1 +1.56 [−5.73,+8.85]，E2−SkillOpt +3.65 [−3.12,+10.42]；两修订均回退 S₀ 23 槽。多稿 E2−E1 +0.78 pp（2/4 正）、E2−E1-L +1.04 pp、E2−S₀ −6.51 pp（0/4 正）；E3−E2 −1.56 pp（1/4 正）。所有上述比较区间跨零；未触发十轮。新增 2,804 回执 / 5,833,972 tokens，复用 1,080 槽，0 infra/未决、11 截断。下一版优先用真实同题翻转约束技能条款适用范围。

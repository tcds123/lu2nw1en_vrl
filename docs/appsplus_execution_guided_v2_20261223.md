# Execution-Guided Skill Revision v2：离线验收与出站交接

## 状态与权限

本轮 **0 条新模型请求、0 新 token、无实测分数**。原 [v1 报告](appsplus_zero_promotion_v3_20261223.md) 的探索性正向结果及未通过的旧十轮门槛原样保留。本轮不读取 Test 或 Val64。

Auto mode 在第一项实际出站前拒绝 `--stage p0`（`[Data Exfiltration]`）。实际目标是 `https://aimpapi.midea.com/t-aigc/aimp-glm/v1/chat/completions`。P0 发送非公开技能及 APPS-Plus Train 题面；多初稿、E3 及十轮还发送这些 Train 题上的模型程序、逐例结果类别、抽取经验和新技能。**不发送隐藏测试输入、期望答案或参考解。** 当前平台拒绝不是 HTTP 服务错误；没有换命令绕过。需在非 Auto mode 下审核并批准相应范围：

```bash
# 只批准 P0 跨题复验
PYTHONPATH=. lunwen/bin/python -u scripts/skill_execution_guided_v2.py --stage p0

# 批准 P0 → 多初稿 → E1-L/E3 → 满足前置条件才运行十轮
PYTHONPATH=. lunwen/bin/python -u scripts/skill_execution_guided_v2.py --stage all
```

若希望分别审批，`--stage study` 只执行 P0→多初稿→E1-L/E3（已完成 P0 仅核对并复用）；完成后 `--stage evolve` 才检查并运行十轮。若批准全部，推荐一次使用 `--stage all`，阶段按条件自动衔接。出站使用原项目的 GLM-5.2、Thinking off、动态并发上限 8、请求身份与预算账本。已有未决预留不自动重发。

## 冻结和方案

工作目录 `outputs/skill_execution_guided_v2_20261223/`。`assets.json` 包含完整五个技能、哈希、旧候选、原始编辑请求与 24×2 逐槽结果；`old_generation_config.json` 保存求解及原生配置。`protocol_final.json` 是唯一执行题单；前两个离线题单草案没有对应任何得分。相关历史非空区组全部排除，按题号和规范化题面隔离；其余近期使用题降优先级。历史两次 native 已接触全部 785 道 Train，本研究只能称跨题开发复验。

| 接续任务 | 设计 | 主要产物 |
|---|---|---|
| P0 固定技能 | 96 Train、每题 2 槽、同一五臂。保存 E2−S₀/E0/E1/SkillOpt 题级区间、分接口、分槽和 E1/E2 共救回/各自救回/回退题号 | `P0/report.json` |
| P0 多初稿 | 局部追加 G1/B1、G2/B2；全局改写 G1/C4、G2/C2。按编辑来源/轮次和旧负、平、伴随救回的选择行为锁定，不按开发排名。原 E2 不变，四份共享旧 D2 的 24 个反馈题并匹配 24 个 S₀ 回执；独立的 48 Train ×2 共同评价。父本均为同一 S₀ | `multi/report_v1.json` |
| P1 结构化/盲控 | E1-L 复用 E2 选定的原始程序和题面，删除状态、标签、角色和按结果排序；记录实际输入 tokens。E3 从同一证据先抽取六栏 JSON，再全文改写；E2 原样保留。沿用同一 48 题与采样槽并复用先前完全匹配回执 | `multi/report_structured.json` |
| 新十轮探索 | 若四稿 E2−E1 至少 3 正、总体均值正且 E2−E0 至少 2 正，或 E3 同时胜 E2/E1-L（各 ≥3 稿、联合题级区间下界 >0），才从原始 S₀ 自进化。每轮父本、初稿、修订三臂共享选择；四个 12 题主面板轮换，父本满分才加配对补充 12 题，并禁止主面板回退。选优不看独立确认；终点冻结后才上 24 道单独 Train 确认 | `evolution/entry.json`、`round*/record.json`、`evolution/report.json` |

E1-L 共享上下文来源并在请求中去标签和顺序；因样本仍由 v1 按执行类别挑选，它不是无条件均匀抽样，程序本身也可能暴露错误。E3 额外增加一个模型调用。对照只识别该设计下的机制差异，不把额外预算混报为算法独立贡献。多初稿先以同一题号同步重采样，再对四个固定初稿等权平均；区间不外推到任意初稿。

实现：[skill_execution_guided_v2.py](../scripts/skill_execution_guided_v2.py)。本地验收：8 项 unittest 通过；旧技能和原 v1 模板/源码 pin 一致；旧题合约身份核对通过；已逐槽验证 24 个旧 S₀ 回执完全匹配。新协议 SHA-256 `c8ce50624cf8d86f933b2f008fe1450b3d5c05585847a3505e09b3ced5c25f71`。P0 为 93 stdin / 2 类方法 / 1 顶层函数，其中 3 道在近期材料出现；多稿为 46 / 1 / 1，其中 2 道近期已接触。函数分层仅描述性。十轮另有 32 Learn、48 主选、48 补充和 24 独立确认 Train，彼此分离。所有题均完成参考契约预检。

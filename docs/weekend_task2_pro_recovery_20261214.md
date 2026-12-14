# Task 2: Pro 缺失评测记录定向恢复 (2026-12-14)

## 现状
Pro formal_test_20261211 各 arm 覆盖率 (相对 S0 2694 题):
- skillopt: 2726/_recovered (相对 2694 全集缺 6)
- evolved: 2693/_recovered (相对 2694 全集缺 21)

## 核查结论: 缺失 = 顽固超时题, 非记录丢失
- skillopt 缺 6 题 (6566/747/6593/7195/1732/495): 原 run **全部 latency≈1530s 后 API 异常** (25min 超时)。
- evolved 缺 21 题: 原 run **44 次尝试全部 ~1530s 超时**。
- 性质: Pro 对这几题生成/推理卡住, 持续超时 (5xx+timeout 主导), 非"漏记"。
- 这些题在 S0 下 agent_ok (非坏题), 但 Pro 候选/目标 skill 下超时。

## 处理决策
- **不强行补**: 定向重跑会重蹈 25min 超时 (已确认, 不重复失败)。
- **如实标记 infra**: 这些题计为 infra 顽固失败 (双侧同口径排除), 不计入 hard pass/fail。
- 报告口径: skillopt/evolved 的 rate 基于 agent_ok 子集 (2726/2693), 缺失题单列 infra。

## 并发说明
- 另一会话有 `s0_fill37_20261214` 进程 (18451) 在补 S0 37 题 — 属并发恢复, 未干扰。
- 我建的 `_recover_20261214` 独立目录, 不覆盖正式产物。

## 影响
- Pro 正式结果 (routed/skillopt/evolved) 的合法结果不受影响; 少数顽固题 infra 排除后报 rate 并注明 n。

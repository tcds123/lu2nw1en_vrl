---
name: glm-socket-timeout-20261228
description: GLM-5.2 在 LiveMathBench 长 prompt 下 socket timeout 根因与 AIME 迁移可行性
metadata:
  type: project
---

# GLM-5.2 socket timeout 根因诊断 (2026-12-28)

## 现场状态

执行书 `Agent-B_LiveMathBench_AIME25-26_20261228.md` 双任务启动。Task 1 = GLM-5.2 独立三臂 (LiveMathBench), Task 2 = AIME25/26 冻结技能迁移。

## 关键发现

1. **GLM 端点连通正常**: `https://aimpapi.midea.com/t-aigc/aimp-glm/v1`, model=glm-5.2, 简单 prompt (27 token) 3.5s 返回 200, usage 完整, `reasoning_content=null` (thinking OFF 生效)。

2. **GLM thinking OFF 输出路由 bug**: thinking OFF + `separate_reasoning:true` + 长 LiveMathBench prompt (system 1507c + user 3621c) 时, GLM 部署把**全部输出路由到 reasoning_content 通道, content 为空**, finish_reason=length。简单题则 content 正常含答案, reasoning_content=""。→ 这正是历史 317/318 异常 (全 0 分) 的根因: `run_one` 取 `_msg.content` 作 response → 空串 → 答案提取失败 → 0 分。

3. **GLM socket timeout**: LiveMathBench 长 prompt + max_tokens=4096, `chat_target_message` 2 次 retry 共 183.2s 后 socket timeout (`The read operation timed out`)。raw requests 100s 也超时。GLM 对长 LiveMathBench prompt 处理极慢。

4. **修复尝试**: 创建 `scripts/flash_study/glm_backend_patch.py` — 当 content 为空但 reasoning_content 非空时回填 content。但 socket timeout 在回填之前就抛异常, 补丁对超时无效。

## 待诊断 (speed_probe 进行中)

- AIME 短数值题 (无 choices) 是否快? → 决定 T-G (AIME 迁移) 可行性
- 流式 (stream=True) 是否避免缓冲超时? → Flash 用流式, GLM 可能也需要
- LiveMathBench 长 prompt + stream=True 是否解决?

## 影响

- Task 1 (GLM LiveMathBench 独立三臂): 受 socket timeout 阻塞, 需先解决传输层 (流式?) 或确认 GLM 是否根本无法处理 LiveMathBench 长 prompt
- Task 2 T-G (GLM AIME 迁移): 若 AIME 短 prompt 快则可行, 但需 GLM 自身冻结技能 (依赖 Task 1 完成)
- Task 2 T-F (Flash AIME 迁移): Flash 被 Agent A 占用 (PID 79667 codex + 81853 fc_runner), 进入 WAIT_QUOTA

## Agent A Flash 占用 (已核实)

PID 79667 `codex -p deepseek-v4-flash-runtime` (3天8小时) + PID 81853 `fc_runner.py s0 --workers 8` (51分钟) — Agent A 正用 Flash 跑 APPS-Plus。T-F 应 WAIT_QUOTA, 不抢额度。

## Pro 进程 (非我启动, 不停止)

PID 91404/91454 Pro Evolver 仍在运行 (4天8小时)。

相关: [[livemath-errata-20261228]], [[math-dual-task-launch-20261228]]

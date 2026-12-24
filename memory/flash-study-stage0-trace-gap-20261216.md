---
name: flash-study-stage0-trace-gap-20261216
description: Flash Thinking 专项研究阶段0 — 实测发现：已安装 skillopt.qwen_backend 无 trace 基础设施，与仓库 code/ 副本不一致；需补 per-call 台账
metadata:
  type: project
---

# Flash Thinking 研究 Stage0 — trace 基础设施缺口 (2026-12-16)

## 关键发现
规划时读的 trace 系统 (`_trace_write`/`set_trace_dir`/`get_last_call_meta`/`_LAST_CALL`/`TRACE_DIR`) 位于**仓库副本** `rl/train/verl1/skill_evolution/code/skillopt/model/qwen_backend.py:174-215`，但**实际 import 的是已安装包** `/data/zhuldz/skillopt/skillopt/model/qwen_backend.py`（730 行，12-15 修改），后者**完全没有这些 trace 函数**。

## 影响
- `runf_lib/tf_global_v2_math.run_one` 用 `from skillopt.model import qwen_backend` → 解析到已安装包。
- 已安装包 `_chat_messages_impl` (line 445-461) 成功路径只 `tracker.record(stage, prompt, completion)` + return，**无逐调用 trace、无 _LAST_CALL.meta**。
- 故 RQ1 所需"逐调用 token 台账"目前**不存在**，需新增（不是仅启用 TRACE_DIR）。
- `flash_thinking_patch.install()` 替换 `_post_chat_completion` 仍生效（既有 23.66% S₀ 由此产生），但 patch 路径下 trace 同样缺失。

## 已有可复用
- 已安装包有 `TokenTracker` (tracker.record/summary)、`_BUDGET_HOOK`、`_PROGRESS_HOOK`（用户已加的 local patch 模式）→ 加 trace 沿同一模式，零回归（TRACE_DIR 未设则惰性）。
- `run_one` 在 `TF_CAPTURE_REASONING=1` 下走 `return_message` 路径，已拿到 `finish_reason`/`reasoning_content`/`usage`（问题级聚合到 n_completion_tokens/n_reason_chars），但无逐样本 token。

## 决策
向已安装 `/data/zhuldz/skillopt/skillopt/model/qwen_backend.py` 补 `_LAST_CALL` thread-local + `_trace_write` + `set_trace_dir`/`get_trace_dir`/`get_last_call_meta`，在 `_chat_messages_impl` 成功路径填充。与仓库副本设计一致；TRACE_DIR 未设时完全惰性（零回归）。该文件在 skillopt git 中已 M（用户已在维护 local patch）。

## 产物
- `scripts/flash_study/s0_ledger.py` — S₀ 带逐样本台账 runner（capture_cb + get_last_call_meta）
- `scripts/flash_study/stage_profiler.py` — RQ1 阶段级 profiler（已用合成 trace 验证）
- `scripts/flash_study/launch_s0_ledger.sh` — Flash 路由 env 注入 launcher

## 关联
- [[runF-flash-thinking-direction-20261210]] [[flash-native-protocol-20261215]]
- 计划：`/root/.claude/plans/cozy-squishing-tiger.md`

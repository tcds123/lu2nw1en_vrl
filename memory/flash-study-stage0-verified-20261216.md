---
name: flash-study-stage0-verified-20261216
description: Flash Thinking 专项研究 Stage0 完成 — 逐调用 trace + 逐样本台账在真实 API 下验证通过；新路由下推理成本差异巨大(801~17591 ct)且无截断
metadata:
  type: project
---

# Flash Thinking 研究 Stage0 验证通过 (2026-12-16)

## 基础设施 (实测验证)
向已安装 `/data/zhuldz/skillopt/skillopt/model/qwen_backend.py` 补了逐调用 trace 系统 (`_trace_write`/`set_trace_dir`/`get_trace_dir`/`get_last_call_meta`/`_LAST_CALL`/`TRACE_DIR`)，在 `_chat_messages_impl` 成功路径填充。**零回归** (TRACE_DIR 未设则惰性)。该文件在 skillopt git 中已 M。

**真实 API 验证 (llm-openai-api + deepseek-v4-flash + thinking:{type:enabled} + 流式)**:
- trace `xflash_s0_ledger.jsonl` 每调用含: stage/role/deployment/finish_reason/max_tokens/usage(prompt+completion tokens)/reasoning_content(全文旁路 raw/)/messages/dt/attempts — **RQ1 逐调用台账 OK**
- `samples.jsonl` 逐样本含: completion_tokens/prompt_tokens/reasoning_chars/finish_reason/truncated/em/pred/gold/parse_status — **RQ2 逐样本台账 OK**

## 产物 (scripts/flash_study/)
- `s0_ledger.py` — S₀ 带逐样本台账 runner (capture_cb + get_last_call_meta)
- `stage_profiler.py` — RQ1 阶段级 profiler (合成 trace 已验证)
- `samples_profiler.py` — RQ2 逐样本台账 analyzer
- `launch_s0_ledger.sh` — S₀ launcher (SMOKE=1 单题冒烟)
- `launch_evolver_traced.sh` — Stage1 短 Evolver + 全 trace (RQ1)

## 初步观察 (9/71 题, 32K, k=1, 真实数据)
- **无截断**: 9 题全部 finish_reason=stop (与旧 runF 旧路由全 length/content=0 形成本质对比 → 新路由 work)
- **推理成本差异巨大**: completion_tokens 801~17591, reasoning_chars 2.8K~55.8K → 这正是 RQ2 要研究的变异源
- **正确率**: 9 题中 2 题 em=1 (202602:16, 202512:25), 余 pred≠gold (parsed)
- 启动器 SMOKE bug (ITEMS vs ITEMS_ARG 变量名) 已修 → k=1 跑了全 select71 (意外产出 32K/k=1 baseline, 可用于 RQ2)

## 决策
- 当前 k=1 全量 run 让其跑完 (32K/k=1 是 RQ2 一个有效数据点, 不浪费)
- 完成后启动正式 S₀: k=5, 32K (产 s0_cache 供 Evolver/SkillOpt 复用)

## 关联
- [[flash-study-stage0-trace-gap-20261216]] [[runF-flash-thinking-direction-20261210]] [[flash-native-protocol-20261215]]
- 计划: `/root/.claude/plans/cozy-squishing-tiger.md`

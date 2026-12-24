---
name: flash-thinking-switch-verified-20261222
description: Thinking ON/OFF 开关验收通过 — thinking:{type:disabled} 在共享网关真关闭原生推理 (reason_chars=0)
metadata:
  type: project
---

# Thinking ON/OFF 开关验收 (2026-12-22)

## 用户关切
"尤其重视 Thinking 开关可能失效的问题" — 11-04 溯源发现 "Flash 关了 thinking 输出仍长仍截断", 担心开关失效.

## ★ 验收结论: 开关有效, 可启动 OFF 实验
共享网关 `llm-openai-api` + `deepseek-v4-flash` + `thinking:{type:disabled}` **真的关闭原生推理**.

## 验收方法
脚本: scripts/flash_study/thinking_switch_probe.py
用 train 集 3 题 (不污染 test106), ON/OFF 同题对照, 记录 reason_chars/ct/trunc/time.
路由/模型/patch 与 Phase B 完全一致 (共享网关, flash_thinking_patch.install).

## 验收结果 (3 题对照)
| qid | mode | reason_chars | ct | trunc | time |
|-----|------|--------------|-----|-------|------|
| 202602:22 | OFF | **0** | 8 | False | 2.5s |
| 202602:22 | ON | 25953 | 8000 | True | 104.8s |
| 202512:8 | OFF | **0** | 8000 | True | 47.6s |
| 202512:8 | ON | 29075 | 8000 | True | 68.3s |
| 202512:25 | OFF | **0** | 8 | False | 2.7s |
| 202512:25 | ON | 34286 | 8000 | True | 81.2s |

- OFF: reason_chars=0 (全部 3 题) → 原生推理字段为空, Thinking 真关
- ON: reason_chars=25953~34286 → 原生推理生效
- 开关行为差异巨大: OFF 直接给答案 (8 tok/2.5s), ON 打满 8000 tok/100s+ 截断

## 关键澄清: 为何 11-04 "关了仍长"
11-04 用 `enable_thinking=false` (GLM 体系的 chat_template_kwargs 字段), **对 Flash 共享网关无效**.
Flash 共享网关正确开关 = 顶层 `thinking:{type:enabled/disabled}` (patch 第 79 行).
手册 §2 的 `reasoning_effort` 是 Flash **专属路由** aimp-deepseek-v4-flash 的开关, 与共享网关不同.
→ 11-04 "关了输出仍长" 是用错字段, 不是 Flash 关不掉 Thinking.

## 重要观察: OFF 模式下难题仍截断
202512:8 OFF 时 ct=8000 截断 (pass=0) — Flash 关 Thinking 后, 难题仍把推导写进 content 并截断.
手册 §2.3 已记录: "OFF 组正文仍包含完整推导, 但原生推理字段为 null".
→ 正式 OFF 评估须关注截断率; OFF 的截断是 content 推导截断, 不是 reasoning 截断 (本质不同).

## 报告位置
outputs/flash_thinking_study_20261216/thinking_probe/probe_report.json

## 含义
- 六臂对照 (ON/OFF × S₀/SkillOpt/Evolver @32K test106 k=3) 可启动.
- 正式 OFF 评估等 Phase B 完成后启动 (不争抢并发).
- 交互效应分析: Thinking 对 S₀/SkillOpt/Evolver 增益 + 优化方法 vs S₀ 收益变化 (ON vs OFF).

关联 [[flash-thinking-off-provenance-20261222]] [[flash-phaseb-frontier-shift-20261222]] [[flash-phaseb-audit-20261222]].

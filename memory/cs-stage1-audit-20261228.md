---
name: cs-stage1-audit-20261228
description: CS条件化技能演化阶段一离线审计——AR2协议合规,E/AR2互补性确认,CS-Human=82/159
metadata:
  type: project
---

# CS 条件化技能演化 - 阶段一离线审计 (2026-12-28)

## 实验背景

总控确定数学线下一阶段方向: **Skill-Evolver-CS (Conditional Specialization)**.
核心假设: 未整体晋升的候选技能可能具有可识别、可利用的局部优势.
目标: 让冻结模型自主学习候选适用条件, 在保留父本能力基础上取得整体收益.

## AR2 自主生成协议审计 (✓ 合规)

1. **输入端数据隔离**: diagnosis_input.txt 中 17 个题号全部 ∈ Train18, 无 Val53/Test106 泄漏
2. **输出端**: 模型在 diagnosis_output.txt 中自行提到 `202601:26`(Test题)作为归纳例子, 但这是模型自由联想, 非输入泄漏
3. **无人工指定策略**: AR2 不含 "Procedure M"(AR1特征未继承), 不含固定选项偏好
4. **生成协议**: 从父本E出发 + Train18诊断 + 任务书§3.3修订prompt, 无Val错误/Test信息

**结论: AR2来源符合自主生成协议, 可继续正式CS实验.**

## E vs AR2 逐题配对分析 (Val53, 已有回执)

| 分层 | n | E n_pass | AR2 n_pass | Δ | CI | 改善/持平/回退 |
|---|---|---|---|---|---|---|
| Overall | 53 | 75/159 | 75/159 | +0.0000 | [-0.2453,+0.2642] | 10/30/13 |
| Meta27 | 27 | 38/81 | 31/81 | -0.2593 | [-0.5926,+0.0741] | 4/13/10 |
| Normal26 | 26 | 37/78 | 44/78 | **+0.2692** | [-0.0385,+0.6538] | 6/17/3 |

- Normal26 AR2 净增 +7, CI下界 -0.0385 接近零(弱正向)
- Meta27 AR2 净减 -7, E 擅长
- 分层差异 +0.5285 (NormalΔ - MetaΔ), 互补性明确
- Token: E=16543 AR2=19448 (AR2长18%), 截断: E=26 AR2=30

## 历史组合回放 + CS-Human

- **CS-Oracle** (E处理Meta + AR2处理Normal): 82/159 = 51.57% (+7 vs E), 事后探索性
- **CS-Human** (meta-option文本检测→E, 否则→AR2): 82/159 = 51.57% (+7 vs E)
  - is_meta_item 纯文本检测 53/53 正确, shuffle-invariant
  - 推理前可用, 无gold/题号/标签, 路由规则冻结

## 已有回执状态

| 臂 | Val53 | Normal26新回执 | Meta27新回执 |
|---|---|---|---|
| E | ✅ 53行 | 阶段二进行中 | 待阶段四 |
| AR2 | ✅ 53行 | 阶段二进行中 | 待阶段四 |
| AR1 | ✅ 53行 | - | - |
| SkillOpt(P) | ✅ 53行 | - | - |
| S₀ | ✗ 仅test106 | 待补(最多78次) | - |

## 已实现脚本

1. cs_pair_analysis.py — 逐题配对+转移矩阵+分层CI+Gini
2. cs_human_router.py — 确定性人工路由(纯文本特征)
3. cs_stage2_normal_recheck.sh — Normal26复验(E+AR2各78次)
4. cs_auto_generate.py — CS-Auto适用条件生成(阶段三)
5. cs_router.py — 受限规则解释器(CS-Auto/CS-Human/Random)
6. cs_stage4_eval.py — 五组方法完整对照(阶段四)

## 阶段二预锁决策

- AR2相对E净增≥4次正确作答 → 进入阶段三
- 净增1-3次 → 保留弱正向信号, 完成离线分析后停止
- 持平或下降 → 停止CS候选开发, 保留父本

参见 [[evolver-ar-final-result-20261225]] [[weekend-livemath-takeover-20261225]].

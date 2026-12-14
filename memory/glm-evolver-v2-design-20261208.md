---
name: glm-evolver-v2-design-20261208
description: GLM 研发线恢复 P0 — Evolver v2 设计 (根因=经验合成层泛化偏置; 方案=证据锚定+增量补丁; 0 API)
metadata:
  type: project
---

# GLM Evolver v2 设计与根因 (2026-12-08, 0 API)

用户裁决: GLM 实验版本完成但研究线不关闭, 恢复算法研发为 P0 与 Pro 并行。交付**下一版 Evolver 设计**, 非统计报告。

## 根因 (三路 read-only 分析 + 本会话 jsonl 复核)
- **搜索健康**: 326 池, 轮转采样 210 distinct/0 重复/64.4% 覆盖 → "采样塌缩"证伪。
- **经验池第一轮即固定点**: iter1=iter2 字节同, iter3 差 9B(截断); 9 条全泛化陈词, 含 C++ long long(Python 目标)/stdin 断言(inapplicable)。
- **候选净抵消**: net −7/−1/0, 120 regress 全真实格式退化 (非记账 bug)。
- **根因在代码**: `experience/templates.py` 的 GROUP_ADVANTAGE "REJECT specific/domain" + CROSS_PROBLEM_MERGE "Reject problem-specific" **显式命令剔除具体规则**; 而 SkillOpt 的收益几乎全来自这些具体"格式套利+题特异配方"规则。
- 对照: Evolver 全量从 S₀ 重写 (不累积) vs SkillOpt 对当前 skill 做 ≤4 条带锚点补丁 (累积 2371→17598c, 6 accept)。

## 方案 (docs/evolver_v2_design_20261208.md)
- M1 提取去偏 (删 REJECT, 加 Anchor 必填 + 传 fail_reason)
- M2 合并按 trigger 聚类保留互异失败模式 (非泛化去重) + 机制有效性闸
- M3 生成改增量补丁 (对当前 skill, 非 S₀ 重写)
- M4 门控主判据不变; 加 format_arbitrage_net vs algo_net 子观测
- 开关默认 OFF = 现行不变; independent branch `evolver-v2-evidence-anchored`
- 验证: L0 Mock → L1 离线回放 (池不落固定点) → L2 小规模(需批预算) → L3 跨模型

## 诚实边界
+8.83pp 是全 2765 test 口径 (1886/2736=0.6893), SkillOpt summary 仅跟踪 99 题 selection (41→53); best_skill 有空 header bug, 真实内容≈5 格式规则+12 配方。

## 不做
不改冻结 GLM 结果; 不用 Test 作反馈; 不补跑 70 题采集; L2 需用户批准预算。

## 关联
- [[glm-3round-keepprev-rootcause-20261208]] [[cross-model-summary-correction-20261208]] [[glm-s0-low-0api-forensics-20261208]]
- Issue #191

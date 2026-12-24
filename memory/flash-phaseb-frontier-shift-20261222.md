---
name: flash-phaseb-frontier-shift-20261222
description: Phase B 三臂统一评估 — SkillOpt@16K 追平 S0@32K, Accuracy-Compute frontier 前移一整档
metadata:
  type: project
---

# Phase B 三臂统一评估 (2026-12-22, 进行中)

## 状态
- Phase B 编排器自动推进中 (PID 69833, 17.5h+)
- 已完成: S0 三预算, SkillOpt 三预算 (均满 106 题); Evolver@16K 进行中 (47/106)
- 待跑: Evolver@32K/64K
- infra_fail 全程 0 (基础设施稳定, 口径干净)

## ★ SkillOpt 臂三预算完整 (RQ3 核心, 均满 106 题)
| 配置 | mean_pr | full_pass | truncated | infra_fail |
|------|---------|-----------|-----------|------------|
| SkillOpt@16K | 0.3553 | 23.6% | 41.5% | 0 |
| SkillOpt@32K | 0.5252 | 31.1% | 13.2% | 0 |
| SkillOpt@64K | 0.6038 | 48.1% | 2.8% | 0 |
- 单调前沿确认 (16K<32K<64K), full_pass 23.6%→31.1%→48.1%
- 同预算增益 vs S0: @16K +0.101(+40%), @32K +0.170(+48%), @64K +0.157(+35%)
- frontier 前移: SkillOpt@16K=S0@32K(0.3553); SkillOpt@32K(0.5252)>S0@64K(0.4465); SkillOpt@64K(0.6038)独占高地(S0 任何预算达不到)

## ★ 三臂对照 (16K 紧预算, Evolver 部分 47 题)
| 配置 | mean_pr | full_pass | truncated | infra_fail |
|------|---------|-----------|-----------|------------|
| S0@16K | 0.2547 | 18.9% | 42.5% | 0 |
| SkillOpt@16K | 0.3553 | 23.6% | 41.5% | 0 |
| Evolver@16K | 0.2908(部分) | 17.0% | 44.7% | 0 |
- 排序: SkillOpt > Evolver > S0
- Evolver@16K vs S0@16K: +0.036(+14%) — 小幅提升, 远不及 SkillOpt +0.101(+40%)
- Evolver@16K 截断 44.7% ≈ S0 42.5% — Evolver 1823B 简洁 skill 未像 SkillOpt 9039B 激进 skill 那样引导聚焦推理减截断
- 初步结论: 离线优化(SkillOpt) > 自主进化(Evolver) — 与 iter2 未超越 iter1 一致, Evolver 简洁 skill 杠杆弱

## S0 臂三预算 (RQ2 基线, 已完整)
- 单调前沿: 0.2547→0.3553→0.4465, full_pass 18.9%→25.5%→32.1%
- 截断单调下降: 42.5%→20.8%→2.8%
- 边际收益: 16K→32K +0.101, 32K→64K +0.091 (test106 在 64K 仍有显著收益, 比 select71 预算扫描"32K拐点"更乐观, 因 test106 含更难题)

## S0 臂三预算 (RQ2 基线, 已完整)
- 单调前沿: 0.2547→0.3553→0.4465, full_pass 18.9%→25.5%→32.1%
- 截断单调下降: 42.5%→20.8%→2.8%
- 边际收益: 16K→32K +0.101, 32K→64K +0.091 (test106 在 64K 仍有显著收益, 比 select71 预算扫描"32K拐点"更乐观, 因 test106 含更难题)

## 与 RQ1 呼应
RQ1 画像: 推理 62K 字符 vs 正文 25 字符 (推理极冗长, 产出极短). SkillOpt skill 引导更聚焦推理, 减少无效消耗 → 紧预算杠杆最大. 这解释了为何 frontier 前移集中在 16K 档.

## 待续
- SkillOpt@32K/64K 完整结果 (若 32K 维持 0.58, frontier 故事更强)
- Evolver 臂三预算 (iter1=iter2 同 hash, 预期 = 单 skill 三预算, 与 SkillOpt 对比看自主进化 vs 离线优化差异)
- Phase D 累积诊断 (iter1=iter2 同 hash → 编排器将判"无累积进化跳过")
- Phase C 报告 + Phase E 跨模型

关联 [[flash-evolver-iter2-cumulative-20261221]] [[flash-three-arm-skill-comparison-20261221]] [[flash-rq2-budget-sweep-20261216]] [[flash-rq1-stage-profile-20261216]].

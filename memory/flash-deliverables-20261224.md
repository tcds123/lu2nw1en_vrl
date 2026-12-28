---
name: flash-deliverables-20261224
description: Flash线论文交付物已生成 — 主表/frontier/REPORT/parent_and_candidate, 含R test106终评+计算效率论据(R@32K≈SkillOpt@64K)
metadata:
  type: project
---

# Flash 线论文交付物 (2026-12-24)

R test106 终评完成后, 离线生成(0 API) Agent-B §4 要求的交付物, 全部在 `outputs/flash_thinking_study_20261216/evolve_v2/`。

## 交付物清单

| 文件 | 内容 |
|---|---|
| `flash_main_table.csv` | 主表: 7配置(ON/OFF × S0/SkillOpt/Evolver + R), 重建截断率 |
| `flash_frontier.csv` | 预算-性能 frontier: 16K/32K/64K × 三臂 + R |
| `REPORT.md` | 完整报告 8 节(主表/配对差值/两集一致/分层/frontier/截断/配置/claim) |
| `parent_and_candidate.md` | P 与 R 全文并列 + 模块独立开关说明(消融用) |

## 核心数字(论文用)

- **R−S₀ = +0.2075 CI[+0.132,+0.286] 显著** — Flash 线最大 S₀ 增益
- **R−SkillOpt = +0.0377 CI[−0.016,+0.094]** — 点估计正, 不显著
- **Val53 R−P = +0.1006 CI[+0.038,+0.164] 显著** — 两集点估计均正, 方向一致
- **R@32K(0.5629) 介于 SkillOpt@32K(0.5252) 与 SkillOpt@64K(0.6038)** — 计算效率论据: R 用 32K 达接近 64K 效果
- R 截断率 0.245 < SkillOpt 0.358 — truncation-fallback 减少截断
- 净收益分解: 提升25题(Meta18/Normal7) 下降20题(Meta8/Normal12) 持平61

## 截断口径修正

主表截断率全部用 samples.jsonl 逐样本 finish_reason 重建(修正题级 last-sample 覆盖 bug)。
- S₀@16K: bool 0.425 vs 重建 0.670 (bug 差 0.245)
- R@32K: bool 0.066 vs 重建 0.245 (bug 差 0.179)

## 模块消融(待启动)

R 含两个可独立开关模块(HTML注释标记):
- line 77 `ANTI-OVERCONFIDENT-OVERRIDE`: Meta +0.130 来源
- line 88 `TRUNCATION-ANSWER-FALLBACK`: 截断减少来源

消融: 各关一臂在 Val53/test106 重评, 定位 Normal 回退(−0.033)来源。需 API。

相关: [[evolve-v2-test106-result-20261224]] [[review-verification-20261224]] [[evolve-v2-anti-override-20261224]]

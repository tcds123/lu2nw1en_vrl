---
name: flash-phaseb-audit-20261222
description: Phase B 离线审计 — 完整性/配对CI/Meta分解/错转对; 收益几乎全来自Meta题, NonMeta净零或负
metadata:
  type: project
---

# Phase B 离线审计 (2026-12-22, Phase B 运行中并行执行)

## 审计范围
纯离线读 outputs/flash_thinking_study_20261216/unified_eval/ 已落盘数据, 不修改算法/不干预运行.
脚本: scripts/flash_study/audit_offline.py, 报告: outputs/flash_thinking_study_20261216/audit/audit_report.json

## §1 完整性核验 (通过)
- S0 三预算 + SkillOpt 三预算: 均满 106 题 × 3 样本 = 318 样本/配置, 采样/题=3.00
- Evolver@16K: 满 106 题; Evolver@32K: 22 题(进行中); Evolver@64K: 未开始
- infra_fail 全程 0 (基础设施稳定, 无弃题, 口径干净)
- budget 生效确认: trace max_tokens 各配置 = 16384/32768/65536, 与配置一致

## §2 题号覆盖 (已完成配置一致)
- 8 个已完成/进行中配置题号集与 S0@16K 一致 (106 题)
- Evolver@32K(22)/@64K(0) 未完成, 预期完成后一致

## §3 逐题配对 bootstrap CI (★ 核心统计, n_boot=10000, 排除 infra_fail)

### SkillOpt vs S0 (★ 三预算均显著)
| 预算 | Δmean | CI_low | n_pair | 显著? |
|------|-------|--------|--------|-------|
| 16K | +0.1006 | +0.0314 | 106 | ✓ |
| 32K | +0.1698 | +0.1069 | 106 | ✓ |
| 64K | +0.1572 | +0.0943 | 106 | ✓ |

### Evolver vs S0
| 预算 | Δmean | CI_low | n_pair | 显著? |
|------|-------|--------|--------|-------|
| 16K | +0.0346 | -0.0220 | 106 | ✗ 不显著 |
| 32K | +0.2273 | +0.0909 | 22(部分) | ✓ 但样本小 |

### SkillOpt vs Evolver
| 预算 | Δmean | CI_low | n_pair | 显著? |
|------|-------|--------|--------|-------|
| 16K | +0.0660 | -0.1195 | 106 | ✗ SkillOpt 不显著领先 |
| 32K | +0.0000 | -0.1061 | 22 | ✗ (部分) |

### frontier 前移显著性
| 对比 | Δmean | CI_low | 显著? |
|------|-------|--------|-------|
| SkillOpt@16K vs S0@32K | +0.0000 | -0.0723 | ✗ 追平但不显著超 |
| SkillOpt@32K vs S0@64K | +0.0786 | +0.0094 | ✓ 显著超 |
| SkillOpt@64K vs S0@64K | +0.1572 | +0.0943 | ✓ |

## §4 Meta/Non-Meta 分解 (★★ 收益来源核心解释)

| 对比 | Meta Δ | Meta CI | n | NonMeta Δ | NonMeta CI | n |
|------|--------|---------|---|-----------|------------|---|
| SkillOpt-S0@16K | +0.290 | +0.188 | 46 | **-0.044** | -0.117 | 60 |
| SkillOpt-S0@32K | +0.377 | +0.275 | 46 | +0.011 | -0.050 | 60 |
| SkillOpt-S0@64K | +0.297 | +0.188 | 46 | +0.050 | -0.000 | 60 |
| Evolver-S0@16K | +0.159 | +0.080 | 46 | **-0.061** | -0.128 | 60 |
| Evolver-S0@32K | +0.400 | +0.167 | 10(部分) | +0.083 | +0.000 | 12(部分) |

**★ 核心发现: SkillOpt 和 Evolver 的增益几乎全部来自 Meta 题 (46/106=43.4%)**
- Meta 题: 两臂均大幅显著正向 (SkillOpt +0.29~0.38, Evolver +0.16~0.40)
- NonMeta 题 (60题=56.6%): 两臂净零甚至显著为负 (@16K SkillOpt -0.044/Evolver -0.061)
- @64K SkillOpt NonMeta 边际 (+0.050, CI=-0.0000 刚跨0)
- **收益来源 = Meta-option 默认策略**: SkillOpt skill 含 "default to the meta-option" 显式策略; Evolver skill 含 "select the meta-option unless..." 策略. 两臂都教会模型识别并选 meta 选项, 非 meta 题无实质推理改进.

## §5 样本级翻转 (@32K)
| 对比 | n_samples | base错→cand对 | base对→cand错 | 净改善 | 截断 base→cand | 解析失败 base→cand |
|------|-----------|---------------|---------------|--------|----------------|---------------------|
| SkillOpt-S0@32K | 318 | 74 | 20 | 54 | 66→56 | 66→56 |
| Evolver-S0@32K | 81(部分) | 20 | 4 | 16 | 9→7 | 9→7 |
- 两臂净改善为正 (改善多于退化); SkillOpt 体量大 (318 样本净54)
- 截断/解析失败都减少 (SkillOpt 66→56), 说明 skill 也改善完成率

## §6 排名 (★ 暂记为待验证假设, 待 Evolver@32K/64K 完成后复核)
- @16K: SkillOpt(0.3553) > Evolver(0.2893) > S0(0.2547)
- @32K: Evolver(0.5455, 22题部分) > SkillOpt(0.5252, 106题) > S0(0.3553) — ⚠ Evolver 部分样本, 待完整
- @64K: SkillOpt(0.6038) > S0(0.4465) > Evolver(待跑)
- **修正**: 之前"三臂排序 SkillOpt>Evolver>S0 在所有预算成立"不成立 — @32K Evolver 部分样本反超, 需等完整

## 历史成绩 vs 统一终评差异 (待复核项)
- SkillOpt 训练时 val best=0.5094(step8), test106=0.5566 (历史); 统一终评 SkillOpt@32K=0.5252
- 差异来源: 历史评测可能不同温度/k/数据口径; 统一终评固定 EVAL_TEMP=0.3, k=3, test106, Thinking ON
- Evolver 搜索阶段 deadline (EVAL_DEADLINE_S=5400s) 对选优影响: iter2 所有 merge 算子 0 promoted, 因 deadline 弃题 60-70% 阻断全局重评分. 但 Evolver 最终 skill=iter1 skill, 搜索 deadline 未改变最终选优结果 (iter1 本身在 deadline 较轻时产出).

## 待验证假设 (冻结前须复核)
1. SkillOpt @三预算显著优于 S0 — 已验证 (CI>0)
2. Evolver @16K 不显著优于 S0 — 已验证 (CI<0)
3. 收益全来自 Meta 题 — 已验证 (NonMeta CI 跨0或负)
4. SkillOpt vs Evolver 谁优 — @16K 不显著; @32K 待 Evolver 完整
5. frontier 前移 — SkillOpt@32K 显著超 S0@64K (已验证); SkillOpt@16K 追平但不显著超 S0@32K

关联 [[flash-phaseb-frontier-shift-20261222]] [[flash-evolver-iter2-cumulative-20261221]] [[flash-three-arm-skill-comparison-20261221]].

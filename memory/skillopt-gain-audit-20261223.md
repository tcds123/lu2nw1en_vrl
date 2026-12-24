---
name: skillopt-gain-audit-20261223
description: SkillOpt收益来源审计——截断vs Meta-option策略分解，收益96%来自Meta题
metadata:
  type: project
---

# SkillOpt 性能收益与截断机制审计 (2026-12-23)

**完整报告**: `docs/skillopt_gain_audit_report_20261223.md`
**审计脚本**: `scripts/flash_study/skillopt_gain_audit.py`
**数据源**: Flash 三臂完整产物 (12配置, 318 samples/配置)

## 核心结论

SkillOpt 在 LiveMathBench 上的收益 (Δ+0.170 @32K) **主要由 Meta-option 策略驱动, 非截断减少, 非数学推理改善**。

1. **截断减少只解释 17–28% 收益** (SkillOpt 28%, Evolver 17%); 72–83% 来自均未截断题。
2. **收益集中在 Meta 题 (46题)**: Δ+0.377 CI[+0.275] 显著; NonMeta (60题): Δ+0.011 不显著。
3. **Meta 收益 85% (39/46) 来自均未截断题** (Δ+0.385 CI显著)——纯策略收益, 与截断无关。
4. **64K 截断消除后收益依旧**: Meta Δ+0.297 显著, NonMeta Δ+0.050 不显著。
5. **Skill 知识形成**: meta-option 策略 STEP1 引入 (v0001), STEP7 大幅强化 (v0006→v0007, hard 0.302→0.509)。
6. **未发现独立于截断与 Meta 捷径的数学推理收益**: NonMeta 均未截断题 Δ−0.043 不显著。

## 关键数据 (SkillOpt vs S₀ @32K ON)

- 全部题: Δ+0.170 CI[+0.107,+0.239]
- Meta题: Δ+0.377 CI[+0.275,+0.478] n=46
- NonMeta题: Δ+0.011 CI[−0.050,+0.072] n=60
- 截断变化题: Δ+0.250 (贡献28%)
- 均非截断题: Δ+0.145 (贡献72%)
- Meta均未截断: Δ+0.385 CI[+0.274,+0.496] n=39
- NonMeta均未截断: Δ−0.043 CI[−0.099,+0.014] n=47

## 八组收益分解 (题级截断四分组, 分量和=总提升, 脚本 gain_decomposition_8groups.py)

口径: 截断相关=T→N+N→T; 能力提升=T→T+N→N (含Meta-option, 不扣除)

| 预算/方法 | 总提升 | 截断相关 | 能力提升 |
|----------|--------|---------|---------|
| 16K SkillOpt | +10.06pp | +4.40 (44%) | +5.66 (56%) |
| 16K Evolver | +3.46pp | +0.94 (27%) | +2.52 (73%) |
| 32K SkillOpt | +16.98pp | +4.72 (28%) | +12.26 (72%) |
| 32K Evolver | +11.01pp | +1.89 (17%) | +9.12 (83%) |
| 64K SkillOpt | +15.72pp | +0.63 (4%) | +15.09 (96%) |
| 64K Evolver | +8.18pp | −0.31 (−4%) | +8.49 (104%) |
| 32K OFF SkillOpt | +12.58pp | +0.63 (5%) | +11.95 (95%) |
| 32K OFF Evolver | +4.40pp | +0.63 (14%) | +3.77 (86%) |

规律: 截断相关收益随预算增大而衰减(16K 44%→64K 4%); 能力提升随预算增大而主导(16K 56%→64K 96%); Thinking OFF 下能力提升仍主导(95%), 说明 Meta-option 策略不依赖原生 Thinking; Evolver@16K 是唯一 CI 跨零的不显著组。

## Skill 策略分类占比

| 策略 | Skill占比 | 收益贡献 |
|------|----------|---------|
| Meta-option任务捷径 | ~70% | 主要 |
| 答案格式/blank纪律 | ~15% | 次要 |
| 推理长度控制 | <5% | 几乎无 |
| 数学知识/通用推理 | ~10% | 几乎无 (NonMeta Δ≈0) |

## 对 Evolver 的借鉴

1. 逐步迭代式强化有效策略 (SkillOpt STEP1→STEP7 渐进)
2. blank 纪律防御格式丢分 (低成本高收益)
3. 注意任务特定捷径的局限: SkillOpt 过度依赖 meta-option, 缺泛化性

**消融方案**: 已设计 A1–A5 (S₀/完整SkillOpt/+截断控制/−meta-option/−blank纪律), 待 Pro/GLM 完成后决定是否执行。不立即启动, 不据 test106 改冻结 Skill。关联 [[flash-offline-audit-20261223]] [[flash-interaction-results-20261222]]。

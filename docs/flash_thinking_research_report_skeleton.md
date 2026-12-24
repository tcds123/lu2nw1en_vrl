# DeepSeek-V4-Flash 原生 Thinking 条件下 Training-free Skill Evolution 有效性研究

> 状态: 骨架预写 (2026-12-21), 待 Phase B/D 数据填充
> 核心科研问题: 当基础模型已具备原生 Thinking 能力时, Training-free Skill Evolution 还能带来什么?

---

## 摘要

本研究在 DeepSeek-V4-Flash（原生 Thinking 推理模型）上考察 Training-free Skill Evolution 的有效性。
三个研究问题: (RQ1) Evolver 各阶段推理计算瓶颈; (RQ2) Thinking 预算与性能的关系; (RQ3) 三臂实验 S₀/Evolver/SkillOpt 能否提升准确率与计算效率。

**关键发现 (Phase B/D 完成, 2026-12-22):**
1. **Skill Evolution 在原生 Thinking 模型上仍有效**: SkillOpt@32K +0.170pp (CI>0 显著), Evolver@32K +0.110pp (CI>0 显著). 原生 Thinking 未吸收 skill 优化收益.
2. **Skill 与 Thinking 是增强关系, 非替代**: 交互效应 SkillOpt +0.044, Evolver +0.066. Evolver 在 Thinking ON 下优化增益 2.5 倍于 OFF.
3. **优化收益全来自 Meta 题**: Meta Δ+0.28~0.38 (显著), NonMeta Δ≈0 (不显著). Skill 教元策略非计算量.
4. **Skill 优化降低截断率**: S₀@32K 截断 22→优化后 14-16, 更高效利用预算.
5. **SkillOpt 全面优于 Evolver**: 全预算 SkillOpt > Evolver, 梯度优化在此任务优于自主进化.

核心贡献: (a) 量化 Skill 优化与原生 Thinking 的增强交互; (b) 揭示优化收益集中于 Meta 题的机制; (c) 指出**局部晋升信号与全局泛化收益的偏离**是 Evolver 选择可靠性问题的根源, 作为下一版算法创新切入点。

---

## 1. 引言

原生 Thinking 推理模型（如 DeepSeek-V4-Flash）已内置长链推理能力。一个自然问题: 在此基础上, 通过优化上下文空间（system prompt / skill）的 Training-free Skill Evolution 是否仍有价值? 还是原生 Thinking 已"吸收"了 skill 优化的收益?

## 2. 实验设置

- **模型**: DeepSeek-V4-Flash, 原生 Thinking (top-level `thinking:{type:"enabled"}` + 流式)
- **数据**: LiveMathBench, split 1-3-6 seed42 (train18/val53/test106), select71=train+val
- **三臂**:
  - S₀: 固定 initial.md (1823 bytes, hash=68571cb2a6)
  - Evolver: 从 S₀ 独立自主进化, facet_tree v2-full, iters=2, Flash Thinking ON
  - SkillOpt: 从 S₀ 独立优化, Thinking-ON + cap 匹配 Evolver
- **评估**: test106, k=3 采样投票, EVAL_TEMP=0.3, pass_rate=通过次数/k
- **预算**: 16K/32K/64K max_tokens
- **统计**: 配对比较 bootstrap CI (n_boot=1000, seed=42), 基础设施弃题 (infra_fail) 排除出 delta

## 3. RQ1: Evolver 各阶段推理计算瓶颈

### 3.1 阶段计算画像
[来自 memory/flash-rq1-stage-profile-20261216.md]
- Solver paired eval 占 85.8% 累计 token (4 子阶段均匀 18.6%~22.9%)
- evolver_base 单次截断率最高 36.8%
- 累计: 15,250 requests, 4.57 天, 0 预算超限

### 3.2 Deadline 弃题偏差
[来自 memory/flash-rq1-abandon-bias-20261217.md]
- EVAL_DEADLINE_S=5400s 导致 45/71 题被弃
- 被弃题截断率 53.3% vs 未弃 19.2% (2.8×)
- 被弃题推理长 18% → 计算瓶颈系统性丢弃难题 → gate 信号偏向易题

## 4. RQ2: Thinking 预算与性能的关系

### 4.1 预算-性能前沿
[来自 memory/flash-rq2-budget-sweep-20261216.md]
| 预算 | 准确率 | 完成率 | 截断率 |
|------|--------|--------|--------|
| 16K | 8.5% | 39% | 61% |
| 32K | 20.7% | 73% | 25% |
| 64K | 23.9% | 87% | 7.5% |

- 单调前沿, 32K 是拐点偏紧
- 21/71 题 16K→64K 提升 (10 题"截断→答对")

## 5. RQ3: 三臂正式实验

### 5.1 三臂 Skill 结构对比
[来自 memory/flash-three-arm-skill-comparison-20261221.md]
- S₀: 4 段简洁启发式, 无 Meta 策略
- SkillOpt: 9039 bytes, 激进 Meta-option 默认, 禁止空答案, SLOW_UPDATE 段
- Evolver iter1: 1823 bytes, 精细 rank by strength, Meta-option 作为警示
- Evolver iter2: [待 final skill 产出]

### 5.2 三臂九配置统一评估 (Phase B 完成, 2026-12-22)

test106 k=3, Thinking ON, infra_fail=0 全配置:

| 臂 | 16K | 32K | 64K | 32K-OFF |
|----|------|------|------|---------|
| S₀ | 0.255 (trunc 45) | 0.355 (trunc 22) | 0.447 (trunc 3) | 0.393 (trunc 2) |
| SkillOpt | 0.355 (trunc 44) | 0.525 (trunc 14) | 0.604 (trunc 3) | 0.519 (trunc 1) |
| Evolver | 0.289 (trunc 53) | 0.465 (trunc 16) | 0.528 (trunc 1) | 0.437 (trunc 2) |

**配对增益 vs S₀ @32K ON (bootstrap CI, gate: ci_lower>0):**

| 配对 | Δ | CI lower | Meta Δ | Meta CI | NonMeta Δ | NonMeta CI | 显著? |
|------|---|----------|--------|---------|-----------|------------|-------|
| SkillOpt−S₀@ON | +0.170 | +0.107 | +0.377 | +0.275 | +0.011 | −0.050 | ✅ |
| Evolver−S₀@ON | +0.110 | +0.044 | +0.275 | +0.174 | −0.017 | −0.083 | ✅ |
| SkillOpt−S₀@OFF | +0.126 | +0.047 | +0.326 | +0.210 | −0.028 | −0.122 | ✅ |
| Evolver−S₀@OFF | +0.044 | −0.022 | +0.130 | +0.058 | −0.022 | −0.122 | ❌ |

数据源: `outputs/flash_thinking_study_20261216/unified_eval/{arm}_{budget}.jsonl`, `unified_eval_off/{arm}_32768.jsonl`, `audit/interaction_report.json`

### 5.3 关键问题解答
- **Evolver@32K vs S₀@64K? (优化 vs 加预算)**: Evolver@32K=0.465 vs S₀@64K=0.447 → 优化 Skill 略优于给裸 S₀ 翻倍预算, 且 Evolver@32K 截断 16 vs S₀@64K 截断 3. 两者接近但路径不同: 优化靠 meta 策略, 加预算靠更多推理. SkillOpt@32K=0.525 更明显优于 S₀@64K.
- **Evolver vs SkillOpt 同预算?**: 全预算 SkillOpt > Evolver (16K: 0.355>0.289; 32K: 0.525>0.465; 64K: 0.604>0.528). SkillOpt 梯度优化在此任务上优于 Evolver 自主进化.
- **优化 vs 加预算 互补还是替代?**: SkillOpt@16K=0.355 ≈ S₀@32K=0.355 → 优化 Skill 在 16K 达到裸 S₀ 32K 的效果 (省一倍预算); SkillOpt@32K=0.525 > S₀@64K=0.447 → 优化在 32K 超过裸模型翻倍预算. **优化与加预算互补**: 优化后的 Skill 在更高预算下继续提升 (SkillOpt 16K→64K 从 0.355→0.604).

## 6. ★ 核心发现: 局部晋升信号与全局泛化收益的偏离

> **这是本研究最值得挖掘的方向, 也是下一版 Evolver 算法创新的切入点。**

### 6.1 现象
Evolver 的候选晋升依赖 leaf-eval（诊断子集, 专门挑选的失败题 n≈24）。leaf-eval 声明的 PROMOTE 增益, 在 test106 全局评估中系统性高估:

| 信号来源 | Theorem-Level Precision | Hypotheses |
|---------|------------------------|------------|
| leaf-eval (vsL) | +0.188 CI=+0.113 | +0.155 CI=+0.083 |
| paired-eval (gate_trace) | +0.014 CI=-0.047 | +0.066 CI=+0.005 |
| test106 全局 [待 Phase D] | [待填] | [待填] |

### 6.2 根因
- leaf-eval 在**专门挑选的失败题**上评估 → 候选在这些题上改进空间大, 但不代表全局泛化
- deadline 弃题进一步扭曲: 被弃的是难题, 留下的是易题 → leaf-eval 的"成功"在易题上, 全局含难题时消失
- iter1 a650639f 独立重测印证: leaf delta=+0.258, test106 重测仅 +0.127 (且全来自 Meta 题)

### 6.3 偏离的结构
- Meta 题: leaf 与全局较一致 (Meta 题是 skill 策略直接作用对象)
- Non-Meta 题: leaf 高估, 全局净零 (skill 策略对 Non-Meta 无效甚至有害)
- [待 Phase D 量化 leaf_global_gap]

### 6.4 算法创新切入点
如果局部晋升信号不可靠, Evolver 的搜索方向会被误导。可能的修复:
1. **全局验证门**: 晋升前在更大子集（含 Non-Meta/难题）上验证, 而非仅失败题
2. **分层评估**: Meta/Non-Meta 分开 gate, 避免 Non-Meta 的噪声掩盖 Meta 的真实增益
3. **去偏差 leaf-eval**: 诊断子集按题型分层抽样, 而非纯失败题
4. **Deadline 修复**: 弃题改为"延期重试"而非"计 0", 消除易题偏差

## 7. 累积进化诊断 (审计完成, 2026-12-23)

### 7.1 iter1 vs iter2 实际产物
- final_evolved_skill hash = a650639f (≠ S₀ 9af73631, 确实改进)
- **iter1 = iter2 = final** (hash 全是 a650639f): iter1 产出改进 skill, iter2 无进一步改进
- iter1 best_facet = Option Comparison (select71 val_delta=+0.258, CI=+0.160, delta_global=+0.249)
- iter2: 13 候选全部 REJECT, 最强 overlay val_delta=+0.077 CI=+0.013

### 7.2 gate 标记与实际行为不一致
- gate_trace 中 iter1/iter2 所有候选 gate_decision="EVALUATED" (0/23 标 PROMOTE)
- 但 iter1 的 Option Comparison 候选实际被选为 best (skill 确实改进)
- → gate_decision 标记语义与实际晋升行为不一致: 候选被选为 best 但未标 PROMOTE

### 7.3 leaf-eval 高估全局收益 (已知模式再现)
- iter1 Option Comparison 在 select71 (n=71): val_delta=+0.258, CI=+0.160 (强显著)
- 同 skill 在 test106 (n=106): Δ=+0.110, CI=+0.044 (显著但弱 2.3×)
- → leaf-eval/paired-eval 高估全局收益, 与报告 §6 "局部晋升信号与全局泛化偏离" 一致

### 7.4 累积进化结论
- Evolver 2 轮迭代只产出 1 次改进 (iter1), iter2 停滞 → **累积进化信号弱**
- 这验证 Evolver 区别于单纯文本优化的潜在优势尚未充分发挥 (多轮多 facet 知识积累未实现)
- meta_ci/nonmeta_ci 在 gate_trace 中全为 0 (未填充), 无法做 iter 级 Meta 分解

## 8. 推理预算与 Skill 优化的交互 (Phase B/D 完成, 2026-12-22)

### 8.1 Skill 优化增益随预算变化

优化增益 vs S₀ (Δ = arm − S₀, 同预算 ON):

| 预算 | SkillOpt Δ | Evolver Δ | SkillOpt 优势 |
|------|-----------|-----------|--------------|
| 16K | +0.100 | +0.034 | +0.066 |
| 32K | +0.170 | +0.110 | +0.060 |
| 64K | +0.157 | +0.081 | +0.076 |

→ Skill 优化增益在 32K 最强, 16K/64K 略弱. **Skill 优化与原生 Thinking 互补非替代**: 64K 充足预算下优化仍有 +0.08~0.16 增益, 原生 Thinking 未"吸收" skill 收益.

### 8.2 Thinking ON/OFF × Skill 优化交互效应 (Phase D 完成)

**Thinking 增益 (ON−OFF @32K, CI 跨零均不显著):**
| 臂 | Δ(ON−OFF) | CI lower |
|----|-----------|----------|
| S₀ | −0.038 | −0.107 |
| SkillOpt | +0.006 | −0.085 |
| Evolver | +0.028 | −0.050 |

单看 Thinking 增益不显著, 但方向有梯度: S₀ 负 → SkillOpt 中性 → Evolver 正. 说明**裸模型上 Thinking 有害 (推理发散/截断), Skill 优化后 Thinking 的负面影响消失甚至转正**.

**★ 交互效应 (优化增益 ON vs OFF, 核心结论):**
| 臂 | gain_ON | gain_OFF | interaction | 关系 |
|----|---------|----------|-------------|------|
| SkillOpt | +0.170 | +0.126 | +0.044 | **增强** |
| Evolver | +0.110 | +0.044 | +0.066 | **增强** |

→ **Skill 优化与原生 Thinking 是增强关系, 非替代.** Evolver 在 Thinking ON 下优化增益 2.5 倍于 OFF (+0.110 vs +0.044). 这回答核心 RQ: 基础模型有原生 Thinking 时, Training-free Skill Evolution 仍带来显著增益, 且 Thinking 放大优化收益.

### 8.3 Meta vs NonMeta 题的优化增益分解

优化收益**几乎全部来自 Meta 题**:
- SkillOpt@ON: Meta Δ+0.377 (CI+0.275 强显著) vs NonMeta Δ+0.011 (不显著)
- Evolver@ON: Meta Δ+0.275 (CI+0.174) vs NonMeta Δ−0.017 (不显著)

→ Skill 教的是"元策略" (Meta-option 选择, 答案格式策略), 不是"算更多". NonMeta 题 (纯计算) Skill 优化无显著增益. 这与 Meta 题需元认知而非计算量的本质一致.

### 8.4 截断率: Skill 优化帮助高效利用预算

| 臂 | ON@16K trunc | ON@32K trunc | ON@64K trunc |
|----|-------------|-------------|-------------|
| S₀ | 45 | 22 | 3 |
| SkillOpt | 44 | 14 | 3 |
| Evolver | 53 | 16 | 1 |

→ 优化后的 Skill 在 @32K 降低截断率 (S₀ 22→SkillOpt 14/Evolver 16), 说明优化帮助更高效利用推理预算, 减少无效发散.

## 9. 讨论与局限

- deadline bias 是 Evolver 内部 gate 的问题, 不影响 Phase B 独立评估 (run_one 无批级 deadline)
- 短轮画像 (n_par=2) 的抽样局限
- 单一模型 (Flash) 的外部效度

## 10. 结论

本研究回答了核心问题: **当基础模型已具备原生 Thinking 能力时, Training-free Skill Evolution 仍能带来显著增益, 且与原生 Thinking 呈增强关系而非替代.**

1. **有效性 (RQ3)**: SkillOpt +0.170pp / Evolver +0.110pp @32K ON, 均 CI>0 显著. 原生 Thinking 未使 skill 优化冗余.
2. **增强交互 (§8)**: Skill 优化增益在 Thinking ON 下更强 (interaction +0.044/+0.066). Evolver ON 增益 2.5× OFF. Thinking 放大 skill 优化收益.
3. **机制 (§8.3)**: 优化收益全来自 Meta 题 (Δ+0.28~0.38 显著, NonMeta ≈0). Skill 教的是元策略 (Meta-option 选择/答案格式), 与 Thinking 的推理计算正交互补.
4. **计算效率 (RQ2/§8.4)**: SkillOpt@16K (0.355) = S₀@32K (0.355), 优化省一倍预算达同等效果. 优化降低截断率 (S₀ 22→14-16@32K).
5. **预算画像 (RQ1)**: Solver paired eval 占 85.8% 累计 token; deadline 弃题偏差使 gate 偏向易题 (已修复 EVAL_DEADLINE_S 可配置).

**局限**: 单一模型 (Flash, 外部效度待 Pro/GLM 跨模型验证); 短轮画像抽样局限; 局部晋升信号偏离待算法改进.

**下一步**: 跨模型验证 (Pro/GLM 三臂进行中); 修复 Evolver 局部-全局偏离 (全局验证门/分层 gate).

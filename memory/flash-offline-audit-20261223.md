---
name: flash-offline-audit-20261223
description: Flash四项离线审计 — 完整双侧95%CI/iter1-iter2诊断/Pro Token口径/SkillOpt 53题划分确认
metadata:
  type: project
---

# Flash 四项离线审计 (2026-12-23)

## 审计1: Flash 交互效应完整双侧 95% CI

原 interaction_analysis.py 只返回 CI lower (2.5百分位=单侧97.5%下界). 补算双侧 95% CI [2.5, 97.5]:

### §2 Thinking 增益 (ON−OFF @32K)
| 臂 | Δ | 双侧95% CI | 结论 |
|----|---|-----------|------|
| S₀ | −0.038 | [−0.107, +0.031] | ⚪CI跨零 |
| SkillOpt | +0.006 | [−0.085, +0.101] | ⚪CI跨零 |
| Evolver | +0.028 | [−0.050, +0.113] | ⚪CI跨零 |

### §3 优化 vs S₀ (双侧95% CI)
| 配对 | Δ | 双侧95% CI | 结论 |
|------|---|-----------|------|
| SkillOpt−S₀@ON | +0.170 | [+0.107, +0.239] | ✅显著 |
| SkillOpt−S₀@OFF | +0.126 | [+0.047, +0.204] | ✅显著 |
| Evolver−S₀@ON | +0.110 | [+0.044, +0.176] | ✅显著 |
| Evolver−S₀@OFF | +0.044 | [−0.022, +0.110] | ⚪CI跨零 |

### §4 交互效应
- SkillOpt: gain_ON=+0.170, gain_OFF=+0.126, interaction=+0.044 → 增强
- Evolver: gain_ON=+0.110, gain_OFF=+0.044, interaction=+0.066 → 增强

**核心结论不变**: SkillOpt/Evolver @ON 均双侧 CI 下界>0 显著; 交互效应增强.

## 审计1补充: iter1 vs iter2 最终诊断

### 关键发现
- final_evolved_skill hash = a650639f (≠ S₀ hash 9af73631, 确实改进)
- **iter1 = iter2 = final** (hash 全是 a650639f): iter1 产出改进 skill, iter2 无进一步改进
- iter1 best_facet = Option Comparison (val_delta=+0.258, CI=+0.160, n=71, delta_global=+0.249)
- gate_trace 标记: gate_decision="EVALUATED" (非 "PROMOTE"), gate_reason=None
  → **gate 标记语义与实际晋升行为不一致**: 候选被选为 best 但未标 PROMOTE
- iter1: 0/10 标 PROMOTE; iter2: 0/13 标 PROMOTE (但 best skill 确实从 iter1 产出)
- baseline_val delta=−0.141 (baseline 在 select71 上表现, 口径待核实)
- meta_ci/nonmeta_ci 在 gate_trace 中全为 0 (未填充, 与 interaction_report 不同)

### 含义
- Evolver 2 轮迭代只产出 1 次改进 (iter1), iter2 停滞 → 累积进化信号弱
- gate_decision 标记 "EVALUATED" 而非 "PROMOTE" 但 skill 实际被晋升 → 报告 §6 "局部晋升信号与全局泛化偏离" 的佐证
- iter1 在 select71 上 +0.258 (强), test106 上 +0.110 (弱) → leaf-eval 高估全局收益 (已知模式)

## 审计2: Pro 推理 Token/正文 Token/截断原因/255K 口径

### 字段口径
- `n_reason_chars`: **字符数 (chars)**, 非token. mean=255128, max=432684. 历史汇报"255K"指此.
- `n_completion_tokens`: 3采样**之和**的token数. mean=69916, max=98304.
- `n_reason_tokens`: **None** (未填充, API未返回reasoning token计数)
- per-sample `completion_tokens`: mean=23305, max=32768 (**32K预算生效**, per-sample不超32K)

### 截断原因
- samples.jsonl: finish_reason = stop:188, **length:130** (130/318=41%截断)
- 截断 = 推理耗尽32K预算 (finish_reason="length"), 非API错误
- 主jsonl `fail_reason` 全为空字符串 (未填充原因文本)
- 截断题 reason_chars mean=327K, 非截断题 198K (截断题推理更长)

### 结论
- 255K 是**字符数口径**, 不是token. Pro 推理文本极长但实际token在32K预算内.
- Pro 截断率高 (44%题/41%采样) 因 Pro Thinking 推理极长, 32K预算下推理未完即耗尽.
- 需 Pro@64K 诊断验证更大预算是否降低截断率 (待主实验完成后决定).

## 审计3: Pro SkillOpt 53题 selection eval 划分确认

### 确认结果 ✅ 无混淆
- SPLIT: train=18, val=53, test=106 (items.json格式)
- SkillOpt config: sel_env_num=71, split="valid_seen"
- `valid_seen` = `val` (53题), `valid_unseen` = `test` (106题) — 源码 base.py:156,159 定义
- 日志 "Selection items: 53" = val集 (53题), **不是** select71 (train18+val53)
- **53题selection eval = val集**, 与 18题train(优化用) 和 106题test(终评用) **完全分离**

### 注意
- config sel_env_num=71 但实际 selection items=53: valid_seen 只取 val(53), env_num=71 是上限但 val 只有53题.
- train(18题) = 优化搜索池 (ROLLOUT用)
- val(53题) = selection eval (gate门控用, valid_seen)
- test(106题) = 终评 (unified_eval_3arm, valid_unseen)
- 三者无交叉, 协议正确.

## 审计4: Pro@64K 预算诊断 — 待定
- 用户指示: Pro/GLM 三臂主实验完成后再决定是否增加 Pro@64K.
- 当前状态: Pro SkillOpt 仍在跑 (STEP 6/12), 未到决策点.
- 预判: Pro@32K 截断率44%, 64K可能显著降低截断率 (参照 Flash S₀: 32K trunc22% → 64K trunc3%).

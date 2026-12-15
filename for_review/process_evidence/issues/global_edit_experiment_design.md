---
name: global-edit-experiment-design
description: Global Edit 对照实验设计 — Local vs Global Edit 消融, 以 G₄ 为共同起点, 6000 calls 预算
metadata:
  type: reference
---

# Global Edit 对照实验 — 实验设计

建立于 2026-12-08。待授权执行。

## 动机

SkillOpt P0d 的主要增益来源是 "Strongest Provable Statement Protocol" (2934 chars 新 section)。
Evolver v3 的 facet_edit 被 facet_decompose 严格锁定在 4 section 内, 无法创建新 section。
本实验验证: 放开编辑范围是否能使 Evolver 找到类似 SkillOpt 的综合策略。

## 实验设计

### 共同约束

| 维度 | 设置 |
|------|------|
| 起点 | G₄ = cbab480ae4 (1819 chars, 4 sections) |
| 模型 | DeepSeek-V3.2 |
| Eval | paired eval, k=3, shuffle_seed=0 |
| Select 集 | 71 题 (train 18 + val 53) |
| Gate | bootstrap CI_lower > 0 (保持 v3 门控) |
| 失败证据 | S₀ 表现 (复用 v3 s0_cache + failure labels) |
| 禁止 | SkillOpt 规则注入, L2/test 错题, 人工策略 |
| 预算 | 6000 calls (独立) |

### Group A: Local Edit (N=4)

- 生成: facet_edit × 4 (每个 facet 1 候选)
- 输入: 该 facet 段 + diag 失败子集 + 失败类型标签
- 约束: 仅编辑目标 facet, global_inherit 从 G₄ 非目标段
- Prompt: 同 v3 的 FACET_EDIT_PROMPT

### Group B: Global Edit (N=4)

- 生成: global_edit × 4 (不同 temperature: 0.6, 0.8, 1.0, 1.2)
- 输入: G₄ 全文 + 全 diag_items (71题) 失败分布 + 类型标签
- 约束: 可编辑任意位置、添加新 section、重写内容
- 保留: Final Answer 段 (frozen)
- Prompt: "你看到完整系统提示词和全部失败分布。可修改任意部分、添加新 section..."

### 评估

每个候选:
1. Leaf eval (C vs G₄ leaf)
2. Global eval (C vs G₄)

8 候选 × 2 evals × 71q × 3k ≈ 3,408 calls (base)
+ 生成 8 calls + retries/overhead ≈ 200 calls
─ 实验总计 ≈ 3,600 calls

### L2 终局 (实验后, 单独预算)

评估对象: S₀, G₄, Group A best, Group B best
- 4 skills × 3 pairwise comparisons vs S₀ ≈ 1,908 calls
- 或: 4 independent evals × 106q × 3k ≈ 1,272 calls
- 预算: 预留 2,000 calls

## 实现

- Worktree: `/tmp/livemath-global-edit-exp`
- 脚本: `global_edit_experiment.py` + `launch_global_edit.sh`
- 基于 v3-fixed 树 (56e4602)
- 复用: eval_paired, bootstrap_ci_lower, budget_guard, gate_trace

## 预期结果类型

| 场景 | 含义 |
|------|------|
| Group B 产生 CI>0 候选 (Local 无) | 编辑范围是 bottleneck |
| 两组均无 CI>0 | CI gate 是统 bottleneck (非编辑范围) |
| 两组均有 CI>0 | 对比 Δ 大小 → 量化编辑范围贡献 |
| Group B 产生 new section 类似 SkillOpt | 验证空间搜索能力 |
| Group B 内容膨胀无改进 | 编辑范围非主因, 需改进引导 |

## 参考

- [[livemath-skill-evolution-ledger]]
- [[run-e-v3-launch-20261207]]
- `docs/` 下的 facet_tree 设计文档

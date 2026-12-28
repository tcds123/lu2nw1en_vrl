---
name: task1-parent-audit-20261225
description: Task1父本核查 — Evolver真父本=a650639fd7(1823B,sha256=37d2bfcc,test106=148/318=0.4654); R错用SkillOpt父本b6e74a10; 纠正为Evolver-AR
metadata: type: project
---

# Task 1: 父本核查与 R 父本错误确认 (2026-12-25)

## 真实 Evolver 最终技能 (三线索全匹配)

| 线索 | 声明 | 实际 | 匹配 |
|---|---|---|---|
| 字节 | 1823B | 1823B | ✓ |
| sha256前8 | 37d2bfcc | 37d2bfcc | ✓ |
| MD5前8 | a650639f | a650639f | ✓ |

**绝对路径** (3处内容相同):
- `outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md`
- `outputs/flash_thinking_study_20261216/stage1_evolver/flash_stage1_evolver_20261216_192116/run_20261216_192118/final_evolved_skill.md`
- `outputs/flash_thinking_study_20261216/candidate_verify/cand_a650639fd7.md`

**终评关联**: `unified_eval/Evolver_32768.jsonl` (test106, 32K ON, k=3)
- mean_pass=0.4654, 整数 148/318 (Meta 55/138, Normal 93/180)
- skill_path = final_evolved_skill.md (哈希匹配 ✓)

**晋升轨迹**: S₀(68571cb2a6, 1017B) → iter1 facet_edit(Option Comparison) → a650639fd7 PROMOTE (val_delta=+0.2582, CI_lower=+0.1596) → iter2 12候选全未超越 → final=a650639fd7

## R 为什么用错父本

Agent-B §3 第24行明确: "从已冻结的 **Evolver 全局赢家 P** (1823B, 37d2bfcc) 继续演化"。

但 memory/evolve-v2-anti-override 第12-14行记录: 上一轮因"用户优先级: 性能突破为主"，把父本从 Evolver 赢家(0.4654) 换成 SkillOpt 赢家(0.5252, b6e74a10, 9039B)。**违反了 Agent-B §3 要求**。

R = SkillOpt赢家 + 2模块(anti-override + truncation-fallback)。R 是"从 SkillOpt 继续演化"，不是"从 Evolver 继续演化"。

## 是否已有从 Evolver 父本的二次演化

**无**。现有产物:
- `candidate_verify/verify_a650639fd7_v2/` = Evolver父本在select71的verify(非二次演化, 是父本基线验证)
- select71 verify: cand_mean_pass=0.3427 vs S₀ 0.2160, delta=+0.1268 CI_lower=+0.0329
- Val53部分(提取): Evolver父本 mean_pass=0.3711

**无任何从 a650639f 出发的自主二次演化实验**。Task 2 (Evolver-AR) 需新建。

## Evolver父本 Val53 基线

- 从 select71 verify 提取 Val53 部分: mean_pass=0.3711
- **兼容性待确认**: verify 的 shuffle_seed/选项排列可能与 unified_eval 口径不同
- 若不兼容, Evolver-AR 须重评父本 Val53 (用 unified_eval --arm EvolverParent --split val)

## 对比 (三个父本, test106)

| 父本 | 技能 | 字节 | test106 | Meta/138 | Normal/180 |
|---|---|---|---|---|---|
| S₀ | 68571cb2a6 | 1017 | 0.3553 (113) | 17 | 96 |
| **Evolver** | a650639fd7 (37d2bfcc) | 1823 | 0.4654 (148) | 55 | 93 |
| SkillOpt | b6e74a10 | 9039 | 0.5252 (167) | 69 | 98 |
| R(错父本) | 958fa75f | 12692 | 0.5629 (179) | 87 | 92 |

相关: [[evolve-v2-anti-override-20261224]] [[meta-label-audit-20261225]] [[flash-deliverables-20261224]]

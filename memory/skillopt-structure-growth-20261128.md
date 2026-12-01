# SkillOpt 结构生长 vs B 结构锁定 — E 设计验证 (2026-11-28)

## 核心对比

| 维度 | S₀ (initial.md) | B (best_skill_iter2) | SkillOpt v0002 | E 预期 |
|------|-----------------|---------------------|----------------|--------|
| 段数 | 4 | **4 (未增长)** | **10 (增长6段)** | >4 (W05 解除meta-skip后) |
| Meta 专段 | 无 | **无 (expand 跳 meta)** | **2 段** (Decision Procedure + Strategy) | 应独立发现 |
| 字符数 | 1018 | 2059 | 9926 | 增长 |

## SkillOpt v0002 的 10 段结构

```
S₀ 4 段:                          SkillOpt v0002 10 段:
## Option Comparison               ## Option Comparison (强化)
## Theorem-Level Precision         ## Theorem-Level Precision (强化)
## Hypotheses                      ## Hypotheses (强化)
## Final Answer                    ## Final Answer (强化)
                                   ## Strength Discrimination      ← 新段
                                   ## Meta‑Option Decision Procedure ← 新段 (meta专段)
                                   ## Domain and Range Precision   ← 新段
                                   ## Meta‑Option Strategy for 'Strongest Provable' Questions ← 新段 (meta专段)
                                   ## Domain‑Specific Heuristics   ← 新段
                                   ## Final Decision Rule          ← 新段
```

## 关键洞察

1. **SkillOpt 独立发现了 meta 是关键失败类别** → 长出 2 个 meta 专段. 这与 B 的诊断完全一致 (meta 占 50% 失败), 但 B 因 meta-skip (I06) 无法 expand 攻 meta → 无法长出 meta 专段 → 结构锁死在 4 段.

2. **SkillOpt 的结构生长路径 = E 的设计目标**. E 的 W05 (解除 expand meta-skip) + W04 (dynamic_registry 继承新段) 正是要让 evolver 自主走通这条路: 发现 meta 未覆盖 → expand 生成 meta 段 → 晋升 → 继承 → 结构 4→5→...

3. **SkillOpt 是独立方法走通了, E 要让我们的 evolver 也走通**. 这不是复制 SkillOpt (E test-blind, 不注入 SkillOpt 已知规则), 而是验证 "自主发现结构生长" 这条路径在正确算法下可达.

## 对论文的意义

- **三瓶颈证据链完整**: B 真实数据 (结构锁 4 段) + SkillOpt 对照 (结构长到 10 段) + E 设计 (解除锁定的修复) → 三角验证
- **E 的 northstar**: 不是超过 SkillOpt 的绝对 pass rate (SkillOpt 56.05% 是优化后结果), 而是验证 evolver 能否自主达到结构生长 (best_n_sec > 4) + 在 test=106 上的 L2 增益
- **诚实披露**: SkillOpt 已知 test=124 (含我们 test=106 的 100%) 时优化 (见 [[skillopt-split-overlap-20261128]]), 我们 test-blind. E 不与 SkillOpt 直接比绝对值, 只比 "同协议重评" 的 test=106 pass rate.

## W12 重评价值

SkillOpt v0002 在我们 test=106 (k=3, shuffle_seed=0, paired) 上的 pass rate 是关键基线:
- 历史 northstar: 56.05% (test=106)
- B 当前 best: S₀ + OC 强化 (delta=+0.089 on val)
- E 目标: 结构生长后的 best 在 test=106 上是否接近/超过 SkillOpt

W12 重评 (~636 calls, 25min) 将给出 SkillOpt 在我们 split 上的精确 pass rate, 作为 E 的对照基线.

**关联**: [[runB-three-bottlenecks-real-api-20261128]] / [[skillopt-split-overlap-20261128]] / [[mathline-weekend-execution-20261128]]

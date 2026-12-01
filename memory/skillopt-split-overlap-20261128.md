---
name: skillopt-split-overlap-20261128
description: SkillOpt frozen skill 与我们 test=106 的 split 暴露核查 — 我们test是SkillOpt test=124的100%子集, SkillOpt优化时知道哪些是test题, 须如实披露非完全独立
metadata:
  type: project
---

# SkillOpt split 暴露核查 (2026-11-28, 零API)

## 结论 (任务书 §5.4 要求)

**我们 test=106 是 SkillOpt test=124 的 100% 子集** (106/106 重叠, 0 题仅我们独有).

- 我们的 split: `livemathematicianbench_1-3-6_seed42` (train18/val53/test106), 路径 `/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/...`
- SkillOpt 的 split: `livemathematicianbench_2-1-7_seed42` (train35/val18/test124), 路径 `/data/zhuldz/skillopt/outputs/optimize_ep4/_generated_splits/...`
- 两 split 同 seed42, 同数据源 (`/data/zhuldz/skillopt/data/livemath_raw`), 但**不同比例** (1:3:6 vs 2:1:7)
- 交集: 106 题 (我们 test 全部) 在 SkillOpt test 中
- 仅 SkillOpt test 独有: 18 题 (我们 test 不含)

## 暴露性质 (诚实判定)

SkillOpt 是 prompt 优化器, 其优化流程会评估 test 集上的候选 Skill 表现 (test 集参与 Skill 选择). 因此:
- SkillOpt v0002 在优化时**知道哪些题是 test** (其 test=124 含我们全部 106 题)
- 我们 (Run B/D/E) 的 evolver **只用 train+val=71 (select)**, test=106 在搜索期间不见 (evolver 只在冻结后评估 L2)
- **不对称**: SkillOpt 对 test 集有 (间接) 选择优势; 我们的 evolver 对 test 完全盲

## 对论文的影响 (任务书 §5.4)

1. **不可包装成"双方均未见过该测试集的独立确认"** — SkillOpt 见过.
2. SkillOpt 56.05% (northstar) 是在其 test=124 (含我们 106) 上选 Skill 的结果, 有 test 间接过拟合风险.
3. 我们的 Run B/D/E 在 test=106 上的结果是**test-blind** 的 (evolver 搜索不见 test) — 这是我们的方法论优势, 论文应强调.
4. 重评 SkillOpt frozen skill (W12) 仍有价值: 验证 v0002 在当前 V3.2 上的**绝对表现** (vs S₀ 配对), 但其"选 Skill 时见过 test"的局限须披露.
5. **E−SkillOpt 题级配对差** 仍可计算 (同 106 题, 同 V3.2), 但解读须注明 SkillOpt 有 split 暴露优势, 公平比较应标注此不对称.

## 对 Run E 的设计含义

- Run E 必须保持 test-blind (只用 select=train+val=71 搜索), 这是相对 SkillOpt 的方法论优势.
- 不向 S₀/生成器注入 SkillOpt 的已知成功策略 (任务书 §1.1, §4.2) — SkillOpt 的 Meta-Option Decision Procedure 段是 test-exposed 优化产物, 直接植入会污染 E 的 test-blind 性质.
- E 的 meta-option 策略模块必须由 evolver 从 train+val 失败中**自主发现** (spec §3.1, T01), 非从 SkillOpt 复制.

## 历史口径修正

此前 memory/history-corrections-20261127.md 记 "SkillOpt 56.05% 同 split 同口径" **需补充**: SkillOpt split 是 2:1:7 (test=124), 我们是 1:3:6 (test=106), **非完全同 split** — 是我们 test ⊂ SkillOpt test 的包含关系. 56.05% 是在 SkillOpt 自己的 test=124 上 4-seed 的结果 (northstar), 重评时我们只在 106 题子集上评.

**关联**: [[history-corrections-20261127]] (历史口径) / [[mathline-weekend-execution-20261128]] (W12 前置)

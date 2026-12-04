# Codex 数学线评审 — 整理与执行（2026-11-26）

> 这是用户转来的 codex 对数学线的完整评审。原文见同目录 `codex_mathline_review.md`。本文不是复述，而是**执行 codex 建议的 P0 离线审计**，逐条回答其可验证问题，并修正背景文档中被它抓出的硬错误。

---

## 一、被 codex 抓出的硬错误（已修正）

### 1. LiveMath split 题数不闭合（codex §五.1）—— ✅ 确认是文档笔误

codex 抓得准确。背景文档写 `train35/val18/test106`（159 题，不闭合），**实际 split 是**：

```
/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42/
  train/items.json: 18 题
  val/items.json:   53 题
  test/items.json:  106 题
  合计: 177 题（闭合 ✓）
```

`1-3-6` 比例 = 18:53:106 ≈ 1:3:6 ✓。evolver 源码注释（`skill_evolver_math.py:59`）写的就是 `1-3-6 (train18/val53/test106)`，是我背景文档抄错。**已修正背景文档**。

### 2. "6 机制移植、5 机制 ON" 未说明哪个 OFF（codex §五.4）—— ✅ 补全

5 机制 ON：`paired_rescore` / `rescue_on_reject` / `veto_upper_bound` + `veto_skip_n1`（这是 _veto_regression 的两个子开关） / `facet_group_admit` / `subset_admit`。
**1 机制 OFF**：`held_out_gate`（函数移植但 dormant，split_dir 默认空 → 短路，按用户决定不切 held-out 数据）。
另：`emergent_facets`(EFL) flag 加了但 `_EFL` 永远 None（MCQ taxonomy 未适配，ON=no-op 回退关键词梯）。
codex 补充正确：**rescue 未触发只能说明 smoke 没走到对应干预分支，不能证明 rescue 无效**。

### 3. "诚实门控识别捷径"叙事不准确（codex §五.3）—— ✅ 接受修正

codex 对。CI 门控判断的是"某指标收益是否有统计证据"，**不能仅凭 CI 判断收益是否来自数学推理**。真正揭示捷径的是 P8/P9 子集分析 + Step6 形式对照，不是 CI。同理，门控拒绝候选 ≠ 证明拒绝正确（可能是真实小收益被检出能力不足误拒）。叙事已修正。

---

## 二、codex 七问的离线回答（P0，零 API 已完成）

### Q1：not_meta_n=10 究竟是什么？

**答案：是题数，不是 rollout 数。**

`subset_signal`（`skill_evolver_math.py:489`）的逻辑：
1. `per_item_delta` = `{qid: [d1, d2, ...]}`，每题一个 delta 列表（k 次 rollout 的 cand_pass − base_pass）
2. 先对每题取 mean：`sum(v)/len(v)` → 每题**一个**题级 delta 值
3. bootstrap 在这些**题级** delta 上重采样（`rng.choice(arr, size=(1000, n))`），取 2.5 分位

所以 `not_meta_n=10` = 10 道**非 meta 题**（select 集 71 题里被 classify_item_meta 判为 not-meta 的题数）。**没有把同一题的多个 rollout 当独立样本**——codex 担心的那个错误在这里没发生。但 n=10 是题数，确实小。

### Q2：Option Comparison 两轮正增益是否同一份 skill？

**答案：不是同一份 skill。codex 警告完全正确。**

| 轮次 | facet | hash | delta | ci |
|------|-------|------|-------|-----|
| iter1 | Option Comparison | `0d319a89` | +0.0229 | -0.0035 |
| iter2 | Option Comparison | `5fe9dd30` | +0.0158 | -0.0194 |

两轮是同 facet 下**两个不同的 patch**（hash 不同）。所以"两轮 delta 都正"**不是同一候选的独立重复验证**，而是同 facet 下两个不同候选各自的正向点估计。**不能当独立重复成功**。背景文档原表述（"两轮方向一致"暗示稳定性）有误导，已修正。

另发现：archive_iter2.json 的前 6 项与 iter1 完全相同（hash/delta/ci 一字不差）——archive 是**累积**的，iter2 只追加了 3 个新候选。

### Q3：bootstrap 和 held_out_gate 的实际数据流？

**bootstrap**（已查代码）：
- 重采样单位 = 题（qid 级 mean delta），非 rollout
- 1000 次重采样，`np.random.default_rng(42)`，取 2.5 分位
- k=8 = 每题 8 次 rollout，但进 bootstrap 前已 mean 成题级值
- 基线缓存：paired_rescore ON 时，cand 和 base **同批同题**配对（eval_paired 内 2 批），delta = 同题 cand_pass − base_pass，消去共享采样噪声

**held_out_gate**：本次 OFF（dormant），不涉及数据流。

**关键缺口**：原始 per-item delta **未持久化**到 archive/tree（只存了汇总 val_delta/val_ci）。所以离线**无法精确复算 CI**，只能用解析法估计。这是要补的工程项。

### Q4：AIME Quantity Parsing 修复/退化有无原始输出级证据？

**答案：有，部分可得。**

AIME25 held-out 有 `details_*.json`（`tf_skill_aime_v2/aime25_dir1_step1_heldout_20261022/`），每题含：
- 完整原始 `response` 文本
- `predicted_answer` / `correct_answer` / `pass_rate` / `n_pass`/`n_samples` / `truncated_count` / `fail_reason`

逐题归因已有 memory 记录：AIME26 全稳定救回 Q9/Q11/Q18/Q28（4 题），全稳定搞坏 Q27（1 题），噪声题 25/30。**但要确认几何退化是否真由 Quantity Parsing 条款引起（而非生成随机性），需逐题对比 S₀ vs evolver 的原始 response**——这个离线对比**可做但本次未做完**，列为下一步。

### Q5：σ_pair≈0.044 是什么统计量？

**答案：是 AIME identity 候选两次 eval 的 delta 摇摆幅度，作题级 delta std 的参考。**

出处：`skill_evolver_math.py:3931` 注释 "AIME run6d 证有效: identity 候选两次 eval ±0.044 摇摆 → paired 同批对消"。它是**同一 skill 两次独立评测的 delta 的标准差量级**（≈题级 delta 的 std），**不是 SE**。这直接影响功效计算（见下）。

---

## 三、统计功效审计（codex 审点 A 的定量回答）

**核心问题**：n=10、σ_pair≈0.044 下，CI>0 需要多大真实效应？真实 +0.023 的检出概率是多少？

### 检出下限（CI>0 需 mean > 1.96·σ/√n）

| σ（题级 delta std） | n=10 需 mean > | iter1 候选3 +0.023 能过吗 |
|------|------|------|
| 0.044（AIME 参考） | **+0.0273** (+2.7pp) | ✗ (+0.023 < 0.0273，注定跨零) |
| 0.05 | +0.0310 | ✗ |
| 0.03 | +0.0186 | ✓（勉强） |

### 检出概率（power，真实效应=+0.023, σ=0.044）

| n | power |
|---|-------|
| 10（当前 not_meta） | **38%** |
| 20 | 65% |
| 40 | 91% |
| 71（满 select 集） | 99% |

**结论**：在 n=10 上，真实 +0.023 的信号有 **62% 概率被误拒**。0 晋升的负面证据**不强**——它和"门控功效不足"无法区分。codex 审点 A 判断成立。

但**这不等于"门控过严"**——codex §3.1 的区分是对的：
- 若放宽 CI 阈值 → 会放进假阳性（多候选自适应搜索的选择偏差，codex §3.1 第二点）
- 真正解法是**增大 n**（用满 select=71 题，power 99%）或**隔离确认数据**（codex 两阶段建议），不是降门槛

---

## 四、对 codex 方向建议的采纳

| codex 建议 | 采纳 | 下一步 |
|-----------|------|--------|
| P0 离线统计审计 | ✅ 本次完成 | 见上 §二§三 |
| P0 逐题收益/退化分析 | 🟡 部分 | AIME details 可做（有原始 response），LiveMath per-item 未落盘需补工程 |
| 两阶段候选选择（探索 A / 确认 B） | ✅ 接受 | 写进下一步设计，确认数据须与搜索隔离 |
| 新旧 evolver 正式对照 | 🟡 待定 | 须先完成离线审计 + 设计，未授权不跑 API |
| 条件化 skill / 局部 skill | ✅ 接受为储备 | 先验证适用条件可观测性 |
| 失败模式可迁移性独立研究 | ✅ 接受为论文方向 | codex 方向 D 最有潜力 |
| 暂缓 AIME 防截断 / 堆全局 bullet | ✅ 同意 | 已有 6 路径无收益 |

---

## 五、修正后的当前判断

codex 的核心修正我们接受：**"候选无收益 / 小收益检不出 / 局部收益带负迁移"是三个不同问题，不应统一归入"饱和"**。

修正后：
1. LiveMath 0 晋升 = **功效不足与效应不足无法区分**（n=10 power 38%），非"已证候选无效"
2. AIME +0.100 in-sample **不应作独立确认性证据**（参与搜索 = 有选择偏差）；AIME25/26 +0.019/+0.026 才是外推边界
3. "饱和"应限定为"**当前实验条件下**"，非范式终判
4. 数学线论文角色待用户定（codex Q5）：独立正向结果 vs APPS-Plus 的适用性边界分析

**下一步优先级**（对齐 codex §六）：
1. 冻结复核已有证据（零 API）——补 LiveMath per-item 落盘 + AIME 几何退化原始 response 对比
2. 离线判断瓶颈位置——扩大 n 重算 power / 逐题收益分解
3. 据证据决定是否 LiveMath 新旧机制正式对照（需授权 API）
4. 据证据决定扩展方法（条件化 skill vs 重构候选生成）

---
name: livemath-mid-skill-l2-trajectory-20261209
description: v2 中间晋升 Skill 的 L2 完整轨迹 — G₁/G₃/LEAF1/LEAF2 补评, 发现 G₃/LEAF 显著优于终点 G₄, "先升后退" 轨迹
metadata:
  type: project
---

# LiveMath v2 中间晋升 Skill L2 补评 — 完整演化轨迹 (2026-12-09)

统一协议: test=106, k=3, shuffle_seed=0, eval_paired vs 原始 S₀(68571cb2a6), bootstrap CI, L3 meta/non-meta。同模型 DeepSeek-V3.2 / 同 evaluator。与 G₄ L2 完全可比。
成本: 4×636 = 2,544 calls (每批 636/0 exceeded, n=106 完整)。首轮因 budget_guard 幂等 bug 作废 (Issue #197, 目录 `*_INVALID_budgetbug`), 修正版目录 `outputs/livemath_midL2_eval_20261209_103125/`。

## 结果总表 (按晋升时间顺序)

| Skill | hash | 晋升性质 | 绝对pass | Δ vs S₀ | CI_lower | verdict | meta Δ (CI) | non-meta Δ (CI) |
|---|---|---|---|---|---|---|---|---|
| S₀ | 68571cb2a6 | 基线 | (基准) | — | — | — | — | — |
| **G₁** | 987b015dfc | 全局晋升 (Iter1 OC) | 0.3805 | +3.14pp | −2.52 | medium | **+8.70 (CI +0.72)** | −1.11 (CI −8.89) |
| **G₃** | d60bba73bf | 全局晋升 (Iter1 HY) | 0.3994 | **+5.66pp** | **+0.63** | **strong** | +10.14 (CI +4.35) | **+2.22 (CI −6.11)** |
| **LEAF1** | 89c7e17765 | 叶晋升 (Iter1 TP) | 0.4025 | +5.66pp | +0.31 | strong | +12.32 (CI +5.07) | +0.56 (CI −6.11) |
| **LEAF2** | 0c05cbd8a8 | 叶晋升 (Iter2 TP) | 0.3962 | **+8.18pp** | **+3.46** | **strong** | +14.49 (CI +7.25) | +3.33 (CI −2.78) |
| **G₄** | cbab480ae4 | 全局晋升 (Iter2 OC) | 0.3522 | **+0.94pp** | −4.40 | medium | +9.42 (CI +1.45) | **−5.56 (CI −13.33)** |

## 关键发现

### F1. "先升后退": 终点 G₄ 是所有 G 中最差的一个
- G₁(+3.14) → G₃(+5.66) → **G₄(+0.94)**。全局 G 链**先上升后大幅回落**。
- **后续全局更新损害了先前有效策略**: Iter2 OC 把 G 从 G₃ 更新到 G₄，L2 从 +5.66 掉到 +0.94（−4.7pp）。
- G₄ 的 non-meta 从 G₃ 的 +2.22 翻成 **−5.56**（伤害最重）。meta 仍 +9.4 但总体被 non-meta 拖垮。

### F2. 两个"仅叶晋升"的 TP Skill 反而是最优的
- LEAF2(0c05, +8.18, CI +3.46) > LEAF1(89c7, +5.66) > G₃(+5.66) > G₁(+3.14) > **G₄(+0.94)**。
- **局部分支产生了显著优于最终 G 的 Skill**。LEAF2 是全部 6 个中最好的，且 CI 最窄(+3.46)。
- meta 收益单调递增: G₁ 8.7 → G₃ 10.1 → LEAF1 12.3 → LEAF2 14.5 → G₄ 9.4（G₄ 回落）。
- LEAF2 的 non-meta 也转正(+3.33)，是唯一 non-meta CI 接近 0(−2.78) 的 Skill。

### F3. 对算法设计的启示 (待讨论, 不在此下最终结论)
- **选择政策问题**: 全局 G 晋升门控把"实际上更差"的 G₄ 选为终点（相对 G₃），说明"更高 delta 点估计 + CI>0"的选择在 test 上不稳健（select→test 迁移问题 / winner's curse）。这与"选择 vs 生成 vs 知识积累"三问中的**选择**直接相关。
- **TP 轴的编辑最有效**: 两个 TP 叶(891/0c05)都显著正且 meta 增益最大。OC 轴(产生 G₁、G₄)增益较弱，G₄ 的 OC 更新还造成了 non-meta 退化。
- **知识积累: 叶晋升并未进入全局 G**。LEAF2(最优)从未成为全局 G——它只是 TP 叶，被 G₄ 覆盖。真正的"最优知识"没有传到终点。

### F4. 诚实边界
- **n=106、单次 k=3 采样**: Δ 的采样噪声约 ±1.6pp（G₁ 两次独立测得 +1.57 与 +3.14）。CI 已含此噪声但不含跨 run 变体。
- **不得据 test 表现回选历史 skill 冒充原算法输出**。G₄ 仍是原算法(及 v3 warm start)的正式终点；LEAF2 的 +8.18 是**回顾性分析**发现，不是原算法选出的结果。
- G₄/G₁/G₃ 的先后顺序来自 `v2_final_state.json` + `g_lock_bug_impact_audit.json`（G 链 68571→987b→d60b→cbab）；LEAF1/LEAF2 是叶晋升，非全局 G（leaf-only）。

## 对四个研究问题的回答（初步，基于证据）

1. **已发生的晋升是否真正带来泛化收益？** G₁/G₃ 是(medium→strong)，但**最终 G₄ 的晋升反而损害泛化**(+5.66→+0.94)。"晋升"本身不保证收益。
2. **后续全局更新是否损害了先前有效策略？** **是**——Iter2 OC 更新把 non-meta 从 +2.2 打到 −5.6。全局 OC 覆盖损害了 G₃ 已有的 non-meta 能力。
3. **局部分支是否产生了优于最终 G 的 Skill？** **是，且显著**——LEAF2 (+8.18) 远优于 G₄ (+0.94)。
4. **瓶颈来自生成/选择/知识积累？** 初步指向**选择(全局晋升门控把更差的 G₄ 选为终点)**；知识积累方面"最优叶未传播到全局"。生成层面 TP 轴明显有效，问题不在"无有效候选"。

## G₃→G₄ 根因已定位 (离线文本比对, 0 API)
- G₄ 相对 G₃ **仅改 Option Comparison 一节** (811→1082c), 其余三节 (TP/HY/Final) 逐字节相同。
- 唯一新增规则: "Before deeper analysis, test each option's required hypothesis against the problem's givens; if any given violates a hypothesis … strike that option immediately …"
- 这条"先剔除违反假设选项"规则在 select(71题) 上通过门控 (delta_global +0.056), 但 test106 使 non-meta 从 +2.22 跌到 −5.56 → **select→test 反向** 的典型样例。

## select→test 迁移 (delta_global vs test106 Δ)
G₁ +4.69→+3.14 ✓ | G₃ +3.76→+5.66 ✓ | LEAF1 +7.04→+5.66 ✓ | LEAF2 +7.98→+8.18 ✓最好 | **G₄ +5.63→+0.94 ✗信号失效**。
除 G₄ 外 select 信号方向均可外推; G₄ 是唯一 select 看似正、test 实则近乎无效。

## 产物
- **论文档案 (主)**: `paper_results/livemath_skill_evolution/` — README(主表+结论+协议+诚实边界) + skills/(6原文) + results/(逐题)。可被 git 跟踪。
- 原始: `outputs/livemath_midL2_eval_20261209_103125/{G1,G3,LEAF1_TP_iter1,LEAF2_TP_iter2}/*_L2_results.json` + SUMMARY.json; 首轮作废证据 `*_INVALID_budgetbug`
- 脚本 `scripts/midL2_eval.sh` (uninstall/install per Skill + TOTAL_BUDGET=3000)
- Issue #197 (budget_guard 幂等 bug)

## 关联
- 论文档案 [[paper_results/livemath_skill_evolution/README.md]] (独立于 memory, 供写作)
- [[run-e-v3-recovery-20261208]] (Run E 收尾; G₄ 终点 L2 复用出处)
- 对照: SkillOpt P0d +7.23pp (strong), 历史 Original Run E +6.92pp

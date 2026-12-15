# Run F — 持久化 Skill Evolution Tree + 历史择优 (论文档案)

> 独立于 `memory/`。统一协议: test106 / select71, k=3, paired vs S₀, DeepSeek-V3.2。最后更新 2026-12-09。
> 设计: `docs/runF_design_20261209.md`; 用法: `docs/runF_usage_20261209.md`。

## 0. 一句话结论

从历史最优中间 Skill **LEAF2** 出发做两轮 Warm-start 进化，**12 个候选全部正向点估计但均未通过 CI>0 门控，无一全局晋升**；持久化 Evolution Tree 完整记录了全部候选血缘；统一 **select71 择优**确认 **Best Checkpoint = Last Global = LEAF2**（未用 test106 选择）。证明：在当前 CI 门控 + n=71 下，LEAF2 已是该搜索轨迹的稳定点，机制（树/Fork/回退/择优）已具备，收益受限于"边际候选效应量 < 统计分辨率"。

## 1. 基础与配置（冻结）

| 项 | 值 |
|---|---|
| 搜索实现 | Run E v2 commit **`cabf910`**（sha256 f3c49efb…），冻结于 `rl/train/verl1/skill_evolution/runf_lib/` |
| 进化起点 | **LEAF2 `0c05cbd8a8`**（v2 Iter2 TP 叶晋升；历史 test106 +8.18pp, CI +3.46） |
| 固定基线 | 原始 S₀ `68571cb2a6` |
| 轮次 / 并行 | 2 iter / n_parallel=2 / eval_k=3 / train_n=18 |
| 算子 | facet_edit（Failure-driven + Facet Tree + Global Inherit + paired_rescore + CI 门控）；**关闭** crossover/overlay/expand/strengthen/prune |
| 预算 | **无累计硬限**（研究记账）；并发 30（RPM 28 节流） |
| 证据复用 | s0_cache (k3/seed0, manifest 校验通过) 复用 |

## 2. 进化结果（两轮 12 候选）

| iter | facet | 候选（select vsL delta / CI） | 决定 |
|---|---|---|---|
| 1 | Option Comparison | +2.3/−4.2, +0.9/−5.2 | KEEP-PARENT |
| 1 | Theorem-Level Precision | −1.4/−7.5, +1.9/−3.8 | KEEP-PARENT |
| 1 | Hypotheses | +2.3/−5.6, 0.0/−5.6 | KEEP-PARENT |
| 2 | Option Comparison | +3.3/−3.8, +0.9/… | KEEP-PARENT |
| 2 | Theorem-Level Precision | **+5.6/−0.9**（最接近门控）, +2.3/… | KEEP-PARENT |
| 2 | Hypotheses | −2.8(pool拒), +0.9/… | KEEP-PARENT |

- **全部 KEEP-PARENT，0 全局晋升**；`best_val_delta = +0.000`（相对起点无改进过 CI）。
- 成本: **10,662 calls / 6.68h / 0 budget-exceeded**。

## 2.5 口径声明（历史成绩 vs 本次结果，严禁冒充）

| 数值 | 来源 | 口径 | 何时测量 | 是否本次 Run F 重新测试 |
|---|---|---|---|---|
| **LEAF2 +8.18 pp** | v2 历史搜索产出 | **test106** Δ vs S₀ | 2026-12-09 补评（`paper_results/livemath_skill_evolution/`） | ❌ **历史成绩**，非本次 |
| LEAF2 0.3192 | Run F 终局 select71 择优 | **select71** mean_pass | 2026-12-10（`outputs/runF/select_leaf2/`） | ✅ 本次重新测（选择集） |
| S₀ 0.2300 / 其余候选 | Run F 终局 select71 择优 | select71 mean_pass | 2026-12-10 | ✅ 本次 |

- **LEAF2 的 +8.18pp（test106）是历史补评结果，不是 Run F 重新测试所得**；Run F 只用 select71 做了择优，未重测 test106。论文引用时须注明 LEAF2 的 test106 结果早于 Run F 且不来自 Run F。
- Run F 本次的核心产出 = **Evolution Tree + 择优机制** + "两轮未突破 LEAF2" 的结论，以及 **select71 上的绝对排名**（本次新测）。二者口径不同，不可混用同一数字。
- Best Checkpoint=Last Global=LEAF2 的判定基于 **select71 绝对 pass**，与历史 test106 数字无选择关系。

## 3. 终局统一择优（select71，不用 test106）

候选集（≤6，覆盖不同 facet/历史）：S₀、LEAF2(起点=Last Global)、Iter2 OC `e736`、Iter2 TP `7ee6`、Iter2 HY `c68a`、Iter1 HY `2aeb`。

| 候选 | node | select mean_pass | 排序 |
|---|---|---|---|
| **LEAF2 (Last Global)** | n00021_0c05cbd8a8 | **0.3192** | **1 (Best)** |
| 2aeb (Iter1 HY) | n00037 | 0.2770 | 2 |
| e736 (Iter2 OC) | n00039 | 0.2723 | 3 |
| c68a (Iter2 HY) | n00044 | 0.2676 | 4 |
| 7ee6 (Iter2 TP) | n00041 | 0.2535 | 5 |
| S₀ | n00001_68571cb2a6 | 0.2300 | 6 |

- **Best Checkpoint = Last Global = LEAF2**（文本相同 → 复用 LEAF2 的 test106 结果 +8.18pp，不重测）。
- `test106_used: false`（协议遵守）。
- 注意：7ee6 的 select **vsL delta 最高（+5.6）但绝对 pass 仅 0.2535**——vsL 是相对其父，不反映绝对质量；统一 select71 择优正确识别出 LEAF2 才是绝对最优。

## 4. 持久化 Evolution Tree（核心交付物）

`outputs/runF_evolution_tree/`：
- `nodes/<node_id>.json`：不可变节点（skill_hash、生成父本 parent_id、extra 血缘、iter/facet/op、evidence[delta_global/delta_local/val_ci/ref_hash]、events、cumulative_calls）。
- `blobs/<hash>.md`：Skill 全文（按 hash 去重，但节点独立不丢历史）。
- `evolution_tree.jsonl`：append-only 事件流。
- `evolution_tree.mmd`：Mermaid 可视化。
- 本次 formal 分支 13 节点（1 fork 头 + 12 候选，n00032–n00044），全部父=LEAF2。
- 历史恢复: 另从 v2 保护备份重建 27 节点（S0+G 链+LEAF1/LEAF2+其余候选），`historic_l2_diagnostics.json` 仅诊断不进选择。

**已具备能力（V1–V7 验收全 PASS，真实运行验证）**：
- Fresh / **Fork from any node**（`--fork-from skill:0c05cbd8a8`）/ Resume
- **Rollback**（`rollback_to`，只增节点不覆盖历史）
- **历史择优**（select71，`runF_select.py`，平局优先 Last Global）
- 每候选评估即持久化（旁路 gate_trace 钩子，不阻塞搜索）

## 5. 成本核算（§9，如实）

- **本次新增 Run F 成本**: 10,662 calls（6.68h）。另诊断性 dry-run/smoke 约 870 calls（已作废，不计入正式）。
- **累计含历史**: LEAF2 来自 v2 历史搜索（v2 29,250 calls 的一部分）+ L2 补评 636 calls。**LEAF2 的 +8.18pp 不是零成本起点**——须在论文中报告为 Warm-start（累计成本含历史训练）。
- SkillOpt P0d +7.23pp（1,725 calls）为冻结强基线。

## 6. 论文结论（可直接引用）

1. **持久化 Evolution Tree 可行且有效**：以旁路记录方式零侵入接入现有 evolver，每个候选自动成为不可变节点，支持任意节点 Fork/回退/统一择优。
2. **从 LEAF2 出发两轮未再提升**：12 候选点估计多正（Iter2 TP +5.6 最接近），但 n=71 下 CI>0 门控无一放过——瓶颈是"候选边际效应量不足"，非"无有效候选"、非"机制缺失"。
3. **统一 select71 择优确认 LEAF2 为绝对最优**（0.3192 vs 其余 ≤0.277）；vsL delta 高的候选（7ee6）绝对质量并不高 → 支持"以绝对 pass 在合法选择集上择优"而非依赖相对 delta。
4. 所有历史节点保留，为后续从任意节点（含 Best Checkpoint）继续探索提供基础。

## 7. 产物索引

```
outputs/runF/formal_leaf2/run_20261209_153855/   gate_trace/archive/tree_iter1-2/best_skill_iter1-2/evolver_log/budget_ledger
outputs/runF/select_leaf2/select_results.json   终局 select71 择优结果 (test106_used=false)
outputs/runF_evolution_tree/                     持久化树 (nodes/blobs/jsonl/mmd)
rl/train/verl1/skill_evolution/evolution_tree.py  Run F 核心模块
rl/train/verl1/skill_evolution/run_f.py           Run F 入口
scripts/runF_restore_history.py                   历史恢复 (0 API)
scripts/runF_select.py                            终局择优
rl/train/verl1/skill_evolution/test_runF_acceptance.py  V1–V7 验收
```

---
name: runF-evolution-tree-20261209
description: Run F — 持久化 Evolution Tree + 从 LEAF2 Fork 两轮探索完成; 12 候选全部 KEEP-PARENT, Last Global=LEAF2; 树/回退/择优机制落地
metadata:
  type: project
---

# Run F — 持久化 Skill Evolution Tree + 历史择优 (2026-12-09)

用户裁决: 保留 Run E v2 进化能力, 建完整/持久化/任意节点可 Fork 与回退的 Evolution Tree; 论文优先不做全面重构; 解除预算硬限, 直接正式运行.

## 基础与实现
- 搜索实现 = Run E v2 commit **`cabf910`** (sha256 f3c49efb…), 冻结导出到 `rl/train/verl1/skill_evolution/runf_lib/` (含 tf_global_v2_math, skill_evolver_math, budget_guard, gate_trace, evolution_tree, skill_evolver_math_f)。盘上同类模块已漂移, 必须用 runf_lib 版。
- 新增 `evolution_tree.py` (旁路记录器, 不改搜索逻辑) + `run_f.py` (入口: Fork/Fresh/Resume) + `test_runF_acceptance.py` (V1–V7 全 PASS) + `scripts/runF_restore_history.py` + `scripts/runF_select.py`。
- 设计/用法: `docs/runF_design_20261209.md`, `docs/runF_usage_20261209.md`。分支 `runF-evolution-tree`。

## Evolution Tree 结构 (持久化, `outputs/runF_evolution_tree/`)
nodes/<node_id>.json (不可变: hash/生成父本/extra血缘/iter/facet/op/evidence/events/budget), blobs/(按hash去重), evolution_tree.jsonl(事件流), evolution_tree.mmd(Mermaid)。
- **生成父本 ≠ 评估参考 ≠ 当时全局 G** (v2 已证: Iter2 OC 父=987b≠全局G₃=d60b) — 树用生成父本作主边。
- 历史恢复: 从 v2 保护备份重建 S0+G₀~G₄+LEAF1/LEAF2+其余候选 (27 节点); 历史 test106 补评存 `historic_l2_diagnostics.json` (仅诊断, 不进选择)。parent_hash 对齐用 **raw md5 不 strip** (expand 候选带尾随空白, strip 会 hash 不符)。

## 正式 Run F (从 LEAF2 0c05cbd8a8 起, 两轮)
- 配置: iters=2, n_parallel=2, eval_k=3, train_n=18, global_inherit ON, paired_rescore ON, crossover/overlay OFF, max_calls=None (无累计硬限), TF_EVAL_WORKERS=30 (RPM 28 节流), s0_cache=v3 k3/seed0 (manifest 校验通过)。
- **成本: 10,662 calls / 6.7h / 0 exceeded** (需计入累计; 另 smoke 850 + dry ~16 已废)。
- 结果: **两轮 12 个 facet_edit 候选全部 KEEP-PARENT, 0 全局晋升**。`best val delta=+0.000` → **Last Global = 起点 LEAF2 (0c05cbd8a8, 3213c 未变)**。
- 各轴 select 点估计 (vsL delta / CI): Iter1 OC +2.3/−4.2, TP +1.9/−1.4, HY +2.3/−4.7; Iter2 OC +3.8/−2.3, **TP +5.6/−0.9 (最接近门控)**, HY +1.9/−4.2。**全部点估计≥0 但均未过 CI>0**。
- 树: 13 formal 节点 (1 fork 头 n00032 + 12 候选 n00033~n00044) 全部落盘, 父=LEAF2。

## 关键观察 (研究结论候选)
1. **从已优化 skill (LEAF2) 继续进化, 边际候选持续正点估计但 CI 门控 (n=71) 绝不放过** — 与 v3 在 G₄ 起点的模式一致。瓶颈更像"候选效应量 < 统计分辨率", 而非"无有效候选"。
2. 持久化树/Fork/回退/best 选择机制**已在真实运行中验证工作** (节点自动记录, 可 Fork LEAF2, 回退 V1–V7 测试通过)。
3. Last Global=LEAF2 说明: 现有 CI 门控下, LEAF2 已是该搜索轨迹的局部稳定点, 两轮未突破。

## 产物
- `outputs/runF/formal_leaf2/run_20261209_153855/` (gate_trace/best_skill_evolved/evolver_log/budget_ledger)
- `outputs/runF_evolution_tree/` (持久树)
- 终局 select: `outputs/runF/select_leaf2/select_results.json` — **Best Checkpoint = LEAF2 (0.3192) = Last Global; test106_used=false**。排序: LEAF2 0.3192 > 2aeb 0.2770 > e736 0.2723 > c68a 0.2676 > 7ee6 0.2535 > S0 0.2300。注意 7ee6 的 vsL +5.6 最高但绝对 pass 仅 0.2535 (vsL≠绝对质量)。
- 论文档案: `paper_results/runF_evolution_tree/README.md` (独立于 memory)

## 关联
- [[livemath-mid-skill-l2-trajectory-20261209]] (LEAF2 起源: v2 Iter2 TP 叶晋升, test106 +8.18)
- [[run-e-v3-recovery-20261208]] (Run E 收尾)
- Issue #197 (budget_guard 幂等 bug, Run F 已用 uninstall/install 规避)

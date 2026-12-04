# F0 Candidate Validity Gate (2026-12-01)

## 成果
F0 已实现并提交 (branch `f0-candidate-validity-gate`, commit 85d13c6)。

**问题**: overlay 算子 83-100% 产出 no-op (cand_hash==parent_hash, 文本完全相同), 因 donor 池枯竭组合结果回退为 comparator。18 个 no-op 浪费 ~7668 API calls, 且全部 bootstrap CI≤0 (未污染晋升, 但浪费搜索预算)。

**修复**: `candidate_validity_gate()` 前置过滤 (skill_evolver_math_e.py ~line 408), eval_paired 前零 API 检查:
- **V1 文本变化**: `md5(cand.strip())==md5(comparator.strip())` → INVALID_NOOP, 跳过 API
- **V2 历史重复**: `(cand_hash, comparator_hash)` 已见 → INVALID_DUP_CACHE (skip_v2=True 用于诊断复评)
- 集成: overlay 路径 (~3617), expand 路径 (~3871); facet_edit (3224/3228) + crossover (3376/3510) 已有 no-op 检查

**验证**:
- test_f0_gate.py: 8/8 passed
- 历史回放 (B/C/D): 17 no-op 全识别, 零误杀, 节省 ~7242 calls
- 不改变 CI门控/eval_k/donor准入, 仅前置过滤

## 设计决策
1. V2 区分三态: 完全相同(no-op) / 可复用缓存(dup) / 不同comparator合法重新竞争(valid)
2. `skip_v2=True` 允许诊断复评等合法重新评估 (F1 复评场景)
3. gate_trace 记录 INVALID_NOOP, 与 eval_trace 分离 (A/A 诊断数据独立)

## 研究定位
F0 是确定的工程修复 (零风险前置过滤), 非 Noise-Aware Skill Evolution 算法改动。
F1 (noise-aware evaluation) / F2 (exploration/promotion separation) / F3 (rescue-archive-overlay 协调) 待八候选复评结果决定。
用户约束: "F0 是可以确定的工程修复, 其他算法改动都应该以八候选复评和缓存审计结果为依据"。

## 集成回归验证 (2026-12-01, 零 API)
F0 集成后全量回归测试通过 (70/70):
- test_f0_gate: 8/8 ✅ (V1/V2/边界)
- test_bc_integration (gate_trace+budget_guard+checkpoint): 18/18 ✅
- test_budget_guard: 31/31 ✅
- test_global_inherit (跨轴继承): 13/13 ✅

**关键**: 模块整体 import 成功 = 全模块语法正确 (含 overlay ~3621 / expand ~3873 集成点)。
F0 不破坏 dynamic registry / global_inheritance / checkpoint / budget_guard。

## 待办
- [ ] 记录实际 API 节省 (下轮真实进化对比)
- [ ] 合并到 main (复评结果确认无副作用后)

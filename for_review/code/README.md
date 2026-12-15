# code/ — 最新源码（2026-12-15，已脱敏 API key）

> Run F 进化器基底，冻结于 commit `cabf910`（Run E v2）派生，新增持久化进化树接线。
> 所有 `.py` 已脱敏 `msk-*` 密钥（替换为 `msk-REDACTED-FOR-REVIEW`，运行需环境变量提供）。

## 阅读路线

### 核心进化器（按重要性）
1. **`runf_lib/skill_evolver_math_f.py`** — Run F 主 evolver。搜 `_run_facet_tree`（facet 树主循环）、`candidate_validity_gate`（F0 前置过滤）、B7/B8/B9（晋升语义修复）、算子块（facet_edit / overlay / crossover / expand）。含持久化树接线（EVT.record_* 钩子）。
2. **`runf_lib/tf_global_v2_math.py`** — 评测后端。搜 `eval_paired`（逐题配对，L522）、`eval_on`（对 S₀ cache，L454）。含双字段 reasoning 捕获（`reasoning_content`‖`reasoning`‖`reasoning_text`，Flash 修复）。
3. **`evolution_tree.py`**（顶层）/ **`runf_lib/evolution_tree.py`** — 持久化树核心。不可变节点 schema + append-only 事件流 + 原子写 + Fork/Resume/Rollback。
4. **`run_f.py`** — Run F 入口 CLI。模式：Fresh / Fork-from / Resume-run / Rollback-to / Unified Select。

### 支撑模块
5. `runf_lib/budget_guard.py` — HTTP 请求计数 + 墙钟监控，达上限安全停止（fcntl 先记账）。
6. `runf_lib/gate_trace.py` — 全算子 per_item_delta 落盘（双指标 + 血缘）。
7. `runf_lib/facet_library.py` — facet 定义库（OC/TP/HY/Meta 等轴）。
8. `runf_lib/skill_evolver_math.py` — Run E v2 evolver（非 E 版基底，对照用）。
9. `rescue_regression_guard.py` — 回归保护机制（新）。

### 测试
10. `test_runF_acceptance.py` — V1–V7 验收（Fresh/Fork/Resume/Rollback/Select/完整评估/预算异常）。

## 设计 vs 实现现状（审点 D）

| 机制 | 实现状态 | 证据 |
|---|---|---|
| Facet Tree | ✅ 核心算子，唯一产出过可晋升候选 | Run E/B |
| 持久化 Evolution Tree | ✅ V1–V7 验收 PASS | Run F |
| Fork/Resume/Rollback | ✅ 工程层验证 | Run F |
| Unified Select | ✅ Run F 用过一次 | select_results.json |
| Global Inherit | 🟡 无独立消融证据；启用后仍 0 全局累积 | 未验证 |
| Expand/Overlay/Crossover | 🟡 LiveMath 本周期 0 采纳（crossover 因 donor val_ci>0 在 n=71 封死） | gate_trace |
| Prune | 🔴 仅 E 版实现，Run F 基底（非 E 版）不存在 | 见 `skill_evolver_math_e.py`（未纳入本包） |
| Strengthen | 🟡 flag-gated，默认 OFF，从未在真实 Run 启用 | — |
| `select_exclude_train`/`probe_split` | 🔴 在 `--facet_tree` 下被忽略（已知缺陷） | — |
| B7–B11 晋升语义 | 🟡 helper 回归，主循环未验 | open/冻结 |
| 自动化验收套件 | 🟠 仅 V1–V7 工程层，算法层无 | — |

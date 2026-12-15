# Run F 设计与实施计划 — 持久化 Skill Evolution Tree + 历史择优回退 (2026-12-09)

> 目标（用户 §1）：保留 Run E v2 已证有效的进化能力，构建**完整、持久化、支持任意节点重启与历史择优回退**的 Skill Evolution Tree。论文交付优先，不追性能上限，不无限加机制。
> 原则（§12）：不是又一次全面重构；让每次进化成为可积累的研究资产。

## 0. 基础版本（冻结）
- 搜索实现复用 Run E v2：commit **`cabf910`**，文件 `rl/train/verl1/skill_evolution/skill_evolver_math_e.py`（sha256 `f3c49efb…`，与 `outputs/b11_repair_20261204/.../manifest.json` 一致）。**不用**盘上其它版本（e-corrected `7edd2b…`/v3 `306bae…` 均非 v2）。
- 分支 `runF-evolution-tree`；入口 `rl/train/verl1/skill_evolution/run_f.py` + `evolution_tree.py`（新增，不覆盖历史）。

## 1. 架构：旁路记录，不改搜索逻辑
v2 的 `_ArchiveNode` 无 node_id/lineage/evidence，节点创建分散十余处。**侵入改造=高风险重构（违反 §12）**。
方案：新增 `evolution_tree.py`，作为**侧信道记录器**：
- 从现成数据构造不可变节点：候选 skill 全文、`parent_hash`（生成父本）、`extra.delta_global`/`delta_local`、`val_ci`、facet、iter、op、evidence。
- 搜索逻辑零改动；在事件点调用 `EVT.record_*()`。
- **生成父本 ≠ 评估参考 ≠ 当时全局 G**（用户 §3 强调；已在 v2 gate_trace 证实：Iter2 OC 父=987b≠全局 G₃=d60b）。

## 2. Evolution Tree 节点 schema (`nodes/<node_id>.json`)
| 字段 | 说明 |
|---|---|
| node_id | `n<seq>_<skill_hash[:10]>` |
| skill_hash | md5(全文)[:12]；文本按 hash 去重存 `blobs/<hash>.md`（不丢节点） |
| parent_id | **实际生成父本**节点（主树关系） |
| extra_parent_ids | Global Inherit / 多父组合的附加血缘边 |
| run_id, branch_id, iteration, facet | |
| operator, config_hash, source_sha | 生成算子/配置/源码版本 |
| evidence | {delta_global, delta_local, val_ci, meta_ci, not_meta_ci, ref_hash(评估参考), per_item?} |
| events[] | GENERATED / EVALUATED / LEAF_UPDATED / GLOBAL_PROMOTED / REJECTED / INCOMPLETE |
| created_at, cumulative_calls | |

- 事件追加到 `evolution_tree.jsonl`（append-only）。节点文件原子写（tmp+os.replace）。
- DAG：主树用 parent_id；附加边记 extra_parent_ids。本阶段不实现图搜索。

## 3. 恢复 Run E v2 历史（0 API）
从 `outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/` 重建：
- 节点全集 = all_candidate_skills_from_gate_trace(25) + S₀ + 叶节点(tree_iter1) + G 链。
- 必含：S₀(68571)、G₁(987b)、G₃(d60b)、G₄(cbab)、LEAF1(89c7)、LEAF2(0c05)，及其他可恢复全文候选。
- 生成关系：parent_id ← gate_trace.parent_hash；晋升 ← v2_final_state.G_chain + g_lock_bug_impact_audit；叶状态 ← tree_iter1。缺失则标 `UNKNOWN`，**不臆造**。
- 历史 test106 补评（LEAF2 +8.18 等）作为**诊断记录单独存** (`historic_l2_diagnostics.json`)，不进自动选择。

## 4. 运行模式（CLI，`run_f.py`）
- **A. Fresh**: `--fresh --s0 <path>` 从 S₀ 新分支。
- **B. Fork**: `--fork-from NODE_ID` 以该节点全文为新 Current Skill，新 run_id/branch_id，挂到树；facet 状态按起点重建，不继承旧分数/门槛/缓存；原 S₀ 不变。
- **C. Resume**: `--resume-run RUN_ID` 恢复 iter/facet/batch、G/leaf 指针、archive 索引、已完成候选逐题评估、随机状态、config/source/model、预算账本。已完成有效评估不重跑。原子写/事务日志。不可完整恢复→**降级为 Fork/Warm Restart 并标注**，不冒充无损。

## 5. 历史最优与回退 (§6)
区分 Current / Last Global / Best Checkpoint / Evolution Tree。
- `--rollback-to NODE_ID`：保留全部历史，从该节点建新分支。
- `--rollback-to best`：best 只能用**合法选择集（select71）**评价确定，**不用 test106**。
- 本阶段：终局历史择优 + 手动回退；不自动触发回退。

## 6. 终局统一选择 (§7，冻结，先于启动)
候选集（≤6，优先）: ①S₀ ②本次起点 ③Last Global ④最近不同 Global Checkpoint ⑤最多 2 个合法 Local Checkpoint（跨 facet）。
用统一 select71/k=3/同模型重评，按**平均 Pass Rate** 选 Best Checkpoint；平局→优先 Last Global，再按固定节点顺序。记录 vs S₀/起点/Last Global 的 Δ + 题级 bootstrap CI。**不用 test106 排序**。终局重评属选择，非独立测试。

## 7. Run F 首轮冻结配置 (§8)
| 项 | 值 |
|---|---|
| Dataset | LiveMathBench, select71 / test106 |
| 固定基线 | 原始 S₀ (68571) |
| 进化起点 | **LEAF2 (0c05)** — 探索性 Warm-start（如实标注；历史 test106 非未接触确认集） |
| 模型 | DeepSeek-V3.2 |
| Iterations | 2 (跑完即止, 不默认第3轮) |
| n_parallel | 2 |
| eval_k | 3 |
| Facet | 沿用起点结构, 本轮 ≤4 活跃轴 |
| Global Inherit / Paired Rescore | ON / ON |
| 关闭算子 | Overlay, Crossover(xo_multiparent=0), Expand, Strengthen, Prune |
| 保留 | Failure-driven generation, Facet Tree 局部多分支, L/G 竞争 + 原 CI 晋升 |
| 证据复用 | 同一比较对象+样本满足复用条件→共享证据(降成本) |
| 历史节点保存 / Best Checkpoint | ON / ON |
| 预算硬上限 | **20,000 calls** (基础估 16 候选 × 16×2×2×71×3=13,632 + 终局 ~1,278 + 诊断/生成/测试/重试); 近上限在批边界安全停, 不自动扩容 |
| test106 隔离 | 候选生成/评价/终局选择不得读 test106 分数/逐题/失败信息 |

## 8. 成本与双输出 (§9)
- **Last Global Skill**（传统最终输出）vs **Best Checkpoint Skill**（历史择优）。不同则 test106 直接比（同批纳入 S₀ + LEAF2）；相同则复用不重测。
- 分别报告：新增进化成本；含历史训练的累计成本（LEAF2 历史搜索 + L2 补评 636 都要计入）。不得把 Warm Start 说成零成本。
- SkillOpt P0d +7.23pp 为冻结强基线，不重训。

## 9. 最小验收 (§10，0 API 先行)
V1 从 S₀ 建树 → V2 从 LEAF2 fork 且 S₀ 不变 → V3 中断恢复不重跑已完成候选 → V4 模拟新节点变差可回退 → V5 回退产生新分支不覆盖历史 → V6 终局选择不用 test106 且参考/评估身份一致 → V7 正式评估覆盖完整题集与有效 k、预算异常不毁已存成果。全 PASS 后方可真实运行；不追加无关 smoke。

## 10. 交付物 (§11)
独立 Run F 实现+冻结配置 / 持久化 Evolution Tree / 历史节点恢复记录 / Fork·Resume·Rollback 说明 / Mermaid 可视化 / LEAF2 两轮结果 / Last Global vs Best Checkpoint 对比 / 全部 Skill 全文+证据+血缘+预算 / 论文级算法描述与结论。产物存持久目录（`outputs/`、`paper_results/`），不依赖 /tmp。

## 11. 实施顺序
1. `evolution_tree.py`（schema+记录器+原子写+恢复）→ 2. `run_f.py`（模式/CLI/搜索接线，复用 v2 函数）→ 3. 历史恢复脚本（0 API）→ 4. 验收 V1–V7（mock，0 API）→ 5. 冻结配置真实运行（≤20k）→ 6. 终局选择+test106 对比 → 7. 论文交付。

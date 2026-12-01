# Codex 补丁 vs E-corrected 修复: 异同与优劣对比 (2026-12-01)

对比两份针对同一审计报告 (`docs/codex_review/livemath_evolver_audit_53a9945.md`, 基线 53a9945) 的修复:
- **Codex 补丁**: `docs/codex_review/livemath_evolver_implementation_53a9945.md` 描述的 `livemath_evolver_53a9945_p0.patch` (配套补丁文件未随仓库提供, 仅有 150 行说明)
- **E-corrected**: 本仓库 `e-corrected` 分支的 3 个 commit (F0 + A1 + A2/A5/A6/C16)

## 1. 范围对比

| 维度 | Codex 补丁 | E-corrected |
|------|-----------|-------------|
| 架构改动 | **大**: 新增 `livemath_comparison.py` 模块, ComparisonReport, 原子 `commit_best`, `last_committed_best.json` | **小**: 原地修复 5 个具体缺陷, 不新增模块 |
| 覆盖缺陷 | 全部 (A1-A6, B7-B11, C12-C16) | 5/16 (A1, A2, A5, A6, C16) + F0 |
| 核心竞争语义 (B7-B11) | **重构**: facet 批锁定 L+G 两参考, leaf/global 各择一, 单次原子提交 | **未动**: 待 Step 3 (下一步) |
| 预算中止/恢复 (C12-C13) | **部分**: 原子 `last_committed_best.json` (C12); checkpoint 标为"需第二补丁" (C13 未做) | **未动**: 待 Step 4 |
| 能力矩阵 (C14) | **修**: 从实际提交事件计算 PROMOTED | **未动**: 待 Step 4 |
| 回归测试 | 17 项离线 + E Mock 50 项 | 14 项回归 + bc 18 + F0 8 |

## 2. 共同修复 (两者都改的)

| 缺陷 | Codex 方案 | E-corrected 方案 | 哪个更好 |
|------|-----------|------------------|---------|
| **A1 (200% bug)** | `eval_paired` 双侧同题集分母, 候选绝对率来自双侧有效共同题集 | 分子改 `_valid_cand_pass` (与 deltas 同口径) | **等价**。两者都让 mean_pass 分子分母同口径。E-corrected 改动更小 (3 行), Codex 更彻底 (重写聚合逻辑)。 |
| **A2 (int/str qid)** | "补丁修复了该入口的数字 qid 双算" | `results.append((str(futs[fut]["id"]), ...))` | **等价**。都统一 qid 为 str。 |
| **C16 (Expand Meta 禁令)** | "移除选中 Meta 后的冲突禁令" | 删 "Do NOT address meta" 句, 保留 "Do NOT restate" | **等价**。都删除矛盾句。 |
| **A5 (小样本门)** | L1+终局最低覆盖 100%, 缺失保存 sensitive interval | L2 最低覆盖 max(2, 50%题集) → INCOMPLETE | **Codex 更严** (100% vs 50%), 但 E-corrected 符合用户约束"保留题级 bootstrap, 不改正式 CI 阈值"且不破坏现有运行。 |
| **A6 (subset ci_upper)** | "两路子集的上界由与下界相同的自助样本定义计算" | `_ci(ms, pct=2.5/97.5)`, subset_signal 补 ci_upper | **等价**。都补 97.5 分位。 |

## 3. Codex 独有 (E-corrected 未做的)

| 缺陷 | Codex 方案 | 评估 |
|------|-----------|------|
| **B7-B11 (竞争语义)** | **核心重构**: `livemath_comparison.py`, 锁定 L+G, `commit_comparison` 校验身份, 一批一赢家, `type_best_delta` 键增 `(target, reference_id, protocol_id)`, donor 同组内 CI 排序 | 这是审计的核心问题。Codex 的方案更系统 (新模块 + 身份校验 + 原子提交)。**但改动大、未在本仓库验证**, 且部分设计 (2C+2 评估次数) 可能超预算。E-corrected 计划在 Step 3 用更保守的方式修。 |
| **C12 (BudgetExceeded)** | `last_committed_best.json` 原子替换, main 读取最后已提交 Skill | 合理。E-corrected 待 Step 4。 |
| **C13 (checkpoint)** | **明确标为"需第二补丁"**, 给出伪代码 | Codex 也未做完, 只是给了接线方案。 |
| **C14 (能力矩阵)** | 从实际提交事件计算 PROMOTED | E-corrected 待 Step 4。 |
| **A3/A4 (API异常/缓存缺失)** | strict 模式: 两侧各需 k 有效 rollout, 不完整则标记, 不计 0 | Codex 的 strict 口径更彻底。E-corrected 保留现有 F04 (失败计 0 防乐观偏差) 设计, 待评估是否改。 |
| **新 manifest 校验** | S₀ 缓存要求新版 manifest, 核对完整题目/材料/评分源码 | E-corrected 未做 (超出"修实现错误"范围)。 |

## 4. E-corrected 独有 (Codex 未提的)

| 项 | 说明 |
|----|------|
| **F0 Candidate Validity Gate** | overlay/expand no-op 前置过滤 (审计 §8 回归: 两版调用评估器)。Codex 补丁有"身份相同 Overlay 零评估"但未提 expand no-op。 |
| **回归测试框架** | `test_e_corrected_regression.py` (14 场景, 可持续运行)。Codex 的 17 项测试在补丁内, 未随仓库提供。 |
| **八候选复评完整分析** | 8/8 结果 + 7 项用户要求分析 (0 PROMOTE/3 POTENTIAL/5 UNCONFIRMED)。Codex 未涉及。 |

## 5. 哪个更好?

**结论: 各有优劣, E-corrected 在"已修复部分"更可靠, Codex 在"未修复部分"方案更完整。**

### E-corrected 更好的地方
1. **改动小、可验证**: 5 个缺陷逐个修, 每个 commit 独立, 回归测试可复现 (14/0/1 + bc 18 + F0 8 全过)。Codex 补丁未随仓库提供, 无法直接验证。
2. **遵守用户约束**: 不改 CI 阈值、不改搜索宽度、不改数据划分、不新增算法机制。Codex 的 strict 100% 覆盖门和 2C+2 评估次数可能超出约束。
3. **保留历史**: F0 基础上增量修, 所有历史代码/实验产物保留。Codex 重构可能影响历史 trace 兼容。
4. **F0 Gate**: Codex 未覆盖 expand no-op。

### Codex 更好的地方
1. **核心竞争语义 (B7-B11)**: 这是审计最重要的问题, Codex 用新模块 + 身份校验 + 原子提交系统解决, E-corrected 尚未动 (待 Step 3)。
2. **原子提交 (C12)**: `last_committed_best.json` 是合理的中止恢复方案。
3. **strict 口径 (A3/A4)**: 对 API 异常和缓存缺失的处理更彻底 (标记不完整而非计 0)。
4. **能力矩阵 (C14)**: 从实际提交事件计算, 比 E-corrected 待修更明确。

### 建议
- **已修的 5 个 (A1/A2/A5/A6/C16)**: 用 E-corrected 版本 (已验证、改动小、符合约束)。
- **待修的 11 个 (B7-B11, C12-C14, A3-A4)**: 参考 Codex 的方案设计, 但用 E-corrected 的增量修复方式实现 (小改动 + 回归测试 + 不超约束)。特别是 B7-B11 竞争语义, 可借鉴 Codex 的"锁定 L+G + 身份校验 + 一批一赢家"思想, 但不新建 `livemath_comparison.py` 模块, 而在现有 `_run_facet_tree` 内修。
- **checkpoint (C13)**: Codex 自己也标为"需第二补丁", 不急于本阶段。

## 6. 本阶段交付 (已推送 GitHub)

`e-corrected` 分支 3 个 commit:
1. `85d13c6` feat(F0): Candidate Validity Gate
2. `32ca8bf` fix(A1): 配对通过率分子分母同口径 + 回归基线
3. `d66ee2a` fix(A2/A5/A6/C16): qid规范化+小样本覆盖门+subset ci_upper+Expand矛盾禁令

未含敏感信息 (API key 等已在 .gitignore)。剩余 11 缺陷按 Step 3-7 推进。

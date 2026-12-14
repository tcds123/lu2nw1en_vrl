# 周末报告 · 阶段三：算法可靠性离线检查 (2026-12-14, 0 API)

> 离线检查 Flash failure-evo 的 Evolution Tree 与 v2 搜索工程层。不启动真实 API，不覆盖运行中实验代码。

## 1. 逐项检查结果

| # | 检查项 | 结果 | 证据 |
|---|---|---|---|
| 1 | 节点/父子关系/候选内容完整 | ✅ PASS | 7 节点父子完整；4 个 blob 存全部 skill 全文 |
| 2 | 任意历史节点可 Fork/Resume/Rollback | ✅ PASS | `resolve(n00004/5/6)` 正常；`--fork-from NODE_ID` 支持；rollback_to 只读测试通过 |
| 3 | 全局最优 Skill 始终可恢复 | ✅ PASS | `best_checkpoint(全0)` → n00001 根；best_skill_evolved.md == S₀ |
| 4 | KEEP-PARENT 真正保留原 skill | ✅ PASS | best_skill_evolved.md 与 S₀ 逐字节相同 (1017c) |
| 5 | 不同分支不使用错误历史评分比较 | ⚠️ **部分问题** | facet_edit 候选 paired_ref 均=68571cb2a6 (一致)；**但 expand 候选 paired_parent_hash=None**（见 §2） |
| 6 | 预算中止后正确恢复 | ⚠️ **弱** | 树有 GENERATED/EVALUATED 可作恢复依据；但 budget_ledger 本次未更新 (hook 未生效)，恢复点需依赖树而非 ledger |
| 7 | 独立 manifest/ledger/最终结果 | ✅ PASS | s0_cache.json(含_manifest)/gate_trace.jsonl/budget_ledger.json/tree_iter1.json/best_skill_evolved.md 全存在 |
| 8 | 评估失败不错误触发晋升 | ✅ PASS | 3 个 gate_decision 全 EVALUATED，0 PROMOTE |

## 2. 发现的工程问题（不影响本次结果，但需记录）

### 2.1 expand 候选 gate_trace 缺 reference 字段
- **现象**：`facet=expand:Meta-Option Strengthening Test` 行的 `extra.paired_parent_hash=None`、`incumbent_locked_hash=None`。
- **影响**：本次因 delta=0 未晋升，无实际危害；但**若 expand 候选要晋升**，缺 reference 会违反"正式晋升必须校验完整证据身份"。
- **根因推测**：expand 算子的 gate_trace.record 调用未传 paired_parent_hash/incumbent（与 facet_edit 分支不同）。
- **建议**：expand 晋升点需补 reference 字段（属 B7-B11 范畴的工程修复，不擅自改运行代码）。

### 2.2 budget_guard ledger 未记录
- **现象**：budget_ledger.json n_requests=0（未随实际 92 次请求更新）；budget_snapshot 事件才记录了 n_requests=92。
- **根因**：run_one 走 `chat_target_message` 路径，可能绕过挂在 `_post_chat_completion` 上的 budget hook；或 hook 装在非实际调用点。
- **影响**：max_calls=None 下无碍；但**有硬限时预算记账会失真**。
- **建议**：核实 hook 安装点与实际 HTTP 调用路径一致。

### 2.3 三个重复 fresh 根头
- 树有 n00002/n00003/n00004 三个 fresh 分支头（都是 S₀ hash），系先前多次 fresh 尝试遗留。当前实验用 n00004。**不影响正确性**，但树略冗余。

## 3. B7-B11 修复验收状态（依用户约束）

- **运行实验隔离性**：Flash failure-evo 用 `runf_lib/` 冻结的 v2 (cabf910, f 版)，**与 B7-B11 的 e 版 (skill_evolver_math_e.py) 完全无关**。afb16d8 等修复 commit 属另一分支历史，当前分支 `evolver-v2-evidence-anchored` 未将其作正式实验版本。
- **验收门状态（据 b7_b11_design_freeze_20261201.md + 用户 12-14 指令）**：A 门未通过 / B 门暂缓 / C 门待独立验收；36 项验收合同目标 36/36 未达成。
- **结论**：在本周末约束下，**不宣称 B7-B11 正式修复完成**，不改运行中实验代码。上述 §2.1/§2.2 属需在隔离 worktree 修复的独立事项，本次仅记录不实施。

## 4. 阶段三小结
v2 搜索工程层（树/Fork/Resume/Rollback/择优/晋升门控）在本次 Flash 运行中**核心功能正确**：KEEP-PARENT 真正保留原 skill、评估失败不误晋升、reference 对 facet_edit 一致、全部产物完整。**3 个待修工程点**（expand reference 缺失 / ledger 记账 / 重复根头）已记录，均不影响本次"全候选 delta=0"的结论有效性。

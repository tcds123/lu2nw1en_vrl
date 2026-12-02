# B7–B11 正式修复启动现场 (2026-12-01)

## 现场恢复结果 (Step 0)

- 分支 `e-corrected` @ `e64aabd`; 无运行中的 evolver/API 进程.
- 主树未提交改动: **经逐文件 hunk 比对, 与已归档 `b7_b11_paused_attempt_20261201.patch` 内容完全相同**
  (evolver 部分同 hunk 头; full diff 另含 docs/memory/CLAUDE.md 文档改动). 已额外归档:
  `docs/codex_review/archived_uncommitted_20261201/main_tree_e64aabd_uncommitted.diff` (839 行).
  主树保持原样, 未 reset/stash/覆盖; 未带入正式修复.
- 未记录在案工作树 `.claude/worktrees/agent-ae84581b031d2413d`: base `271f1bd` (**早于 e64aabd**),
  未提交 diff 915 行 (paired_rescore/EFL 移植, 非本轮修复内容). 已归档到
  `docs/codex_review/archived_uncommitted_20261201/agent_ae84581b_*` + 其 memory 文件. 用户裁定: 只读保留不动.
- 过时工作树 `.claude/worktrees/b11-impl` (detached e64aabd, 干净): 保留, 不作开发起点.

## 正式修复工作树

- 路径: `.claude/worktrees/b11-impl-v2`
- 分支: `b11-impl-v2`, base `e64aabd` (含 85d13c6/32ca8bf/d66ee2a/687bbae/8998632/eece58e 已验收修复 + 设计冻结文档).

## Step 1 进展: 真实入口夹具

`rl/train/verl1/skill_evolution/_test_facet_tree_real_loop.py` (WIP, 未提交):
- 真实调用 `_run_facet_tree`, 仅 mock `chat_target` (LLM, 按 prompt 中轴名返回段正文) 与 `run_one`
  (按 skill md5 查 pass 表). eval_on/eval_paired/bootstrap/guard/晋升决策全部真实执行.
- 已证明可走通: facet_edit 评估 → PROMOTE → TREE-BEST (零 API, 真实代码路径).
- pass 表由"reference 读数 → 候选读数"派生, 叶 reference 按本 iter 起始叶状态、全局按本 iter 起始 G.

## 夹具开发中发现 (可能是真实代码问题, 待确认)

1. `facet_edit_guard` 仅在段**长度变化**时对非目标段做 md5 检查; 等长的"仅目标段"替换直接放行
   — 这使等长替换可能洗入非目标段而且免于检查 (需判定是否为审计遗漏).
2. 若 patcher 原地替换恰好改掉目标段末尾的换行, `## Next` 头会粘进本段, decompose 丢段;
   真实数据中是否会发生需核查 (`facet_edit_guard` 对长度不变的情况不做段边界检查).

## 待裁决 (会改变算法语义, 不擅自采用)

设计文档 §11 的 Q1–Q7 只有推荐方案, 未找到最终裁决记录. 其中:
- Q1 双评估触发 (推荐 a: 无条件双评估)
- Q2 non-paired s0_cache 跨 iter 固定性 (实现前需源码核查)
- Q5 涌现新叶 L==G 复用

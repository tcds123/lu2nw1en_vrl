---
name: glm-evolver-v2-impl-20261208
description: GLM Evolver v2 最小实现完成 (M1-M4, OFF-default) + Mock V1-V5 全过, 0 API, 独立分支 evolver-v2-evidence-anchored
metadata:
  type: project
---

# GLM Evolver v2 实现 + Mock (2026-12-08, 0 API)

承接 [[glm-evolver-v2-design-20261208]] (设计) / Issue #191 (根因)。用户授权 "独立分支实现及 Mock 验证"。
分支 `evolver-v2-evidence-anchored` (从 e-corrected)。**全部开关默认 OFF = 现行行为逐字不变** (in-flight Pro 不受影响)。

## 实现 (M1-M4)
- **M1 蒸馏去偏** `distill_experiences(..., v2=False)`: v2 用 `GROUP_ADVANTAGE_TEMPLATE_V2` (删 REJECT/domain 偏置, 加 **Anchor** 必填 + **Scope** 字段 + "Observed Failure Signals" 证据段), 传入每题真实 `rewriter_fail_reason`。
- **M2 合并去泛化偏置** `merge_experiences(..., v2=False)`: v2 用 `CROSS_PROBLEM_MERGE_TEMPLATE_V2` (按 trigger 聚类, 同 trigger+同失败模式才合并, 保留互异失败模式具体配方; 删 "**Reject** problem-specific")。
- **M3 增量补丁** `compose_global_skill(..., v2=False, current_skill=None)`: v2 对 `_committed_S` (已接受 skill, accept 后累积上移, 被拒轮不回退) 做带锚点最小补丁, 而非每轮从 S₀ 全量重写 (对照 SkillOpt 累积式)。
- **M4 子观测** `eval_net` 返回新增 `format_arbitrage_net / algo_net / fa_regress / al_regress` (按 fail_reason 形态切 stdout-mismatch vs 其它); **net/rescue/regression 判据不变**, 仅诊断"经验在格式套利还是修算法"。
- 新 flag `--evolver_v2` (default 0)。import 行加两个 `_V2` 模板。

## 验证 (0 API)
`test_evolver_v2.py` Mock (llm 全 stub): **V1-V5 ALL PASS**
- V1 M1: v2 含 Anchor+真实 fail_reason, 无 REJECT; OFF 无 v2 证据段。
- V2 M2: v2 按 trigger+保留具体性, 删 Reject problem-specific; OFF 仍 V1。
- V3 M3: v2 用 current_skill 作补丁基点, 空回退 s0; OFF 仍 S₀ 重写。
- V4 M4: net=-1 判据不变, fa_regress=1/al_regress=1/rescue=1 子观测正确。
- V5 OFF 不变性: 旧 4-arg 调用兼容, 默认走 V1。
回归无破坏: 190_recovery / bc_integration(18) / budget_guard(31) / f0_gate(8) / global_inherit(13) 全过;
e_corrected(27, 仅 cwd 相对路径问题, 非本次改动)。

## 未做 / 下一步
- **未跑 L1 离线回放 / L2 小规模 / L3 跨模型** — 需 API 预算 (用户批准)。L1 可用现有 GLM fail_pool 离线验证 "池不落固定点"。
- 未合并回 e-corrected (独立分支待评审)。冻结 GLM 结果未动, Test 未用作反馈。
- Pro 进程 PID 10556 (launcher 23h+)/115612 (SkillOpt Test) 未受影响。

## 关联
- 设计 [[glm-evolver-v2-design-20261208]]; Issue #191; 下一步验证面板 docs/evolver_v2_design_20261208.md §L0-L3

## #195 补丁 (2026-12-08): v2 证据源修复 (A1 主因闭环)
离线取证 (子 agent, 0 API) 发现: v2 的 M1 转发的是 `rewriter_fail_reason`, 而真实变体该字段恒 `None`
(rollout_group 只在 rewriter 侧问题填), 故 v2 的 "Observed Failure Signals" 恒为 "(none)" — 模板在空证据上运行。
修复 (OFF-default 不变):
- `rollout_group` variant dict 新增 `test_fail_reason` = run_one 的 `fail_reason` (got/want/运行错);
- `distill_experiences(v2=True)` 优先取 `test_fail_reason` 作 evidence/anchor, 缺才回退 rewriter 字段; v1 路径不动。
验证: test_evolver_v2 V1-V5 ALL PASS; test_190 R1-R3 PASS; 直测确认 v2 prompt 含 got/want 且 v1 无泄漏。
见 docs/evolver_v2_design_20261208.md A1/M1a。

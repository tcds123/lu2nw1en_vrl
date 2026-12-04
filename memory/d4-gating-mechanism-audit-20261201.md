# D4 门控机制现状审计 (#30, 0 API 代码审查) — 2026-12-01

**对象**: 生产 Evolver `rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py` (+ `skill_evolver_aime_v2.py` 对照)。
**问题**: 五机制 (paired rescore / adaptive resampling / success preservation / subgroup / conditional experience)
哪些**已实现**, 哪些**真正作用于门控**?

## 机制现状表

| 机制 | 代码位置 | 实现? | 作用于门控? | 性质 |
|---|---|---|---|---|
| Paired rescore | `mcnemar_paired` L809-824; `eval_retention` L827; `eval_independent` L925 | ✅ | ❌ 仅 test 报告阶段 | 诊断指标 |
| Adaptive resampling | — | ❌ | — | `infra_retries=1` 只重试 `agent_ok=False`, 不重采样合法失败 |
| Success preservation | `eval_retention` L827 (在 S₀-pass 上重跑候选) | ✅ | ❌ 注释明写"纯诊断, 不进 gate / 不改 routed / 不改 verdict" | 诊断 |
| Subgroup evaluation | `pass_rate` 内部按单测比例 (0/0.33/0.5/0.67/1), `hard` 阈值 =1.0 | 部分 | 只经 hard 聚合, 无按难度/题型的子集门控 | — |
| Conditional experience | `experience_pool` 全局串接 (merge→compose) | ❌ | — | 无条件注入 |

## 门控实际逻辑 (唯一的晋升判据)

```python
# L1133-1143 每 iter 一次
new_pass, new_delta, _, _ = eval_on_routed(val_items, S_new, s0_cache_val, stage="tf_val")
accepted = new_delta >= best_val_delta        # 单次评测, 单点比较, 无重采样/无 CI
```

- `eval_on_routed`: 每题 1 次候选生成 (temp 0), `keep_better(hard 优先, tie 偏候选)`; delta = 纯 rescue。
- `best` 是**历史最大值**: delta 相同即 ACCEPT (平局接受, 含降级风险极小但存在)。
- 无任何显著性判据 (McNemar/CI) 进入门控 ⟹ 门控本质是"单样本噪声上的贪心"。

## 已知缺陷 (与 D1′/D2′ 联动)

1. **infra 污染门控分母**: `eval_on_routed` 不查 `agent_ok`; `pass_rate=-3.0` 题 S₀ 侧恒输 (Issue #135/#145)。
2. **门控不保留成功**: routed 使 regression 结构性为 0, 但候选真实回归只在 test 阶段的 retention 里才被看到,
   **从不阻止晋升** ⟹ "routed 分上升 + 真实回归"可以同时发生 (D1′ 49 道回归的机制解释之一)。
3. **无重采样**: `keep_better` 在单次 temp-0 样本上取 tie 偏候选, 与 D1′ "同 skill 两臂结果 20 道翻转" 不一致的证据水平。

## 结论 (对 #30 的输入)

- 五机制中**只有 paired rescore 与 success preservation 有代码, 且都是事后诊断**, 无一对门控生效;
- adaptive resampling / conditional experience 完全缺失; subgroup 只有单测粒度, 无题型粒度；
- ⟹ D4 的改动面不是"升级现有门控", 而是"给门控加证据层" — 需预注册预算规则, 本轮只出设计不实施。

## 待定 (需用户确认)

- 重采样触发条件 (例如: 候选 delta 与 best 的差 < 1 题 / 仅对 delta 变化题) 与上限 (每 iter 每题 ≤2 次?);
- success preservation 是否作为**阻塞条件**进入门控 (regress 超阈值则拒收) vs 仅加权;
- 子集约束 (GLM skill 领域内 9 道 interface 失败 vs val 全部);
- 评测只在 Train/Val 上选择, test 只做最终报告 (不变)。

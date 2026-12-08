# GLM net_gate Evolver 最终结果 — 3 iter 全 KEEP PREV, 冻结 = S₀ (2026-12-07)

## 口径
- 模型 glm-5.2 thinking-off + 16384 + 流式 (#182), split boltonsplit (train785/val394)。
- 命令: `xmodel_evolver_glm_launch.py --train-n 70 --iters 3 --g 4 --rpm 10 --burst 2 --net_gate 1 --covering 1 --skip_test 1`。
- S₀ = `skillopt/envs/appsplus/skills/initial.md` (1796 chars)。
- 失败池: GLM 真实失败池 326/785 (agent_ok & pass>=0 & hard0, infra=0)。
- PID 64337, run `outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501/`。

## 三轮逐题结果 (net_val_iter{1,2,3}.jsonl, 各 394 行)
| iter | 候选 chars | s0_infra | both_fail | neither | rescue | regress | valid | net | verdict |
|------|-----------|----------|-----------|---------|--------|---------|-------|-----|---------|
| 1 | 2213 (+417) | 57 | 97 | 167 | 33 | 40 | 337 | −7 | KEEP PREV |
| 2 | 2827 (+1031) | 57 | 92 | 168 | 38 | 39 | 337 | −1 | KEEP PREV |
| 3 | 2188 (+392) | 57 | 96 | 173 | 34 | 34 | 337 | 0 | KEEP PREV |

- net 单调 −7 → −1 → 0, 候选逐轮向 S₀ 收敛 (iter3 delta 仅 +392), 但始终 ≤ 0 未过净正门。
- iter3 net=0 = best, 因候选 (2188) 不比 best (1796) 短 → tie-break 不触发, KEEP PREV。

## 最终冻结
- `best_skill: 1796 chars (S₀=1796, delta=+0)` → `tf_global_skill.md` (1810B) = **S₀ 原样**。
- `net_val_best.jsonl` 0B (best=S₀ 无差异, rescue=0 regress=0)。

## 结论
- **有效负结论**: GLM evolver 3 轮均未找到优于初始 scaffold 的 skill; net_gate 正确拒绝全部净非正候选。
- 三方法对比里 **GLM-Evolver 数值上等价 GLM-S₀** (同 skill), 待 #58 在 Val394 + 正式 Test 上统一口径比较。
- 对比 Pro 线 (非流式长思考, Iter2 val eval 中) 是否出现正 net。

## 产物清单 (run_20261207_012501/)
- skill_iter{1,2,3}.md (2217/2841/2188B), experience_iter{1,2,3}.md, net_val_iter{1,2,3}.jsonl (83KB each)
- tf_global_skill.md (1810B = 冻结), s0_cache_val_d5.json, s0_cache_test_d5.json

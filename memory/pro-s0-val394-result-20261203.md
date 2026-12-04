# Pro S₀ Val394 评测结果 (2026-12-03)

## 结论

Pro (deepseek-v4-pro) S₀ 定稿 (含 train785):
- **Train785: 有效 777, pass 593, pass_rate = 0.7632**; infra 8 (2208/2967/3798/3997/4497/6973/7277/761) undeterminable。
- **Val394: 有效 390/394 (99.0%), pass 288, pass_rate = 0.7385**; infra 4 (4001/4232/5445/7218) 两轮 reprobe 未恢复, undeterminable。

infra 均**不进分母、不进训练失败池**。

## 数据

- run_dir: `outputs/rq3/p0_xmodel_deepseek_v4_pro/run_val_20261203_092301`
- 模型: deepseek-v4-pro, temperature 0.0, thinking off, max_tokens 16384
- 协议: `appsplus_eval_v2.evaluate_v2`, stdin→3×majority, function-call→single; production 原始 test_code (truncate=False, starter_code="")
- evaluator sha / oracle sha: `6c6e5744...` / `6f738b24...` (oracle #169 修复后 pin)
- S₀ skill sha: `40c8886c...` (`skillopt/envs/appsplus/skills/initial.md`)

| 阶段 | n | pass | rate | infra |
|------|---|------|------|-------|
| 首轮 394 | 386 | 288 | 0.7461 | 8 |
| reprobe#1 (3 恢复) | 389 | 288 | 0.7404 | 5 |
| reprobe#2 (再 1 恢复) | **390** | **288** | **0.7385** | 4 |

- 共 4 道 infra 恢复 (4286/6825/7146/4970) 均判为真实失败 (stdout mismatch, hard0), 非通过 → 分子 288 不变; 分母 386→390。
- 定稿累计 390 调用 / 919,599 tok (依赖既有 386 复用, 仅补测 infra 不重生成)。
- lifecycle: done=394, submitted=394, exit=0; 全程 0 pause; 自适应断路器仅 reprobe#1 触发 1 次并自动恢复 (窗内 infra 5/8)。
- 与旧 Val100 基线口径一致 (旧 65/99 PASS)。

## 关键机制验证 (自适应调度器)

- 软预算: ledger 跨过 cap 1296 (到 ~1522) 仅 `[budget-warn]` 一次, **不阻断**, 符合新策略。
- 断路器: reprobe#1 末段 5/8 infra → 断开降并发 + 冷却 30s, 自发半开恢复, 未重启 runner。
- `--reprobe-infra`: 只重测 infra 题 (作废空 response 快速失败型), 386 有效复用不重生成, 单调缓解丢题。

## 关联

- 启动记录: [[xmodel-phaseA-s0-launch-20261202]]
- 预算策略: [[api-scheduling-budget-policy-20261203]]
- Issue #169 (oracle 空期望修复): `docs/phase2_issues_202611.md`
- 下一步: Pro SkillOpt (基于本次 Val 真实失败集) → Evolver; GLM 协议分歧待决 (见 #168 follow-up)

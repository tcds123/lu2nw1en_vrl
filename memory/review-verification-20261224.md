---
name: review-verification-20261224
description: 进展汇报复核四要点(R父本/诊断来源/Val53 Meta/Test106表现)+截断统计+跨模型完成情况
metadata:
  type: project
---

# 进展汇报(2026-12-24)复核验证

复核 `docs/进展汇报_2026-12-24.md` 的四个关键声明，用原始数据逐条核实。R test106 终评进行中(86/106 @ 复核时)。

## ① R 的真实父本 = SkillOpt 赢家 P (已确认)

- **P** = `outputs/flash_thinking_study_20261216/stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md` (9039B, sha256 `b6e74a10…`, Val53 hard=0.4528, test106=0.5252)
- **R** = `outputs/flash_thinking_study_20261216/evolve_v2/candidate_anti_override.md` (12692B, sha256 `958fa75f…`)
- **核实**: R 前 20 行与 P 完全一致(`diff` 无输出), R 末尾新增两个可独立开关模块(line 77 `ANTI-OVERCONFIDENT-OVERRIDE`, line 88 `TRUNCATION-ANSWER-FALLBACK`)。R 确为 P 的扩展。
- **口径澄清**: memory `evolve-v2-anti-override` 同时记录了两个 P:
  - SkillOpt 赢家 P = `b6e74a10`(9039B) — **R 的父本, Val53/test106 对照基线**
  - Flash Evolver 父本 P = `a650639fd7`(1823B) — Flash Evolver v2 的全局赢家(独立实验, 非R父本)
  - 两者不同, 不可混淆。R 是"从 SkillOpt 赢家继续演化", 不是"从 Flash Evolver 赢家继续"。

## ② 诊断数据来源 = 12 配置 samples.jsonl (已确认)

- 诊断脚本 `scripts/flash_study/review_fix_diagnostics.py` 读 `outputs/flash_thinking_study_20261216/{unified_eval,unified_eval_off}/{arm}_32768.jsonl[.samples.jsonl]`
- 12 配置各 318 sample 行, 含逐样本 `finish_reason`。S0@16K samples=318 行。
- 从 samples 重建截断(任一样本 finish_reason==length 即截断题), 修正题级 last-sample 覆盖 bug。

## ③ Val53 Meta 构成 = 0/53 Meta (已确认)

- `meta_set.json` 含 46 qid; Val53 题集与之交集 = **0**。Val53 全部为普通题。
- 故 R 在 Val53 的 +0.1006 显著增益**不依赖 Meta 策略**, 纯来自普通题决策改进。这支持"anti-override 减少过度分析、更快决策"的机理, 但**不直接证明 Meta 题效果**(需 test106)。

## ④ Test106 最终表现 (R 86/106 @ 复核时, 模式稳定)

| 子集 | n | P(SkillOpt) | R(anti-override) | Δ | int P | int R |
|---|---|---|---|---|---|---|
| ALL | 86 | 0.5581 | 0.5930 | **+0.0349** | 62 | 60 |
| Meta | 36 | 0.5463 | 0.6944 | **+0.1481** | 29 | 29 |
| Normal | 50 | 0.5667 | 0.5200 | **-0.0467** | 33 | 31 |

- ALL Δ=+0.0349 CI[-0.023,+0.097] 跨零(86 题样本不足)
- Meta 强正(+0.148, anti-override 生效), Normal 轻微回退(-0.047, 模块在普通题上略过保守)
- 投影: 若 106 题延续 common Δ≈+0.035 → R≈0.560 > P=0.525, **可达"持平或超过 SkillOpt"目标**, 但 Normal 回退需关注
- **待完成 106 题终评后定论** (monitor be1j8ktm8 / 已重挂)

## 截断统计复核 (从 samples 重建, 已修正 bug)

| 配置 | 截断题 | 题级截断率 | 样本截断 | 样本级 | 题级bool(bug) | 差值 |
|---|---|---|---|---|---|---|
| SkillOpt P @32K | 38 | 0.358 | 56/318 | 0.176 | — | — |
| R @32K (86题) | 23 | 0.240 | 30/276 | 0.109 | 7/87 | **bug差=12** |
| S0 @16K (bug验证) | 71 | 0.670 | — | — | 45/106 | bug差=26 |

- **截断 bug 再次验证**: R 题级 truncated bool=7 vs 重建 any-trunc=19, 差 12 题(末次覆盖 bug)
- **R 截断率明显低于 P**: 题级 0.240 vs 0.358, 样本级 0.109 vs 0.176 — truncation-fallback 模块使模型更快决策、减少截断
- **截断分层**: 截断题 R 退步 Δ=-0.105, 但非截断题 R 显著进步 Δ=+0.078 — **R 增益主要来自非截断题决策改进, 而非截断题救援**

## 跨模型完成情况（2026-12-24 20:06 更新）

| 模型 | S₀ | SkillOpt | Evolver | 状态 |
|---|---|---|---|---|
| V3.2 (数学线) | ✓ 0.368 | ✓ +7.23pp | ✓ Run E +6.92pp | 五 run 完成 |
| Flash | ✓ | ✓ 0.5252(P) | ✓ 0.4654 | 12 配置审计完成 |
| **Pro** | ✓ 0.2987 | ✓ 0.5283 | 🔄 补跑中(Iter1) | **缺 Evolver 臂** |
| **GLM** | ❌ 0.0(105/106 API失败) | ❌ 崩溃 | ❌ 崩溃 | **三臂全缺** |

- **Pro Evolver**: PID 91404, 500+ reqs, 已进 Iter 1/2 facet 评估(Pro API 极慢, 预计 6-12h), 产物在 `rl/train/verl1/skill_evolution/outputs/...`(相对路径陷阱, 见 phase2_issues)
- **GLM 三臂全缺**:
  - S₀: 106/106 完成但 mean=0.0, 105/106 `RuntimeError: Qwen chat call failed after 3 retries`。仅首请求(11:14:57)成功, 之后 GLM API 限流/宕机。gold 空是 infra_fail 副作用(非独立 bug)。
  - SkillOpt: `ImportError: cannot import name 'install_stream_patch' from 'qwen_stream_patch'` 瞬时崩溃。
  - Evolver: 同模式瞬时崩溃。
  - 编排器误标 glm_done=true + Phase 3/4 完成, crossmodel_report.md 基于错误数据生成, **不可用**。
- **编排器系统性问题**: 3c/3d(Pro)、3c/3d(GLM) 全是 2 秒瞬时崩溃, 编排器无异常检测, 误标完成。state.json phase=DONE 但实际 GLM 全缺 + Pro 缺 Evolver。
- **GLM 重跑前置**: 修 `install_stream_patch` 导入 + 等 GLM API 恢复 + 加 fail-fast(1 题冒烟)

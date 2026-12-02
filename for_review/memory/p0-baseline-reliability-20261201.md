---
name: p0-baseline-reliability-20261201
description: P0-1~P0-4 基线可靠性复核 (Flash 完整性 / 统一评测修复 / 数据扩容 / D4 预注册) — 0 API 结论汇总
metadata:
  type: project
---

# P0 基线可靠性复核 — 2026-12-01 (0 API 全部完成)

用户指令本轮优先解决"数据与评测口径可靠性 + 训练规模不足"，暂缓新的大规模 API 实验，不修改冻结算法。
四项交付均已完成，均只读已落盘证据。

## 交付物

| # | 交付 | 文件 |
|---|---|---|
| P0-1 | Flash 历史完整性复核 | `docs/p0_1_flash_integrity_review.md`, `outputs/rq3/p0_1_flash/flash_audit.json` |
| P0-2 | 统一评测 runner + 现场夹具 + 契约审计 | `rl/train/verl1/skill_evolution/appsplus_eval_runner.py` (`runner_v2_contract_route`), `appsplus_contract_oracle.py`, `outputs/rq3/p0_2_contract/fixtures/` |
| P0-3 | 训练/验证扩容评估 | `docs/p0_3_train_val_expansion_recommendation.md`, `outputs/rq3/p0_3_expansion/expansion.json` |
| P0-4 | D4 门控证据层预注册 | `docs/d4_gate_evidence_preregistration.md` |

## 关键结论

1. **Flash 原始 +2.68 pp 保留**。27 道训练失败全是真失败 (0 infra, 0 硬缺陷; 2 道期望输出存疑但不冤)。
   Test 2765 缺陷集只有 15 道 guarded_fail，触及救回/回归各 2 道；剔除后 **+2.691 pp, p=7.6e-4** — 收益不变。
   **"坏题贡献 75% 门控 delta" 在 Flash 上不成立。** 但真实重评不可还原 (响应未落盘)。
2. **Val100 旧口径低判 7 道 fn-call 题** (58→65 pass)，机制是 driver import 时执行 `__main__`；方向上是 S₀ 更高，
   不解释 Flash 收益。
3. **坏题/基础设施问题的主体是 GLM，不是 Flash**：GLM train80 有 26/80 infra，val100 34/100 → GLM cache 在
   infra 清零前不可用于训练或门控。Pro 各 4 道。
4. **split 可信**：capped train/val/test 是 full 2:1:7 seed42 的精确前缀，跨 split 零重叠，union 3950。
5. **扩容决策**: 保持 2:1:7 seed42 不重切分；取消 train 80 截断 (Train790) + val S₀ 评测覆盖到 395。
   Flash 的 27 道失败全在 first-80 内 → **Train790 对 Flash 无增量**，价值在于给其他模型/条件容量。
6. **"不再静默截断" 有三个真瓶颈**: `train_n` 默认 80 (扩容后截掉 ~187)、`max_pool=12` (267→12 的 22:1 有损压缩)、
   val cache 只覆盖 100/395 (门控 sd 5 pp)。**val 覆盖比 train 扩容更直接提升门控分辨率**。
7. **门控现状**: 单样本 temp-0 单点比较，无 CI、无重采样、不查 `agent_ok`、不保留成功。D4 预注册四项机制
   (M1 paired rescore / M2 dual-UCB re-eval / M3 success preservation / M4 stratified)，**只让接受更难，不放松**。
   推荐 M1 + M3 + M4；下轮 API 预算约 19000 次/模型，前置门槛见预注册 §2。

## P0-2 最终结果 (2026-12-01 17:24 全部跑完, 以本节为准)

`RULES_HASH = 18e81c722f504a1e` (= `d7d5047b99427aef` → `3c09029b10ef07a4` → `b6fdcc2d4826028f` → 本值)。
真 bug **三个**: #28i 超时对 fork 失效 / #28l `_run_killed` 丢 `stdin=PIPE` / #28m 空输出=空期望宽容。
其中 #28l 是**推翻中间结论的那一个**: 修前 test 夹具只有 266/2720 正例过、val 反而是 387/387，
一度被写成"test 数据问题"；根因是 `_run_killed` 漏 `stdin=PIPE`，**所有 stdin 题假失败**，
`contract_{train,val}.json`(3c09029b) 与旧 fixtures_val(14:20) 全部作废(保留不覆盖)。

最终数字 (每 split 重跑 contract → 再跑夹具):

| split | contract 题数 | 加守卫后参考解全过 | `entry_guard_rescues` | 夹具题数/跳过 | 正例全过 | harness_ok |
|---|---|---|---|---|---|---|
| train | 80 | 78 | 70 (never_called 69 + crashed_before_entry 1) | 78 / 2 | 78/78 | 78/78 |
| val | 395 | 389 | 337 (never 336 + crashed 1) | 389 / 6 | 389/389 | 389/389 |
| test | 2765 | 2726 | 2461 (never 2457 + crashed 4) | 2726 / 39 | 2725/2726 | 2722/2726 |

- test 的 1 道正例 fail + 3 道 `positive_pass_but_no_negative_rejected` = `3432 5380 1565 4969`，未逐题归类 (下一轮)。
- `empty_expected_leniency`: test 2 道 (2284, 501)，train/val 0。**train 5743 曾被误标，已更正** (它是真坏参考解，非宽容)。
- `entry_guard_rescues` 语义: 参考解模块层不执行(或崩) → 按题面 `if __name__=='__main__': X()` 调用后全过
  ⇒ **保存形态缺陷，不是坏题**；`rescue_reason` 区分 never_called / crashed_before_entry。
- **判分语义未变**: v2 runner 不把 `apply_entry_guard` 用在模型作答上，只用于验证 evaluator。

## 未完成 / 待核实

- SkillOpt 300 题离线重判未做 (response 在 chunks 里，可做，不影响 Flash 结论)。
- Evolver 各 iter 的门控值与题 id 未持久化 → "坏题是否影响某次晋升"无法定量核对，需下一轮加入日志。
- ~~扩容后 train 710 道新增题的契约审计尚未跑~~ → **已完成 (2026-12-01)**: 新增 710 道严格坏题 0；合并 790 排除 5 道 (5743/6090/1333/5199/7413, 全在 first-80)。详见 `docs/p0_3_expansion_contract_audit.md`。
- **Issue #151 (contract oracle 单值期望误包 list)**: 推翻 Issue #146 / D2′ 的 "Pro val 21/28 坏题"，修复后 `RULES_HASH=e7a96b2aa6751b0c`，val 395 坏题仅 3011。此前所述 "val “21/28 坏题” 撤销"。待重做: D2′ A–E 裁决、test contract 新 hash 重跑、`bad_ref_solution` 全量扫描。
- **Issue #152 (2026-12-01)**: split 原文件 test_code 未 truncate, fncall stdin[0] 原生 list → 直接 `_evaluate_d5` 静默退 stdin 假 fail;
  val395 S₀ runner 离线复判 100 道(缓存前缀) **65/99 PASS = 0.657**, 与缓存一致; 阶段1需新跑 295 道。详见 [[p0-val395-s0-runner-20261201]]。

相关: [[d4-gating-mechanism-audit-20261201]] [[d2p-failure-pool-audit-20261201]] [[d1p-attribution-20261130]]

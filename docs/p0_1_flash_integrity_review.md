# P0-1 Flash 历史完整性复核报告

日期: 2026-12-01 · 0 API · 只读已落盘证据 · 逐题证据见 `outputs/rq3/p0_1_flash/flash_audit.json`
脚本: `scripts/p0_flash_audit.py` · 评测口径代码哈希: `rules_hash = d7d5047b99427aef` (`runner_v2_contract_route`)

> 纪律: **保留 Flash 原始 +2.68 pp 结果，不预设复核后收益增大或缩小。** 本报告的敏感性分析
> **不等同于修复后的真实重评** —— 没有重跑模型，且 Arm1 / S₀ 的原始 response 未持久化。

---

## 1. 复核对象 (实际数据 / 配置)

| 项 | 值 | 来源 |
|---|---|---|
| 模型 | Flash | — |
| Train | 80 题 (capped, = full 790 的文件序前缀) | `appsplus_capped_seed42/train/items.json` |
| Val | 100 题 (capped, = full 395 的前缀) | `.../val/items.json` |
| Test | 2765 题 (full) | `.../test/items.json` |
| 训练失败池 | 27 题 | `tf-appsplus-routing-formal-20261113/train_s0_cache.json` |
| Evolver 参数 | train_n=80, g=4, num_exp=3, iters=3, max_pool=12 | `tf_run_log.json` args |
| Arm1 | `tf48-arm1-full-20261117/run_20261118_091052` | `test_independent_results.json` |
| 静态基线 (S₀ / SkillOpt) | `phase3b-static-baseline-2765-20261120/run_20261120_030416_full` | chunks |
| 判定 | 原始: Arm1 2077/2765 vs S₀ 2003 → **+74 (+2.68 pp)**, 275 救回 / 201 回归, McNemar p=8.0e-4 | — |

## 2. 训练失败池是否都是"模型真实失败" — 是 (27/27, 2 道存疑)

| 检查 | 结果 |
|---|---|
| infra 失败 (`agent_ok=False`) | **0 / 27** — 无基础设施失败混入 |
| 硬缺陷 (test_code 不可用) | 0 |
| 路由歧义 | 0 |
| 守卫失败 (raw_solution 加题面入口守卫后仍不能全过) | **2 道**: 6968 (stdout 期望分隔符是空格, 题面/样例暗示 `\t`), 5743 |
| 失败原因分布 | stdout mismatch 14, 非零返回码 13 |
| 路由分布 | stdin 18, fncall_cls 8, fncall_def 1 |

**逐题结论**: 25 道是无可争议的模型失败 (输出值错误或抛异常)；2 道 (5743, 6968) 的期望输出本身可疑（6968 是空白分隔符歧义），但二者都**确实在题面所述输出格式下是错的**，不算被冤枉。失败池**没有被 infra 或坏题污染**，#146 中"坏题混入训练失败池"的担心在 Flash Train80 上**不成立**。

## 3. Val100 S₀ 重判 — 7 题口径翻转 (0→1)，全部来自 fn-call harness

| 口径 | pass |
|---|---|
| 旧 hard | 58 / 100 |
| v2 契约重判 (`R.evaluate`, 同 response) | **65 / 100** |
| 翻转 | 7 道, 全部 0→1: 131, 2683, 4299, 4604, 4870, 737, 964 (全部 fncall_def/cls) |

- **机制**: 产物的 fn-call harness 把参考答案的代码放在 driver 进程 import 时执行；若参考答案带 `if __name__ == '__main__':`，会以空/stdin 参数实际运行并可能"意外通过"单测 (Issue: 见 `docs/phase2_issues.md` 追加条目)。v2 runner 改为子进程隔离调用函数本体，这些题从"假通过"变成真通过——**是原文低判，不是新口径放水**。
- **方向**: 新口径让 S₀ 在 val 上更高 → routed 的 S₀-fail 集合更小 → 门控题数减少，**对 Flash 的 +2.68 pp 没有任何助益**，反而可能让门控更稀。也就是说这个缺陷**不解释**Flash 的收益，最多解释 0.7 pp 的 val 基线偏高。
- **不可还原**: Val100 有 response 可重判；**Train80 / Test2765 的 S₀ 与 Arm1 response 未持久化**（chunks 只存 `response_chars`）→ 无法用新 evaluator 真实重评，只能做下面第 4 节的排除式敏感性分析。

## 4. Test2765 缺陷集合与新口径敏感性

缺陷集合 (全 2765 道):
| 集合 | n |
|---|---|
| route_flip (新旧路由判分结果不同) | 0 |
| guarded_fail | 15 |
| hard_defect / ambiguity | 0 / 0 |
| 缺陷并集 | **15** |

与新口径的交集：
| 集合 | 救回 (275 中) | 回归 (201 中) |
|---|---|---|
| guarded_fail | 2 (3116, 6203) | 2 (5881, 7324) |
| 其余缺陷 | 0 | 0 |

敏感性 (paired McNemar, 同口径):
| 剔除 | n | Arm1 vs S₀ | Arm1 vs SkillOpt |
|---|---|---|---|
| 无 (原始) | 2765 | +2.676 pp, 275/201, p=8.0e-4 | +4.376 pp, 299/178, p=3.3e-8 |
| 缺陷并集 (15) | 2750 | **+2.691 pp, 273/199, p=7.6e-4** | **+4.436 pp, 298/176, p=2.3e-8** |

**结论**: 已知缺陷只触及 4 道题，每侧各 2 道，净效应 0。剔除后 Flash 的收益**几乎不变** (+2.68 → +2.69 pp)。**"坏题贡献了 75% 的门控 delta"在 Flash 上不成立**——15 道坏题最多值 0.015 pp。

## 5. 与 #146/D2′ 的关系 — 需要分模型对待

| 模型 | Train80 fail | Train80 infra | Val100 fail | Val100 infra |
|---|---|---|---|---|
| Flash | 27 | 0 | 42 | 0 |
| Pro | 21 | 4 | 32 | 4 |
| GLM | 35 | **26** | 52 | **34** |

- Flash 的失败池**干净**；Pro 有 ~19% infra；GLM 的 train/val 分别有 26/80 与 34/100 是 infra，占失败池的 74%/65%。**GLM 的 cache 目前不可用作训练或门控输入**，必须先修 infra 再谈失败池分类。
- 因此"基础设施失败不得进入失败池"这条规则的真实冲击面是 **GLM（和部分 Pro）**，不是 Flash。

## 6. 未能核实的部分（如实标注）

1. **真实重评不可还原**: Arm1 / S₀ 的 response 未持久化 → 无法确认新 evaluator 下 Arm1 的 275 救回中哪些仍成立。敏感性分析只能做集合排除。
2. **Evolver 内部门控与"提升来源"的定量拆解**: 各 iter 的 val 门控值未在 run log 中持久化（只有 accepted 结果），无法核对"坏题是否影响了某次晋升"。见第 7 节建议。
3. **SkillOpt 300 题离线重判未做**: chunks 中有 SkillOpt 的 response（`skillopt` 字段），可以离线重判；本轮未做，因它与 Flash 自身 +2.68 pp 的结论无关，且 ASO 的比较本身也要重跑。

## 7. 建议 (0 API，下一轮实施)

1. 新实验配置的 runner 必须 **persist response**（`appsplus_eval_runner.persist_record` 已实现，尚未接入 evolver）。
2. run log 每 iter 记录：门控题 id 列表、每题 S₀ hard / 候选 hard、delta、accepted 判定 —— 让"坏题→门控"的路径可追溯。
3. 契约审计（`appsplus_contract_oracle`）作为 S₀ 评测的**前置步骤**：guarded_fail 题在进入失败池与门控前就打标排除（当前是先评测、事后敏感性分析，属于事后补救）。
4. 失败池与门控题集分开：(a) 训练失败池 = 模型有效失败；(b) 门控题集 = 未参与训练的 S₀ 有效题（`eval_on_routed` 目前用 S₀-fail 作门控，等于只在"模型不会的题"上评估，无法看到真实回归——这是 D4 M3 的动机）。

---

## 8. 门控证据的现状 (从 run log 能看到的全部, 2026-12-01 补)

Arm1 (`tf48-arm1-full-20261117/run_20261118_091052/tf_run_log.json`):

| iter | val_new_pass | val_new_delta | val_best_delta | accepted |
|---|---|---|---|---|
| S₀ | 0.695 (58/100，旧口径) | 0 | 0 | — |
| 1 | 0.8017 | +0.1067 | +0.1067 | ✅ |
| 2 | 0.7667 | +0.0717 | +0.1067 | ❌ |
| 3 | 0.7783 | +0.0833 | +0.1067 | ❌ |

- 若把 Val100 的 7 道 fn-call 低判改正 (58→65, +7 pp)，iter1 的 +0.1067 **不保证仍然成立**——门控分
  是对候选在 S₀-fail 题上的 hard 计数，S₀ 侧基线一变，routed 子集与 rescue 数都会变。因此这 7 道题的
  口径缺陷**可能正好影响了唯一一次晋升** (iter1)，方向上不确定。
- **无法核实**: run log 只存汇总的 `val_new_delta` / `accepted`，不存门控题 id 与逐题 hard；
  Arm1 的 val response 也未落盘。→ 标记为**不可还原**，不据此改写 Flash 的 +2.68 pp (那是 test 2765 上的独立配对结论)。
- 各对照 run 的门控 delta (全部在 100 题 val 上，1 题 = 1 pp):
  formal 0.0467/0.0467/0.06 全接受; retention 0.0667/0.0433/0.0533 只升 iter1;
  Arm1 0.1067/0.0717/0.0833 只升 iter1; Arm3-drop_scaffold 0.075/0.0417/0.0683 只升 iter1。
  → **门控分辨率为 1 pp，噪声同阶**；所有 run 的晋升都发生在 iter1，后续 iter 全部未超过 iter1 的峰值。
  这与"单样本噪声上的贪心"一致 (见 `memory/d4-gating-mechanism-audit-20261201.md`)。

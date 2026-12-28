# APPS-Plus Stage 5 正式 Test 最终结果（GLM-5.2 · test2765 · 冻结协议）— 2026-12-24 版

> 来源：`outputs/stage5_formal_20261219/TEST_EVAL/`（原始 journal/result、`test_analysis.json`、`TEST_REPORT.md`）
> 与 `outputs/stage5_mini_benchmark/`（Mini Benchmark 冻结产物）、`docs/mini_benchmark_report.md`、`docs/appsplus_execution_guided_v2_results_20261223.md`。
> 全部为 **GLM-5.2 / Thinking off / temp 0 / max_tokens 16384 / 同 v3 沙箱 evaluator 契约** 下的 Test 结果；非历史 D5 口径。
> 0 新 API；本文件仅汇总与勘误，不改动任何冻结产物与评分。

## 0. 统计口径勘误（2026-12-24，0 API）

两处表述问题已修正（**不改变任何核心结论**，但论文必须按修正口径引用）：

1. **exact McNemar p 值**：旧脚本 `mcnemar_exact` 用 `sum(comb(n,i))/2**n` 的 float 除法，在 n=b+c≈600 时 `2**n` 溢出为 inf → 结果下溢显示 `<1e-300` / `0.0`。已改为 log 空间计算（`math.lgamma` + 比值累加），并交叉验证（整数/Decimal 精确值一致）：
   - SkillOpt − S₀：**p = 1.66e-31**（b=442, c=160, n=602）
   - SkillOpt − A0：**p = 3.74e-23**（b=393, c=162, n=555）
   - SkillOpt − A1：**p = 2.34e-35**（b=446, c=149, n=595）
2. **单臂准确率 vs 共同有效集混用**：各臂准确率表用的是各自有效集（n_ok，s0/a0/a1 均 2765，SkillOpt 2764 —— 1 题 infra qid 6627），配对比较与分层用的是共同有效集 **n=2764**。`test_analysis.json` 新增 `paired_common` 块（四臂在 2764 共同集上的 hard 通过数、准确率与 Wilson CI）；`TEST_REPORT.md` §1 新增「共同有效集」子表并注明两种口径。
   - 共同有效集（n=2764）：S₀ 1606 (58.10%)、A0 1657 (59.95%)、A1 1591 (57.56%)、SkillOpt 1888 (68.31%)。

脚本修复：`scripts/stage5_test_analyze.py`（`mcnemar_exact` log 空间 + `paired_common` + 小 p 值保留 3 位有效数字）、`scripts/stage5_test_report.py`（共同有效集子表 + p 值格式化）、`scripts/stage5_mini_report.py`（随 `test_analysis.json` 重跑，p 值恢复正常）。

## 1. 正式 Test 最终结果

**APPS-Plus · Test Accuracy（test2765, GLM-5.2, n_ok 口径）**

| 方法 | 准确率 | hard 通过 / n | Wilson 95% CI |
|---|---|---|---|
| **SkillOpt** | **68.31%** | 1888/2765（有效 2764） | [66.55, 70.01] |
| A0（整段重写 Evolver） | 59.93% | 1657/2765 | [58.09, 61.74] |
| S₀（手工初始 skill） | 58.12% | 1607/2765 | [56.27, 59.95] |
| A1（局部条款 patch） | 57.54% | 1591/2765 | [55.69, 59.37] |

**配对比较（共同有效集 n=2764，逐题 hard，bootstrap 20k seed 20261216 + exact McNemar）**

| 配对 | diff (pp) | 95% CI (pp) | McNemar p |
|---|---|---|---|
| **A0 − S₀** | **+1.84** | [+0.22, +3.44] | 0.026 |
| A1 − S₀ | −0.54 | [−2.13, +1.08] | 0.54 |
| **A1 − A0** | **−2.39** | [−4.02, −0.76] | 0.0045 |
| SkillOpt − S₀ | **+10.20** | [+8.50, +11.87] | 1.66e-31 |
| SkillOpt − A0 | **+8.36** | [+6.69, +9.99] | 3.74e-23 |
| SkillOpt − A1 | **+10.74** | [+9.08, +12.45] | 2.34e-35 |

**S₀ 分层（共同有效集 n=2764）**：S₀-pass 1606 题保持 — A0 1378、A1 1338、SkillOpt 1446；S₀-fail 1158 题救回 — A0 279、A1 253、SkillOpt 442。

**推理成本（每臂 2765 调用，每题 1 次）**

| 臂 | 输入 tokens | 输出 tokens | 平均每题 tokens |
|---|---|---|---|
| S₀ | 2.83M | 1.77M | 1667 |
| A0 | 3.93M | 2.56M | 2348 |
| A1 | 4.04M | 1.80M | 2112 |
| SkillOpt | 13.71M | 2.98M | 6035 |

### 核心结论（已有证据）

1. **原始 Evolver（A0，整段重写）有泛化收益**：A0 − S₀ = +1.84pp [0.22, 3.44]，p=0.026 显著（保守口径）。
2. **A1 的知识管理机制没有带来预期优势，反而显著落后于 A0**：A1 − A0 = −2.39pp [−4.02, −0.76]，p=0.0045。
3. **SkillOpt 仍是当前最强性能基线**，但推理成本明显更高（平均每题 6035 tokens vs S₀ 1667；输入 13.7M vs 2.8M）。
4. **A1 在 Val（337 题）上的提升没有迁移到 Test**（Val: A1 R1 +16 net / A0 R2 +21 net，两臂差 −5 题 p=0.59；Test: A1 − A0 = −2.39pp 显著负）。
5. **下一版算法不宜继续单纯强化知识管理的复杂性**（A1 证据）；应转向 A0 型整段重写或更简单的机制 + 回归保护。

> 注：Test 为单模型（GLM-5.2）、单协议、单次抽取（temp 0, 每题 1 次）；不外推到其他模型。SkillOpt 的 1888/2764 与 pre-Test 旧 SkillOpt 臂（0.6864 on 2752）是不同协议/不同参照，不可混比（历史 APPS-Plus 跨模型正式分数仍标「历史分数、待复核评分/材料绑定」，见 `for_review/README.md` 12-17 注）。Stage 5 v3 训练/配对日志见 `outputs/stage5_formal_20261219/README.md`。

## 2. Mini Benchmark 构建成功（0 API）

从 2765 题 Test 中按写死判据冻结小型代理评测集（用于日常 Skill 迭代快速筛选）：

| 项目 | 结果 |
|---|---|
| 冻结题目数量 | **800 题**（设计 `s0_only`，按 S0 hard 分层） |
| 完整评测调用量节省 | **71.1%**（800/2765） |
| 日常开发集 (dev) | **559 题**（相对全量评测减少约 79.8% 调用） |
| 独立复核子集 (verify) | **241 题**（与 dev 不相交，overlap=0） |
| 800 题最差配对 P90 误差 | **2.26 pp**（判据 ≤3pp；所有设计 N=800 均达标） |
| 方向一致率（|差|≥3pp 的配对） | 1.00（所有 N≥200 均 1.00） |

- 冻结文件：`outputs/stage5_mini_benchmark/`（`mini_final_N800*`、`mini_dev*`、`mini_verify*`、`validation_report.json`、`FREEZE_MANIFEST.json`、`MINI_BENCHMARK_SPEC.md`、`mini_dev_baseline_scores.json` / `mini_verify_baseline_scores.json`）。
- 报告：`docs/mini_benchmark_report.md`；协议：`docs/mini_benchmark_protocol.md`；入口：`scripts/stage5_mini_eval.py` / `scripts/stage5_mini_stats.py`。
- **注意**：800 题整体达到代表性标准，**不意味着**拆分后的 559 题 dev 与 241 题 verify 各自也达到该标准（子集更小、误差更宽）。后续可分别用 dev 快速筛选、verify 复核，但**对微小性能差异仍应保持谨慎**；最终公平比较以全量 Test（或冻结的正式评测）为准。
- 600 题级配对误差：N500 时 s0_only worst-pair p90 = 3.06pp（未满足 ≤3pp），N800 时 2.26pp → 判据下最小达标 N=800。

## 3. 相关邻居结果（同周，供上下文）

- **Execution-Guided v2（GLM-5.2, Train-only，12-24 09:03 完成）**：P0 96×2：E2 114/192 vs S₀ 119/192（−2.60pp [−9.38,+4.17]）；E2−E1 +1.56pp [−5.73,+8.85]；E2−SkillOpt +3.65pp [−3.12,+10.42]；多稿 48×2：E2−S₀ −6.51pp。未触发十轮。详见 `docs/appsplus_execution_guided_v2_results_20261223.md`。
- **SkillOpt 收益审计（Flash，test106）**：收益 96% 来自 Meta 题（Δ+0.377 显著）；截断只解释 17–28%；64K 消除截断后 Meta +0.297 仍显著。详见 `docs/skillopt_gain_audit_report_20261223.md`。
- **Flash 原生 Thinking 研究（LiveMath test106 k=3）**：SkillOpt@32K ON +0.170 [0.107,0.239] 显著、Evolver@32K ON +0.110 [0.044,0.176] 显著；交互 +0.044/+0.066。详见 `docs/flash_thinking_research_report_skeleton.md`。
- **Pro 三臂**：Pro SkillOpt 完成（test 0.2453→0.5377，+0.2925；5 accept / 7 reject；27.8h）；Pro Evolver 2c 启动失败（`--shuffle_seed 0` 参数 bug），当前两臂（S₀ + SkillOpt）；详见 `memory/pro-skillopt-complete-20261224.md`。

## 4. 复算入口（0 API）

```bash
python3 scripts/stage5_test_analyze.py   # 重算 test_analysis.json（含 mcnemar log 空间 + paired_common）
python3 scripts/stage5_test_report.py    # 生成 outputs/stage5_formal_20261219/TEST_EVAL/TEST_REPORT.md
PYTHONPATH=. python3 scripts/stage5_mini_report.py   # 重生成 docs/mini_benchmark_report.md
```

期望核心数字：S₀ 1607、A0 1657、A1 1591、SkillOpt 1888；共同有效集 n=2764；A0−S₀ +1.845pp (p=2.63e-02)、A1−A0 −2.388pp (p=4.47e-03)、SkillOpt−S₀ +10.203pp (p=1.66e-31)。

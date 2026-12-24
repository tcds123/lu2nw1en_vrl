---
name: appsplus-stage5-test-results-20261224
description: Stage 5 正式 Test 四臂最终结果 (SkillOpt 68.31%/A0 59.93%/S0 58.12%/A1 57.54%) + McNemar p 勘误 + 共同有效集 2764
metadata:
  type: project
---

# APPS-Plus Stage 5 正式 Test 最终结果（2026-12-23 21:38 完成，12-24 汇总）

完整汇总见 `docs/appsplus_stage5_test_final_results_20261224.md`；原始产物 `outputs/stage5_formal_20261219/TEST_EVAL/`。

## 四臂最终结果（GLM-5.2, test2765, 冻结协议 6388404f）

| 方法 | 准确率 | hard/n | Wilson 95% CI |
|---|---|---|---|
| **SkillOpt** | **68.31%** | 1888/2765（有效 2764，1 题 infra qid 6627） | [66.55, 70.01] |
| A0（整段重写） | 59.93% | 1657/2765 | [58.09, 61.74] |
| S₀ | 58.12% | 1607/2765 | [56.27, 59.95] |
| A1（局部条款 patch） | 57.54% | 1591/2765 | [55.69, 59.37] |

配对（共同有效集 n=2764）：
- **A0−S₀ +1.84pp** [0.22, 3.44] p=0.026（显著）
- A1−S₀ −0.54pp [−2.13, 1.08] p=0.54（不显著）
- **A1−A0 −2.39pp** [−4.02, −0.76] p=0.0045（显著负）
- **SkillOpt−S₀ +10.20pp** [8.50, 11.87] p=1.66e-31
- **SkillOpt−A0 +8.36pp** [6.69, 9.99] p=3.74e-23
- **SkillOpt−A1 +10.74pp** [9.08, 12.45] p=2.34e-35

S₀ 分层（n=2764）：S₀-pass 1606 保持 — A0 1378 / A1 1338 / SkillOpt 1446；S₀-fail 1158 救回 — A0 279 / A1 253 / SkillOpt 442。
成本（每题 1 次，2765 调用/臂）：S₀ 2.83M/1.77M；A0 3.93M/2.56M；A1 4.04M/1.80M；SkillOpt 13.71M/2.98M（平均每题 6035 tokens vs S₀ 1667）。

## 核心结论
1. A0 有泛化收益（+1.84pp 显著）。
2. A1 的知识管理机制没有带来预期优势，反而显著落后 A0（−2.39pp）。
3. SkillOpt 仍是最强性能基线，但推理 token 成本明显更高（≈3.6× S₀ 平均每题）。
4. A1 在 Val（337）的提升未迁移到 Test（Val A1+16/A0+21, 两臂差 −5 p=0.59）。
5. 下一版不宜继续单纯强化知识管理复杂性。

## 两处统计勘误（12-24, 0 API, 已修脚本并重生成报告）
1. `mcnemar_exact` 旧实现 float 除法下溢 → `p=0.0`/`<1e-300`；改 log 空间（lgamma+比值累加）后：SkillOpt−S₀ p=1.66e-31、−A0 3.74e-23、−A1 2.34e-35。与整数精确值一致。
2. 单臂准确率（n_ok 2765/2764）与配对（共同有效集 2764）口径混用 → `test_analysis.json` 新增 `paired_common`；`TEST_REPORT.md` §1 增共同有效集子表。
3. 修复脚本：`scripts/stage5_test_analyze.py`（mcnemar log 空间 + paired_common + 小 p 值 3 位有效数字）、`scripts/stage5_test_report.py`、`scripts/stage5_mini_report.py`（随分析重跑）。

## Mini Benchmark（同批冻结）
- 800 题（设计 s0_only），dev 559 / verify 241 不相交；800 题最差配对 p90 误差 2.26pp（判据 ≤3pp）；调用节省 71.1%（dev 相对全量约 79.8%）。详见 `memory/stage5-mini-benchmark-20261223.md`、`docs/mini_benchmark_report.md`。
- 注意：800 题整体达标不代表 559/241 子集各自达标 → 微小差异须谨慎。

关联：[[stage5-mini-benchmark-20261223]] [[pro-skillopt-complete-20261224]] [[appsplus-execution-guided-v2-20261223]]

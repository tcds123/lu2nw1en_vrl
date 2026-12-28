# WEEKEND_REPORT — APPS-Plus 20261226-27 (A0fix-AR1)

生成: 2026-12-26T02:50:12Z  | T0: 2026-12-25 18:17 CST  | 截止: 2026-12-27 10:25 UTC

**结论**: 冻结技能 = **AR1**（39bfe7c19d2e）；规则: Gate337 + Mini559 预注册规则（Gate promoted AND Mini559 361 > P 347）。

## 1. 主表 (hard pass@1)
| tier | arm | n | hard | rate | source |
|---|---|---|---|---|---|
| dev_mini559 | s0 | 559 | 325 | 58.14% | mini_dev (559) + historical baselines/P |
| dev_mini559 | a0 | 559 | 329 | 58.86% | mini_dev (559) + historical baselines/P |
| dev_mini559 | P | 559 | 347 | 62.08% | mini_dev (559) + historical baselines/P |
| dev_mini559 | skillopt | 559 | 388 | 69.41% | mini_dev (559) + historical baselines/P |
| dev_mini559 | AR1 | 559 | 361 | 64.58% | mini_dev (559) + historical baselines/P |
| verify_mini241 | s0 | 241 | 140 | 58.09% | mini_verify (241) frozen replay |
| verify_mini241 | a0 | 241 | 132 | 54.77% | mini_verify (241) frozen replay |
| verify_mini241 | P | 241 | 143 | 59.34% | mini_verify (241) frozen replay |
| verify_mini241 | AR1 | 241 | 154 | 63.90% | mini_verify (241) frozen replay |
| verify_mini241 | skillopt | 241 | 163 | 67.63% | mini_verify (241) frozen replay |
| test2765_full | AR1 | 2765 | 1728 | 62.50% | AR1: mini241 + test1965 + AR1r on 559 (formal re-test) |
| test1965_nonMini800 | AR1 | 1965 | 1222 | 62.19% | AR1 on 1965 non-Mini800 |
| test559_formal_retest | AR1r | 559 | 352 | 62.97% | AR1 formal K=1 re-test on Mini800 559 |
| dev_mini559 | AR1_dev | 559 | 361 | 64.58% | development score on 559 (selection set; not formal) |
| test559_formal_retest | S0_hist_on559 | 559 | 325 | 58.14% | historical arm on Mini800 559 (same qids; from Test result_*.json) |
| test559_formal_retest | A0_hist_on559 | 559 | 329 | 58.86% | historical arm on Mini800 559 (same qids; from Test result_*.json) |
| test559_formal_retest | SkillOpt_hist_on559 | 559 | 388 | 69.41% | historical arm on Mini800 559 (same qids; from Test result_*.json) |
| test2765_full | s0 | 2765 | 1607 | 58.12% | formal Test2765 (historical result or P control) |
| test2765_full | a0 | 2765 | 1657 | 59.93% | formal Test2765 (historical result or P control) |
| test2765_full | P | 2765 | 1705 | 61.66% | formal Test2765 (historical result or P control) |

## 2. 配对 (a-b; 共同有效题; bootstrap 10000 seed42; exact McNemar)
| panel | a | b | n | a | b | a_only | b_only | diff_pp | CI95 | p |
|---|---|---|---|---|---|---|---|---|---|---|
| mini559_dev | AR1 | P | 559 | 361 | 347 | 54 | 40 | +2.50 | [-0.89, +5.90] | 1.80e-01 |
| mini559_dev | AR1 | s0 | 559 | 361 | 325 | 70 | 34 | +6.44 | [+3.04, +10.02] | 5.34e-04 |
| mini559_dev | AR1 | a0 | 559 | 361 | 329 | 69 | 37 | +5.72 | [+2.15, +9.30] | 2.44e-03 |
| mini559_dev | AR1 | skillopt | 559 | 361 | 388 | 36 | 63 | -4.83 | [-8.23, -1.43] | 8.63e-03 |
| mini241_verify | AR1 | P | 241 | 154 | 143 | 26 | 15 | +4.56 | [-0.83, +9.54] | 1.17e-01 |
| mini241_verify | AR1 | s0 | 241 | 154 | 140 | 33 | 19 | +5.81 | [+0.00, +11.62] | 7.04e-02 |
| mini241_verify | AR1 | a0 | 241 | 154 | 132 | 33 | 11 | +9.13 | [+4.15, +14.52] | 1.26e-03 |
| mini241_verify | AR1 | skillopt | 241 | 154 | 163 | 18 | 27 | -3.73 | [-9.13, +1.66] | 2.33e-01 |
| test2765 | AR1 | s0 | 2765 | 1728 | 1607 | 331 | 210 | +4.38 | [+2.75, +5.97] | 2.22e-07 |
| test2765 | AR1 | a0 | 2765 | 1728 | 1657 | 307 | 236 | +2.57 | [+0.94, +4.27] | 2.63e-03 |
| test2765 | AR1 | P | 2765 | 1728 | 1705 | 266 | 243 | +0.83 | [-0.80, +2.46] | 3.29e-01 |
| test1965_nonMini800 | AR1 | s0 | 1965 | 1222 | 1142 | 228 | 148 | +4.07 | [+2.14, +6.01] | 4.34e-05 |
| test1965_nonMini800 | AR1 | a0 | 1965 | 1222 | 1196 | 206 | 180 | +1.32 | [-0.66, +3.31] | 2.03e-01 |
| test1965_nonMini800 | AR1 | skillopt | 1964 | 1221 | 1337 | 131 | 247 | -5.91 | [-7.84, -3.97] | 2.51e-09 |
| test1965_nonMini800 | AR1 | P | 1965 | 1222 | 1211 | 191 | 180 | +0.56 | [-1.37, +2.49] | 6.04e-01 |

## 3. Gate337
- n=337 hard_pass=236 → rate 70.03% (P: 223/337 = 66.17%)
- rescues(S0-fail)→pass=54, regressions(S0-pass)→fail=25, uncertain=0, net=29 (P net +16)
- promoted=True ()

## 4. 成本 (tokens by module, from journals)
| module | calls | ok | infra | prompt_tokens | completion_tokens |
|---|---|---|---|---|---|
| diagnosis | 1 | 1 | 0 | 47946 | 4381 |
| revision | 1 | 1 | 0 | 52291 | 1271 |
| gate337 | 337 | 337 | 0 | 633142 | 330092 |
| mini559 | 559 | 559 | 0 | 1033164 | 436907 |
| mini241 | 241 | 241 | 0 | 448627 | 237842 |
| test1965 | 1965 | 1965 | 0 | 3654234 | 1706804 |
| test559r | 559 | 559 | 0 | 1033164 | 438599 |
| P_verify241 | 241 | 241 | 0 | 345720 | 279332 |
| P_test1965 | 1965 | 1965 | 0 | 2825046 | 2078749 |
| P_test559r | 559 | 559 | 0 | 794471 | 496261 |

## 5. 交付文件
- `preregistration.md`
- `gate.csv`
- `dev.csv`
- `verify241.csv`
- `test.csv`
- `paired.csv`
- `main_table.csv`
- `paper_tables.tex`
- `cost.csv`
- `exposure.csv`
- `evidence/evidence_manifest.csv`
- `diagnosis/diagnosis_output.txt`
- `diagnosis/candidate_AR1.md`
- `diagnosis/skill_diff_vs_P.txt`
- `freeze/FREEZE.json`
- `events.jsonl`
- `STATUS.md`
- `RUNBOOK.md`


---

# 附加部分（机制、案例、成本、未完成事项、复现命令）

# Mechanism appendix — APPS-Plus weekend

生成 2026-12-26T02:49:03Z

## 1. Per-slice accuracy (Test2765 split into Mini241 / 1965 / 559)

| slice | n | AR1 | P | S0 | A0 | SkillOpt |
|---|---|---|---|---|---|---|
| mini241 | 241 | 154/241 (63.9%) | 143/241 (59.3%) | 140/241 (58.1%) | 132/241 (54.8%) | 163/241 (67.6%) |
| test1965 | 1965 | 1222/1965 (62.2%) | 1211/1965 (61.6%) | 1142/1965 (58.1%) | 1196/1965 (60.9%) | 1337/1964 (68.1%) |
| test559rt | 559 | 352/559 (63.0%) | 351/559 (62.8%) | 325/559 (58.1%) | 329/559 (58.9%) | 388/559 (69.4%) |
| all2765 | 2765 | 1728/2765 (62.5%) | 1705/2765 (61.7%) | 1607/2765 (58.1%) | 1657/2765 (59.9%) | 1888/2764 (68.3%) |

## 2. class-Solution subset (260 items; diagnosis P0 = LeetCode-style I/O protocol)

| arm | covered | hard pass | rate |
|---|---|---|---|
| AR1 | 260/260 | 3 | 1.15% |
| P | 260/260 | 2 | 0.77% |
| S0 | 260/260 | 2 | 0.77% |
| A0 | 260/260 | 2 | 0.77% |
| A1 | 260/260 | 3 | 1.15% |
| SkillOpt | 260/260 | 3 | 1.15% |

## 3. AR1 vs P transitions on the frozen-verify (Mini241) and full test

- covered by both: 2765; AR1-only pass 266, P-only pass 243, both 1462, neither 794
- class-Solution transitions (AR1,P): {(0, 0): 257, (1, 1): 2, (1, 0): 1}
- non-class-Solution: n=2505; AR1-only 265, P-only 243, both 1460, neither 537

## 4. Reasoning length / truncation per slice (AR1r formal re-test on 559)

- test559rt AR1r: n=559, mean completion tokens 785, median 339, max 16384
- test1965 AR1: n=1965, mean completion tokens 869, median 345, max 16384


# 知识演化案例（可核实；来自 W/evidence 与 diagnosis）

## 案例 1：2158（rescue；P hard=0 / variant1 hard=1）
- P 程序把负数转字符串时先取绝对值 `s = str(-n)` 再 `print(-best)` → max/min 语义反转，V1 直接 `str(n)` 保留符号 → 通过。
- 诊断指出"规则存在但未体现"（技能没写负数符号语义）；AR1 新增 **Sign and String Semantics** 一条。
- 测试集验证：见 mechanism.md §2 (class-Solution 未能验证) — 该类为普通题，效果需以整体为准。

## 案例 2：2128（rescue；P hard=0 (0.67) / variant1 hard=1）
- 几何可达面积题，P 与 V1 算法同为坐标压缩网格 BFS，V1 通过的差异在多起点/边界处理。
- 诊断列为 P3（单案例证据，中等强度）。AR1 未加入专门规则（仍体现在 Protected 的通用边界/验证条款）。
- 测试集：不可隔离验证单条。

## 案例 3：197（protect；P hard=1 / variant0 hard=0）
- 字符串 run-length 构造题：P 通过，V0 只 0.67 → 支撑"保留 P 原规则"的行为保护案例。
- AR1 保留了 P 全部 7 个原小节（diff 显示仅新增+重写部分段落）。

## 诊断发现与 AR1 修改对应
- P0 LeetCode/class Solution I/O 协议缺失 → AR1 新增 "LeetCode-Style I/O Protocol"（检测 → 解析 stdin → repr/直接输出）。
  - 测试集结果：class-Solution 260 题 AR1 3/260 vs S0 2/260、A0 2/260、A1 3/260、SkillOpt 3/260 → **未观察到提升**（该类题在 test 中普遍失败）。
- P1 推理过长导致 finish=length / STOP 规则未生效 → AR1 新增 Reasoning Budget 与 STOP Protocol 两条。
- P2 负数符号处理 → AR1 Sign and String Semantics；P2 问题特定边界 → AR1 Problem-Specific Degenerate States。
- 保留：P 的 Output Protocol / Execution Interface / Hand-Trace / Pattern Falsification / Anti-Patterns / Complexity / Boundary Audit / Modulo / Type Safety / Exact Matching 全部保留（见 skill_diff_vs_P.txt）。

## 未证实/限制
- 诊断基于 24 题（12 rescue / 6 protect / 6 hard, P 为父本，seed 42）的自有训练执行证据；不包含评测集。
- class-Solution 修改未见 Test 收益；AR1 整体增益来自哪条规则**未做逐条因果隔离**（无逐规则消融，任务书只批准一种消融且需 AR1 gate+mini>=365，未触发）。
- Direct Evidence Synthesis 未触发（Mini559 361 < 365）。


## Cost
| module | calls | ok | infra | prompt_tokens | completion_tokens |
|---|---|---|---|---|---|
| diagnosis | 1 | 1 | 0 | 47946 | 4381 |
| revision | 1 | 1 | 0 | 52291 | 1271 |
| gate337 | 337 | 337 | 0 | 633142 | 330092 |
| mini559 | 559 | 559 | 0 | 1033164 | 436907 |
| mini241 | 241 | 241 | 0 | 448627 | 237842 |
| test1965 | 1965 | 1965 | 0 | 3654234 | 1706804 |
| test559r | 559 | 559 | 0 | 1033164 | 438599 |
| P_verify241 | 241 | 241 | 0 | 345720 | 279332 |
| P_test1965 | 1965 | 1965 | 0 | 2825046 | 2078749 |
| P_test559r | 559 | 559 | 0 | 794471 | 496261 |

## Unresolved
- Direct Evidence Synthesis NOT triggered (Mini559 361 < 365 pre-registered threshold; gate promoted).
- Per-rule ablation not performed (not eligible).
- class-Solution change: no test gain (AR1 3/260 vs P 2/260).
- AR1 vs SkillOpt full test2764: -5.82pp [-7.42,-4.20], p=1.95e-12 (AR1 still below SkillOpt).

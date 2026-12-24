# Stage 5 Mini Benchmark 构建 (2026-12-23, 0 API 并行任务)

## 目标
从 2765 道 Test 题构造小而可靠的小型代理评测集（反映全量 Test 与 Skill 相对排名），
用于日常 Skill 迭代；dev/verify 不相交；不按「是否有利于 Evolver」挑题。

## 已完成 (Test 四臂运行期间, 0 API)
- `outputs/stage5_proxy_eval_20261223/`:
  - `phase1_results.json` (s0_ql 分层; S0+A1; N=200..800, R=200): p90 gain err 4.58/3.58/2.92/2.62/1.70 pp
  - `phase2_results.json` / `phase2_sim.json`: 设计 meta_ql_sl / s0_ql / s0_ql_sl; synthetic +3/+5/+10pp
  - `candidate_N{200..800}_{qids,items}.json` (S0+A1 阶段候选, 仅供透明度), `test_items_features.csv`
  - `PRELIM_REPORT.md`
- 全量 S0 0.5775? → 实际 S0 = 1607/2765 = 0.5812, A1 = 1591/2765 = 0.5754, 差 −0.58pp (McNemar p≈0.51, 不显著; discordant 253/269)
- 脚本: `scripts/stage5_mini_{stats,design_study,benchmark,freeze,eval,representation,report}.py`, `stage5_mini_all4.sh`, `stage5_mini_candidate_preview.py`
- 协议: `docs/mini_benchmark_protocol.md` (判据写死: p90 ≤3pp 所有配对; 方向一致率 ≥90% 仅 |全量差|≥3pp 限用)

## 软件选型 (写死的规则)
N=400 时 worst-pair p90 最小的设计 (tie → 层数少) → 最小满足判据的 N ∈ {200,300,400,500,800}。
等 A0 / SkillOpt Test 完成后由 waiter 自动执行 test_analyze → test_report → stage5_mini_all4.sh。

## 关键中间数字 (S0+A1, 2-arm)
- s0_ql_sl gain err p90: 4.08/3.42?/2.83/2.22/1.95 pp (R=100, design_study_2arm_prelim); N400 ≈ 2.8-3.1pp (随 R 波动)
- 合成 +3pp: N200 p90 2.0pp, 方向一致 0.99; +10pp: N200 3.0pp
- S0 准确率估计在 s0 分层下误差 ≈ 0 (任意 N)

## 2026-12-23 16:54 a0 Test 完成
- a0: 1657/2765 = 0.5993 (pair vs s0: a0_only 279, s0_only 229, +1.81pp; vs a1: +2.39pp (295/229))
- 3-arm prelim study (R=100): 全量差 s0→a0 +1.81pp, a1→a0 +2.39pp (均 <3pp => 方向一致率仍无样本).
  s0_x_meta / s0_ql_sl / meta 等设计 p90 gain err at N=400 ~2.7-3.4pp; N=800 ~1.8-2.3pp.
- skillopt still running (~2382/2765 at 16:55), ETA 3-4h.

## 2026-12-23 16:58 interim 3-arm Test (skillopt 未完成; 自动重算)
- a0: 1657 (0.5993), a1: 1591 (0.5754), s0: 1607 (0.5812)
- A0 vs S0 +1.81pp CI[0.22,3.36] p=0.030; A1 vs S0 −0.58pp CI[−2.17,1.01] p=0.51; A0 vs A1 +2.39pp CI[0.76,4.01] p=0.0045
- s0_fail_rescued: a0 279/1158, a1 253/1158; s0_pass_kept: a0 1378/1607, a1 1338/1607
- cost (calls=2765 each): s0 in 2.834M/out 1.774M; a0 3.935M/2.557M; a1 4.037M/1.803M
- 不基于此调整任何算法/Skill/口径; 不追加 Test 实验.

## 21:38 四臂 Test 全部完成 (21:38 skillopt 提交)
- S0 1607 (0.5812), A0 1657 (0.5993), A1 1591 (0.5754), SkillOpt 1888 (0.6831; 1 题 infra qid 6627 → 有效 2764)
- 配对 (2764 共同有效集): A0−S0 +1.84pp CI[0.22,3.44] p=.026; A1−S0 −0.54pp CI[−2.13,1.08] p=.54; A0−A1 +2.39pp CI[0.76,4.02] p=.0045;
  SkillOpt−S0 +10.20pp; SkillOpt−A0 +8.36pp; SkillOpt−A1 +10.75pp (p≈0)
- 配对完整性: PAIRING_INTEGRITY.json ok=true (四臂 2765 qids 全 receipt); TEST_REPORT.md 生成 (修复 n_hard KeyError 与 protocol sha)
- 成本: S0 2.83M/1.77M tokens; A0 3.93M/2.56M; A1 4.04M/1.80M; SkillOpt 13.71M/2.98M (平均每题 6035 tokens vs S0 1667)
- 预注册 ① A1−A0 ≥+3pp/CI>0/p<.05: 不满足 (方向相反)

## Mini Benchmark 冻结 (21:38 自动)
- 规则: N=400 worst-pair p90 最小 (s0_only 3.26 ties s0_ql_sl 3.26, tie 取少层) → s0_only; 最小达标 N=800 (p90 ≤3pp; worst pair 2.26pp N800, 3.06 N500 不达标)
- 多 seed 复核 N500 ≈3.01-3.15, N800 ≈2.0-2.2; meta_listed_ql_sl N500 2.95 为边界 (其它 seed 3.0-3.2)
- 方向一致率: 仅 SkillOpt 配对差 ≥3pp (8-11pp) → 所有设计 N≥200 都 1.00
- 冻结: outputs/stage5_mini_benchmark/ — mini_final_N800 (800 qids+items), mini_dev (559)/mini_verify (241) 不相交, baseline scores, validation_report.json, FREEZE_MANIFEST.json (25 files sha), MINI_BENCHMARK_SPEC.md
- 报告: docs/mini_benchmark_report.md; 协议 docs/mini_benchmark_protocol.md; 新 Skill 入口 scripts/stage5_mini_eval.py + stage5_mini_stats.py

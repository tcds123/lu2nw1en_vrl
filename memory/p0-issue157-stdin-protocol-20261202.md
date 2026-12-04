# Issue #157 核实 + stdin 统一判定协议 v3 (2026-12-02, 0 API)

## 核实结果 (离线, scripts/p0_v2_stability_probe.py, K=5)
- **串行 workers=1**: 394 题 × 5 → **0 道不稳**, stored = 多数 = 全对覆盖 = **279**。
- **并行 workers=8**: 仅 **item 4519** 翻转 (`hards=[0,1,1,1,0]`, 超时对 0/4); 多数 278、全对 277。
- **机制**: stdin 逐 pair 子进程, 每对 6s + join 8s slab; 4519 pair1 模逆实测 ~2.18s, 8 路 CPU 饱和时越界超时 → 翻转。宿主负载非语义。
- 题级归属: 4519/705/5518 串行 5/5 pass 且 stored 正确; 1614 串行 5/5 pass 但落盘 Timeout/0 (并发少数派); 2066/4870 fncall 5/5 TFE (首次 pass 来自旧 run, 非 v2 非确定)。

## 协议 (appsplus_eval_v2.py sha `6c3e5744…b1650`, tests S1–S5 21 passed)
- `stdin_majority_k(code_path, test_code_runtime, k=3, tie_break=0)`: 整程序 k 次, 多数; 偶数平票 tie_break 默认 0 (保守); trials 暴露。
- `stdin_verdict(program_input, code_path)`: 生产单次 program 调用重复。
- `stdin_verdict_v2(pred, test_code)`: 与 evaluate_v2 同输入逐对 k 次多数。
- **默认串行/低并发 (1 worker)**; 并发必须走多数协议; 4096-并行切片禁止。

## 统计闭合 (115 fail)
- error_type: PartialFailure 111 + TFE 3 + Timeout 1。
- 覆盖率: **28** (0<pr<1) + **83** (pr=0 零覆盖) + 3 + 1 = 115。"111≠28" 差即 83 零覆盖, **非矛盾**; n_full_fail 87 = 83+3+1。
- finalize 新增 `fail_coverage` 字段 (partial_0_lt_pr_lt_1 / zero_coverage_pr_eq_0 / no_coverage) 直接拆分。

## 产物
- `docs/p0_evaluator_contract_v3_stdin_protocol.md` (契约)
- `docs/phase2_issues_202611.md` #157 (已重写为已核实)
- `docs/p0_stage1_val394_s0_baseline_20261202.md` §0/§5 更正 (279 权威)
- runner `scripts/p0_val395_s0_runner_v2.py` EXPECTED_SHA→6c3e5744, evaluate 注入串行说明, finalize fail_coverage
- 测试 `tests/test_stdin_verdict.py`

## 教训
并发下规则型 evaluator 不确定 = 宿主负载; 必须串行核实 + 定位到题/对/耗时; 字段名须区分失败题 vs 未覆盖对。

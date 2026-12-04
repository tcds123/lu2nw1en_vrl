# P0 Evaluator 契约 v3 · stdin 统一判定协议 (Issue #157)

> 状态: **已核实 (0 API)**; 协议实现 + 回归测试已落盘; 冻结阶段 1 基线口径 = 串行可复现 (279/394)。
> 适用: `appsplus_eval_v2.py` stdin 路径 (337/394 题)。fncall (cls/def) 路径语义不变 (串行确定)。
> 上游冻结文件 `appsplus_eval_v2.py` 版本: `6c3e57449e07088969458dad09dc0993a97fa471e42d2866d9e5c9f1b99b1650`。

## 1. 问题 (Issue #157, 已定位)

同一 response、同一 evaluator, 在**并发饱和**下判定 0/1 翻转。

| 条件 | 不稳题数 | stored | 多数 | 全对覆盖 |
|---|---|---|---|---|
| 串行 workers=1, 394 题 × 5 次 (`scripts/p0_v2_stability_probe.py`) | **0** | 279 | 279 | 279 |
| 并行 workers=8, 同上 | **1** (item 4519) | 279 | 278 | 277 |

**机制**: stdin 题逐 pair 起子进程, 每对子进程时限 `STDIN_TIMEOUT_PER_PAIR=6.0s`, 外层 `p.join(timeout=6.0+2.0s)` = 8s slab。item 4519 的 pair1 为模逆运算 (实测 ~2.18s, 远离 6s), 8 路 CPU 饱和时子进程 + proc 启动在 join slab 边界被计时出 → 该对判超时 → 整题翻转 (`hards=[0,1,1,1,0]`, 超时对 0 与 4)。**非语义问题, 是宿主负载竞争。**

## 2. 统一判定协议 (实现)

### 2.1 三层 API (均在 `appsplus_eval_v2.py`)

| 函数 | 输入 | 单位 | 输出 |
|---|---|---|---|
| `stdin_majority_k(code_path, test_code_runtime, k=3, tie_break=0, timeout_per_pair=6.0)` | 程序路径 + 运行时 test_code | 整程序 (k 次跑全部对) | `{hard, trials, n_pass, n_run, majority}` |
| `stdin_verdict(program_input, code_path, k=3, ...)` | 单对 stdin + 程序路径 | 生产单次 program 调用 | 同上 (program_input 走单对) |
| `stdin_verdict_v2(prediction, test_code, question, starter_code, k=3, ...)` | response + test_code | 与 `evaluate_v2` 同输入 | `{hard, pass_rate, n_pairs, trials_by_pair, reason}` |

### 2.2 投票规则

- 每次运行 = 该次"通过的 pair 数 == 总 pair 数 ? 1 : 0"。
- `hard = 多数票`: `n_pass >= k//2 + 1`。
- **偶数 k 平票** (`n_pass == k//2`) 走 `tie_break`, 默认 **0 (保守判失败)**。
- `stdin_verdict_v2` 是逐对多数 (每对独立 k 次, 多数决定该对), 再"全部对通过 → hard=1"。
- `evaluate_v2` 单次调用 = 本协议 `k=1` 的退化 (首 trial)。三者回归见 `tests/test_stdin_verdict.py` (S1–S5, 21 passed)。

### 2.3 默认与 freeze 规则

- **默认判定 = 串行/低并发 (1 worker)**。串行下 `evaluate_v2` 对同一 response 确定, 不需要多数票。
- **启用并发 → 必须走 `stdin_majority_k` 多数**, 禁止 "并发 + 单次"。
- `STDIN_VERDICT_K = 3`, `STDIN_VERDICT_SEED = 0`; 全局常量不变。
- 4096-并行切片完全禁止 (改写语义)。

## 3. 部分失败统计口径 (115 fail 闭合, 实测)

阶段 1 run_20261202_124620 (`responses/` 394 份):

| 口径 | 计数 |
|---|---|
| 按 error_type | PartialFailure **111** (stdin 73 / fncall_cls 37 / fncall_def 1) + TFE **3** + Timeout **1** |
| 按覆盖率 | **28** (0<pass_rate<1) + **83** (pass_rate==0, 零对跑通) + 3 TFE + 1 Timeout |
| 合计 | 28 + 83 + 3 + 1 = **115** ✅ |

- **"PartialFailure 111 ≠ partial 题数 28" 不是矛盾**: error_type 把 83 个零覆盖题也记为 PartialFailure。
- `partial_coverage_quantiles` (`n_partial=28, mean=0.548, median=0.667`) **只覆盖 0<pass_rate<1**, 不含零覆盖, 命名易误读。
- `n_full_fail = 87 = 83 + 3 + 1`。
- **finalize 新增 `fail_coverage` 字段** (`partial_0_lt_pr_lt_1`, `zero_coverage_pr_eq_0`, `no_coverage`) 直接拆出三类, 不再依赖 error_type 名判。

## 4. 题级归属更正

| 题 | 串行 5 次 | stored | 说明 |
|---|---|---|---|
| 4519 (stdin) | 5/5 pass | 1 ✅ | 仅 8 并行翻 (`[0,1,1,1,0]`); pair1 ~2.18s |
| 705 (stdin) | 5/5 pass | 1 ✅ | stored 正确 |
| 1614 (stdin) | 5/5 pass | 0 (Timeout) | 落盘该次为并发抖动 (少数派) |
| 5518 (stdin) | 5/5 pass | 1 ✅ | 旧"5518 不稳"不成立 |
| 2066 (fncall_cls) | 5/5 TFE | 1 (旧) | 首次 pass 来自旧 run, 与 v2 无关 |
| 4870 (fncall_def) | 5/5 TFE | 0 ✅ | — |

## 5. 对基线的影响

- 基线 **279/394 = 70.81%** [66.24%, 75.13%] (95% CI, seed42 10k) 在串行下为唯一可复现值。
- 8 并行下可能 277–279; 该差异是宿主负载抖动带, **不作信号**, 基线数字不调整。
- 后续所有 Val / Train 评测: 默认串行或 `stdin_majority_k` 多数, 并在报告中声明并行度与 `k`。

## 6. 溯源

- 探针: `scripts/p0_v2_stability_probe.py --workers 1/8 --run-json /tmp/p0_v2_stability_probe_w{N}.json`
- 测试: `tests/test_stdin_verdict.py`
- Issue: `docs/phase2_issues_202611.md` #157 (已核实版本)
- 基线: `docs/p0_stage1_val394_s0_baseline_20261202.md` §5

---
name: flash-verify-candidate-a650639fd7-20261217
description: 候选 a650639fd7 独立配对重测 v2 结果 (max_tokens 修复后可信) — Δ=+12.68pp CI=+0.033 显著, 收益全来自 Meta 题
metadata:
  type: project
---

# 候选 a650639fd7 核实结果 (v2, 2026-12-17)

## 背景
Evolver iter0 产出的候选 a650639fd7 (val_delta=+0.258, val_ci=+0.160, PROMOTED)。需独立配对重测确认。

**v1 失败**：max_tokens 被 qwen_backend 默认 8000 截断 (config 单例 import 时锁定)，86% 截断，base_pass=0.0282 完全无效。已记 `docs/phase2_issues.md`。
**v2 修复**：import 前设 `QWEN_CHAT_MAX_TOKENS=32768` + import 后改 `TARGET_CONFIG.max_tokens=32768`。trace 确认 max_tokens=32768, finish_reason=stop, 有正文。

## 配置
- 口径: eval_paired, cand vs S₀(parent_s0_68571cb2a6), 同 EVAL_TEMP=0.3, 同 select71(71题), k=3, 32K, **无 deadline, 不丢题**
- 耗时: 27919s (~7.8h, 426 calls)

## 四维结果

### 1. 绝对性能
- Base(S₀) 重测: **21.60%** (与 S₀ cache 20.66% 一致 → 修复确认)
- Candidate 重测: **34.27%**
- any-pass: Base 23/71 → Cand 36/71 (+13题能答对)

### 2. 实际增益
- 配对 Δ(cand-base): **+0.1268** (+12.68pp)
- 95% CI 下界 (bootstrap n_boot=1000): **+0.0329** → CI>0 **✅ 通过晋升标准**
- 逐题: +25 改善 / -7 退化 / 39 持平

### 3. 收益稳定性 (初评 vs 重测)
- 初评(evolver, n=71): Δ=+0.2582 CI=+0.1596 base_pass=0.4554
- 重测(verify, n=71): Δ=+0.1268 CI=+0.0329 base_acc=0.2160
- **Δ 缩水 -0.1315, CI 缩水 -0.1268**
- 关键: 初评 base_pass=0.4554 vs 重测 base=0.2160 差异巨大 → 初评的 base 不是 S₀ cache, 而是 paired eval 内 base batch 的实测 (含 deadline 弃题计入 0)。初评高 base_pass 可能因 deadline 弃了难题使 base 被低估或口径差异。重测无 deadline 全 71 题, base=0.216 与 S₀ cache 0.207 一致, 口径可信。
- S₀ cache vs 重测 base 逐题差异: mean=-0.0094 stdev=0.2106 (采样波动 ~21pp stdev, k=3 噪声大但均值对齐)

### 4. 收益结构 (核心发现)
- Meta 题: 39/71 (55%)
- **Meta: Δ=+0.2308** (Base 5.1% → Cand 28.2%, +16改善/0退化)
- **Non-Meta: Δ=+0.0000** (Base 41.7% → Cand 41.7%, +9改善/7退化相消)
- **候选收益几乎全部来自 Meta 题** (+23.1pp, 零退化)；Non-Meta 净增益为零。
- 逐题改善 Top: 202601:33(+1.0), 202512:16(+1.0), 202512:41(+1.0), 202512:36(+1.0)
- 逐题退化 Top: 202601:31(-1.0), 202511:15(-0.667), 202512:14(-0.667), 202602:22(-0.667)

## 结论
1. **候选确实有效** — Δ=+12.68pp, CI=+0.033>0, 通过晋升门控。不是采样噪声。
2. **收益结构集中** — 全部来自 Meta 题 (技巧性/元推理类), Non-Meta 净零。候选 skill 优化方向是"教模型处理 Meta 类问题"。
3. **初评高估** — 初评 Δ=+0.258 vs 重测 +0.127, 缩水 ~50%。主因是初评 base_pass 异常高 (0.455 vs S₀ 0.207), 可能 deadline 弃题口径问题, 非候选质量变化。重测口径可信 (base 对齐 S₀ cache)。
4. **采样噪声大** — k=3 单题 pass ∈{0,1/3,2/3,1}, stdev=0.21。但 71 题配对 CI 仍跨零上方, 信号真实。
5. **不急于改门控** — 候选有效, 缩水是初评口径问题 (deadline) 而非候选质量。门控逻辑保持。区分三问题: 候选质量(✅有效) / 测量噪声(k=3大但CI显著) / 选择策略(初评高估, deadline 口径需查)。

## 产物
- `outputs/flash_thinking_study_20261216/candidate_verify/verify_a650639fd7_v2/verify_report.json`
- `.../per_item_delta.json` (71题逐题 base/cand/delta)
- `.../report4.log` (四维报告全文)
- trace: `.../trace/verify_paired_{base,cand}.jsonl` (426 calls, max_tokens=32768)

关联: [[flash-rq1-abandon-bias-20261217]] (deadline 弃题偏差), [[flash-s0-baseline-k3-20261216]] (S₀基线)

---
name: run-e-v3-launch-20261207
description: Run E v3 Warm Restart 已启动 — SHA 56e4602, G₄=cbab480ae4, PID 4824, 5 iters, 150k cap
metadata:
  type: project
---

# Run E v3 Warm Restart — 启动记录

## 启动参数
- **启动时间**: 2026-12-07 16:12 CST
- **PID**: 4824
- **SHA**: 56e4602 (B11-patched evolver + timeout=120s + stall detection + crash protection)
- **v3 tree**: `/tmp/livemath-b11-v3-fixed`
- **运行目录**: `outputs/livemath_runE_v3_warm_20261207_161243/`

## Warm Restart 基线
- **init_skill**: G₄=cbab480ae4 (Iter2 OC TREE-BEST winner from v2, 1819 chars)
- **S₀ (最终L2基线)**: 68571cb2a6 (1018 chars, 独立冻结)
- **S₀ vs G₄**: 严格分离 — 不同 md5, 不同内容 (801 chars diff)
- **s0_cache**: v2 cache manifest 不匹配 (shuffle_seed) → 现场重算

## 实验配置
| 参数 | 值 |
|------|-----|
| iters | 5 |
| K (每轮候选数) | 4 |
| eval_k | 3 |
| train_n | 18 |
| n_parallel | 4 |
| expand_candidates | 2 |
| paired_rescore | ON |
| global_inherit | ON |
| dynamic_registry | ON |
| pool_filter | ON |
| facet_adaptive | ON |
| merge_prune | ON |
| rescue_on_reject | ON |
| veto_upper_bound | ON |
| facet_group_admit | ON |
| subset_admit | ON |

## 可靠性保护
| 保护 | 值 |
|------|-----|
| API timeout | 120s (was 600s in v2) |
| Stall detection 间隔 | 5 min |
| Stall stop 阈值 | 30 min 无 progress → save + stop |
| Crash catch-all | CRASH.log + best_skill_evolved.md + flush |
| gate_trace/budget flush | 10 个落盘点 (budget exhaust / stall / crash / per-iter / final) |

## 预算
- 累计上限: 150,000 calls (v2+v3)
- v2 已消耗: 29,250
- v3 可用: 120,750
- v3 当前: ~400 (S₀ precompute 进行中)

## 身份标注
- v2: 提前中止的历史实验 (1.4 轮)
- v3: 明确标注 Warm Restart, 不冒充无缝续跑
- 最终 L2: 原始 S₀ 为主要基线

## 参考
- v2 最终结果: [[run-e-v2-final-20261207]]
- B11 修复计划: `docs/` 下的 plan: scalable-jumping-kettle

---
name: run-e-v2-final-20261207
description: Run E v2 最终结果 — 1.4 轮完成，G₄=cbab480ae4，29250 API calls，进程停滞于 Iter2 HY
metadata:
  type: project
---

# Run E v2 最终结果 (2026-12-06 21:32 → 2026-12-07 15:35 CST)

## 实验配置
- SHA: cabf910 (B11 repair merged into experiment tree)
- 模式: paired_rescore + global_inherit + pool_filter + bootstrap
- 预算上限: 60,000 calls (授权 150k 累计但 v2 按原 60k 运行)
- Workers: 100, RPM=28, burst=2
- eval_k=3, iters=6

## 完成进度
- Iter 1: 3/3 分支完成 (OC, TP, HY)
- Iter 2: 2/4 分支完成 (OC, TP)，HY 诊断完成但 c4/c4 末评估停滞，MS 未开始
- 停止原因: API 请求停滞 (90s+ 0 RPM), worker 线程全部 futex_wait idle

## API 消耗
- 累计: 29,250 calls / 60,000
- 有效 RPM: ~22 (低于 28 上限，burst 模式 50/90s)
- 运行时间: 18.2h

## G 身份链 (严格证据)
```
G₀ = 68571cb2a6 (S₀, init_skill, 1017 chars) — baseline pass=0.221
G₁ = 987b015dfc (Iter1 OC TREE-BEST, 1532 chars) — d_global=+0.047
     ~~ Iter1 TP PROMOTE only (叶晋升, G 不变) ~~
     ~~ Iter1 TP 从未成为 G ~~
G₃ = d60bba73bf (Iter1 HY TREE-BEST, 1548 chars) — d_global=+0.038
     ~~ Iter2 OC KEEP-PARENT[COMPLETE] (叶竞争) ~~
G₄ = cbab480ae4 (Iter2 OC TREE-BEST, 1819 chars) — d_global=+0.056
     ~~ Iter2 TP PROMOTE only (叶晋升, G 不变) ~~
     ~~ Iter2 HY STALLED ~~
```

## 晋升事件摘要
| 事件 | 类型 | Δ | CI |
|------|------|-----|-----|
| Iter1 OC TREE-BEST | 全局晋升 | +0.085 | +0.028 |
| Iter1 TP PROMOTE | 仅叶晋升 | +0.070 | +0.009 |
| Iter1 HY TREE-BEST | 全局晋升 | +0.061 | +0.005 |
| Iter2 OC KEEP-PARENT+TREE-BEST | 全局晋升(无叶赢家) | +0.066 | +0.019 |
| Iter2 TP PROMOTE | 仅叶晋升 | +0.080 | +0.014 |

## 关键 Bug 发现
1. **Iter2 OC TREE-BEST 后 G 未正确锁定**: TP/HY batches 的 `incumbent_locked_hash = a8c220f82a` (OC cand#3)，而非新 G₄=cbab480ae4。原因: `best_skill` 在 OC TREE-BEST 后更新但 `_incumbent_locked_skill` 未被重新同步到下一 batch。
2. **gate_trace parent_hash 混淆**: `parent_hash` 存储的是 facet_edit 生成时的叶子模板 hash，而非 G 身份。应与 `paired_parent_hash` / `incumbent_locked_hash` 区分。
3. **API 请求停滞**: timeout=600s 导致慢服务端阻塞大量 worker。v3 修复: timeout→120s + stall detection.

## 备份状态
- 所有 G skill 文本: ✅ (G₀~G₄)
- gate_trace 全量: ✅ (27 entries)
- budget_ledger: ✅
- evolver_log (Iter1): ✅
- archive_iter1.json + tree_iter1.json: ✅
- run.log: ✅
- 备份目录: `/data/zhuldz/lunwen/outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/`

## 下一阶段
- Run E v3 Warm Restart from G₄=cbab480ae4 (cb60456, reliability fixes)
- 5 个完整新搜索轮次
- API 上限: 150k (含 v2 29k)
- 参见: [[run-e-v3-launch-20261207]]

# Evolver-AR 晋升规则落档 (2026-12-25 协议恢复)

**落档时间**: 2026-12-25 17:1x (AR1 Val53 评测进行中, **未查看 AR1 数值**)
**原定协议 (用户 2026-12-25 确认)**: Val53×3 总体准确率 **严格改善** (mean pass_rate > 父本点估计);
题级配对 95% CI **仅记录**, 不作硬门控.

## 1. 发现的问题 (代码层, 非仅措辞)

`scripts/flash_study/evolver_ar_stageD_eval.py` (阶段 D 评价脚本, 未提交, ?? 未跟踪) 原实现:

```python
promoted = (cand_strat["overall"]["mean"] > parent_strat["overall"]["mean"]
            and paired["ci_lower"] > 0)
"promotion_basis": "overall_mean_strict_gt_parent AND ci_lower>0"
```

→ 代码确实加了**未授权的硬门控** `ci_lower > 0` (原定规则无此条件).
报告措辞 "总体严格 > 父本 + CI>0" 与此实现一致, 属协议偏离, 不只是汇报措辞问题.

## 2. 修复 (2026-12-25 17:1x, 查看任何 AR1 数值之前)

- 移除 `and paired["ci_lower"] > 0`, 恢复为:
  `promoted = cand["overall"]["mean"] > parent["overall"]["mean"]` (点估计严格改善)
- `promotion_basis` → `"overall_mean_strict_gt_parent (paired 95% CI recorded, not a gate)"`
- 去掉 "无严格晋升 (CI 跨零)" 分支中的 CI 门控措辞; 晋升分支打印 CI 供记录
- 文件头 docstring 同步为恢复后规则
- 修复前 `py_compile` 通过; 脚本此前从未运行 (无 evolver_ar_stageD_report.json, AR1 评测仍在跑 25/53)
- 修复时 AR1 评测 (PID 25819) 运行中, 未中断; 未读 AR1 任何逐题结果

## 3. 生效后的判定 (供后续执行)

1. `python3 -I scripts/flash_study/evolver_ar_stageD_eval.py` (AR1_val53_32768.jsonl 写完后; 也可用 run_evolver_ar_stageD.sh 的配对段)
2. 报告: 总体/分层 (Meta27/Normal26) 准确率, 逐题配对 Δ, 95% CI (bootstrap 10000, seed42, n_pairs), 救回/回退题数, 截断率, token 消耗
3. 判定: `AR1 overall > parent overall` → 晋升 → 立即冻结 AR1 (sha 2071eb06, 6934B) → `bash scripts/flash_study/run_evolver_ar_stageE.sh outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR1.md AR1` (Test106×3); 否则保留父本, 不启动 Test106
4. Test106 诊断/结果不得反馈给候选编辑过程

## 4. 备注

- 历史 Evolver (stage1, evolver_ar_stageD 之外的 gate) 的晋升规则是 `ci_lower > 0` (dual_gate); 与本轮 Evolver-AR 协议不同, 勿混淆
- `verify_report4.py` / `verify_candidate.py` 中的 "CI > 0 (晋升标准)" 是旧 dual_gate 口径说明, 不用于本轮判定

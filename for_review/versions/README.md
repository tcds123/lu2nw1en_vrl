# versions/ — 历史版本溯源（占位说明）

> 2026-12-16 创建。旧文档引用了 `for_review/versions/livemath_runE/PROVENANCE.md`，该文件在两轮包重构中未被打包进 `for_review/`，原始内容只存在于记忆文件 `memory/run-e-v3-recovery-20261208.md` 与生产仓库历史中，**本包无法完整恢复**。

## 受影响引用（已在此登记，未改动正文历史记录）

| 文档 | 行 | 引用 |
|---|---|---|
| `docs/livemath-biweekly-report-20261215.md` | 29 | `for_review/versions/livemath_runE/PROVENANCE.md` |
| `process_evidence/issues/livemath_original_vs_redesign_20261209.md` | 5 | 同上 + `memory/run-e-v3-recovery-20261208.md` |

## 可替代的、包内存在的证据

- Run E 代码版本：`code/math/skill_evolver_math_e.py`、`code/math/tf_skill_optimizer_math.py`
- Run E v3 预算账本与归档：`results/livemath_v32/runE_v3_warm/run_data/`（`budget_ledger.json` n_requests 40250 / wall 91295.8s；`archive_iter1/iter2.json`；`gate_trace.jsonl`）
- 算法说明：`ALGORITHM_MATH.md`

**结论**：Run E 的可运行代码、结果产物和算法描述在本包内可核；唯"版本来源清单"这一元数据文件缺失，属不可恢复历史证据（已列入 RESEARCH_STATUS.md §证据限制与交付风险）。

# Stage 5 (APPS-Plus) — 只读在途快照（2026-12-16）

> **性质：只读归档，非候选冻结核心，不改不并入、不构成审查焦点。**
> 本目录是用户同日（2026-12-16 10:31–10:43 起）**并发进行中**的 Stage 5 APPS-Plus 研究工作的**只读快照**，原样复制自仓库 `docs/stage5_appsplus_*`（md/json）与两个小目录 `stage52/`、`acceptance_report/`，**字节未改、源文件未动**。目的是让审查者看到"冻结时点最新进展"，而非把在途工作当作已定论。

## 关键事实（来自其自身文档）
- Stage 5 自身结论为 **"离线 GO / 付费 NO-GO"**（见 `stage5_appsplus_prelaunch_acceptance_20261216.md`、`acceptance_report/`）。
- 本快照**未含**任何 Stage 5 未完成的生成运行、脚本 `scripts/stage5_*.py`、`diag_pro_*.py` 或新 memory 文件——这些仍在活跃修改，快照彼时易失且不属于本交付物。
- 本目录**不在** `MANIFEST.json` 的 `experiments` 索引内，不计入 34 实验；仅作 provenance。

## 未纳入项与原因
| 未纳入 | 原因 |
|---|---|
| `scripts/stage5_*.py`、`scripts/stage5_52_*.py` | 在途脚本，可能仍在变动；不属于研究结论，仅工程 |
| `scripts/diag_pro_*.py`、`diag_flash_native_thinking.py` | 诊断脚本，同上 |
| 新 memory 文件（`memory/livemath-stage-summary-20261216.md` 等） | 本任务外部产物，按"不擅自处理其他工作树修改"原则不并入 |
| Stage 5 实际生成运行产物 | 交付冻结时尚未完成（付费 NO-GO），无产物可纳入 |

如需完整在途脚本，以原仓库当前 HEAD 为准；本快照只保证冻结时点的文档级状态可见。

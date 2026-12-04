# P0 跨运行硬预算守卫 (#20, 2026-12-02, 0 API)

## 超范围对账 (实测, 逐目录求和)
- 5 个 live run 累计 **1,321 调用 / 3,647,980 tokens** (113635:295; 121518:141 中断; 123056/124308/124620 各 295)。
- 单次全量 = 295 / 822,874 tok (prompt 372,842 + completion 450,032)。旧稿"885/2.47M"低估已更正。

## 守卫实现
- `scripts/p0_budget_guard.py`: `BudgetGuard.reserve()` 在 fcntl 文件锁内先记账 (JSONL, fsync) 再放行; 计数≥cap 抛 `BudgetExceeded`; 账本跨运行累计。
- runner `scripts/p0_val395_s0_runner_v2.py`: `--run` 必须 `--budget-cap>0` 或 APPROVED `--budget-proposal`; 否则拒启。`run_one` 在 `_QB.chat_target` 前 `BUDGET.reserve(slot=val:<id>)`; `BudgetExceeded` 上抛不落 responses/。
- 账本: `outputs/rq3/p0_stage1_val395_s0/_budget/p0_stage1_val395_s0.jsonl`。

## 0 API 验证
- 单测: cap=3 第4次拒; 跨实例同账本计数一致。
- 端到端 monkeypatch chat_target: 非 --run=0调用; cap=0 调用前拒; cap=1 第1次真调、第2次调用前拒。全部 PASS。
- `--check` 通过; `--run` 无 cap 被拒。

## 复现
- finalize summary 新增 `*_sha_actual` 字段 (取自代码本体), 冻结基线自证 evaluator 版本。
- 见 `docs/phase2_issues_202611.md` #20。

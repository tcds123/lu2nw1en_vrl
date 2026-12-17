# review_followup/285be1c/285be1c-20261217-104509 — 第一轮离线复核

- 仓库提交：285be1cab67ef375591325609b35f72c047749ed（for-review-package）
- 研究期间 API 调用：0；训练：0；原始产物：未修改（只读）；Stage 5 隔离 jail 未修改
- 所有历史生成的程序都在 `/data/zhuldz/lunwen/outputs/stage5_appsplus_jail_20261216`
  chroot（chroot 到最小 python 环境，uid nobody，seccomp 禁网）里运行，从未在宿主机执行

## 运行命令（全部可复现）

```bash
cd /data/zhuldz/lunwen
RUN=review_followup/285be1c/285be1c-20261217-104509
python3 -I for_review/incoming/Astra/Claude_Code_Review_285be1c/verify_285be1c.py for_review > $RUN/results/replay.json
(cd for_review && python3 -I ../$RUN/scripts/audit.py > ../$RUN/results/audit_rerun.json)
(cd for_review && python3 -I ../$RUN/scripts/gate_mock.py > ../$RUN/results/gate_mock_rerun.json)
python3 -I $RUN/scripts/b1_contracts.py . > $RUN/results/b1_contracts.json
python3 -I $RUN/scripts/b2_fixtures.py > $RUN/results/b2_fixtures.json
python3 -I $RUN/tests/test_b2_fixtures.py
# B3：8 个分片并行重评 861 条记录（结果 results/b3_records.jsonl 已落盘，脚本支持断点续跑）
for i in 0 1 2 3 4 5 6 7; do B3_SHARD=$i B3_NSHARD=8 python3 -I $RUN/scripts/b3_replay.py & done; wait
python3 -I $RUN/scripts/b3_analyze.py > $RUN/results/b3_replay_analysis.json
python3 -I $RUN/scripts/b3_leave_one_out.py > $RUN/results/b3_leave_one_out.json
python3 -I $RUN/scripts/c1_strata.py > $RUN/results/c1_strata_recompute.json
python3 -I $RUN/scripts/c2_runf_sim.py
```

## 目录

| 路径 | 内容 |
|---|---|
| `manifest.json` | 输入/脚本/结果 SHA-256、jail、依赖 |
| `scripts/verify` | 评审包原脚本拷贝（未改）`audit.py`, `gate_mock.py` |
| `scripts/b1_contracts.py` → `results/b1_contracts.json` | 21 道特殊题契约恢复 |
| `scripts/isolated_eval.py` | Stage 5 jail 执行适配器 |
| `scripts/b2_fixtures.py` → `results/b2_fixtures.json` | 31 个脱敏夹具 × 4 种判题器 |
| `scripts/b3_replay.py` → `results/b3_records.jsonl` | 4059 条（861 记录 × 4 判题器 + native 复现） |
| `scripts/b3_analyze.py` → `results/b3_replay_analysis.json` | R0/R2/R3 重放轨迹 |
| `scripts/b3_leave_one_out.py` → `results/b3_leave_one_out.json` | 单题敏感性 |
| `scripts/c1_strata.py` → `results/c1_strata_recompute.json` | 六臂共同集分层 |
| `scripts/c2_runf_sim.py` → `results/c2_runf_simulation.json` | Run F 核验 + 合成选择模拟 |
| `results/` | 全部输出 |
| `suggested_edits/` | README/EXPERIMENTS 独立 diff |
| `report.md` | 研究报告（交付 1–7） |

## 关键结论（首页三问）

1. **评分能否识别接口行为变化？** 能识别，但历史 selection_eval **根本没有用接口判题器**：861 条
   记录的存储分与 native stdin/stdout 判题器 jail 重放 4059/4059 一致（native 结果=存储 hard）。
   在 21 道类/函数题上原生判题只通过 1/861（GLM step11 q4003，且是 stdin 读括号列表的 `solve()`，
   不是 Solution 类方法）。在 D5 契约 harness 下 21 题通过数上升到 76/861（16 个不同 id），
   在 appsplus_eval_v2 下 213/861（28 个不同 id）——判题协议确实能把接口能力的变化读出来。
2. **固定回答重判能否改变赢家？** 部分改变。保持 78 题存储分不变，仅把 21 题换成 D5 契约分：
   GLM 接受序列由 [1,3,4,8,9,15] 变为 [4,8,9,15]（最佳仍 step 15，首次分歧 step 1）；
   Pro 由 [1,2,8] 变为 [1,2,3]（最佳由 step 8 变为 step 3，首次分歧 step 3）。
   在 v2 判题下 GLM 最佳变为 step 18（接受 [9,15,18]）、Pro 为 step 3；v2 的赢家对单题敏感
   （去掉 4299 或 737 分数时 GLM 回到 step 15）。见 §B3。
3. **下一笔预算最值得验证什么？** 见报告 §7 的单实验申请（GLM 函数题显式签名生成要求 +
   契约判题，固定回答对比；不合并其他变量）。

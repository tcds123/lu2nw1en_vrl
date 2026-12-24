# Mini Benchmark 协议 (Stage 5 APPS-Plus，20261223 起草，Test 四臂完成前冻结)

目的：从 2,765 道 Test 题中构造一个尽量小而可靠的小型代理评测集，用于日常 Skill 迭代
（快速方向判断），并保留一个与 dev 不相交的 verify 集与最终全量 Test 评测衔接。
**不根据任何子集是否有利于 Evolver 筛选题目**；只用与「被评 skill」无关的固定分层变量。

## 1. 数据与可用结果

- 全量 Test：`data/appsplus_seed42_boltonsplit/test/items.json`（2765 题，字段 `id, question, raw_solution, test_code, difficulty`，difficulty 全为 interview；无平台/来源字段）。
- 已完成四臂逐题结果（正式 Test 协议，`outputs/stage5_formal_20261219/TEST_EVAL/result_<arm>.json`）：
  S0（1607/2765 = 0.5812）、A1（1591/2765 = 0.5754）、A0（完成中）、SkillOpt（完成中）。
- 工具：`scripts/stage5_mini_stats.py`（统计函数 + CLI）、`scripts/stage5_mini_design_study.py`（设计研究）、
  `scripts/stage5_mini_benchmark.py`（validate/export）、`scripts/stage5_mini_eval.py`（任意新 Skill 的小型评测入口，**不提前调用 API**）。

## 2. 候选设计（分层抽样，比例分配）

所有分层变量都在全量 Test 上定义清晰、与技能无关或只依赖**协议规定的参照臂 S0**：

| 设计 | 分层变量 | 层数 |
|---|---|---|
| meta_ql_sl | (ql, sl) | 12 |
| meta_listed_ql_sl | (listed, ql, sl) | 23 |
| s0_ql_sl | (S0 hard, ql, sl) | 23 |
| s0_listed_bigmod | (S0 hard, listed, bigmod) | 8 |
| s0_listed | (S0 hard, listed) | 4 |
| s0_x_meta | (S0 hard, listed, ql, sl) | 45 |
| s0_only | (S0 hard) | 2 |

其中 ql = question 长度桶（<1000/<1800/<2800/≥2800 字符），sl = raw_solution 长度桶（<800/<2000/≥2000），
listed = 题干是否多测例（含 "t test cases"/"first line contains t" 等），bigmod = 是否提到 10^9+7/1000000007。

## 3. 评估指标与初始判据（与用户要求一致）

对每个规模 N∈{200,300,400,500,800}、每种设计做 R=300 次重复分层抽样（seed=20261223），每一对可用臂 (A,B)：
- p90 |配对净收益估计误差| = p90(|g(sub) − g(full)|)，g = mean(B−A)（即 rescue − regression 的比例差，单位 pp）。
- 方向一致率：子集符号与全量符号一致的比例，仅对「明确不同」的配对（|g(full)| ≥ 3pp）作为判据；
  对 |g(full)| < 3pp 的配对只报告不判定（如 S0 vs A1 全量差 −0.58pp，方向无意义）。

**判据（Test 结果前写死）**：选「在 N=400 时 worst-pair p90 最小」的设计（tie → 层数少）；
然后在 {200,300,400,500,800} 中取满足「所有可用配对 p90 误差 ≤ 3pp 且明确不同配对方向一致率 ≥ 90%」的最小 N。
若无 N 满足，则如实报告并以 N=800 作为 dev，同时把未满足的配对写进报告。

注意：Test 只有 4 个臂，实际出现的「明确不同配对」可能是 SkillOpt vs 其余臂；如四臂间差异都 <3pp，
则方向一致率判据无样本，报告中将如实说明仅 p90 误差判据生效。

## 4. 数据切分与使用边界

- 冻结后从小型集里再切出互不相交的 **dev** 与 **verify**（按同一分层的确定性种子拆分，verify 约 30%），
  每日迭代只看 dev；只有「明显可靠」的候选才进 verify；最终确认用全量 Test 或 verify 之后的正式评测。
- 在 build 阶段用到的 S0/A1/A0/SkillOpt 结果只用于**验证**代理集保真度，不用于挑题。
- Mini Benchmark 的 qid 与全量 Test 同源但已冻结 qid 列表；任何后续新 Skill 的小型评测只能用冻结文件。

## 5. 出口

- `outputs/stage5_mini_benchmark/validation_report.json` — 全部设计×规模的验证数字。
- `outputs/stage5_mini_benchmark/mini_*_qids.json` / `mini_*_items.json` — 冻结 qid 与完整题目数据（id/question/raw_solution/test_code）。
- `outputs/stage5_mini_benchmark/FREEZE_MANIFEST.json` — 所有产物的 sha256。
- `outputs/stage5_mini_benchmark/MINI_BENCHMARK_SPEC.md` — 冻结设计与最终数字。

## 6. 执行流程 (全自动脚本)

四臂 Test 完成后由 `scripts/stage5_mini_all4.sh` 依次执行：

```bash
python3 scripts/stage5_mini_benchmark.py validate --r 300   # validation_report.json
python3 scripts/stage5_mini_freeze.py                         # mini_final/ mini_dev/ mini_verify/ + FREEZE_MANIFEST + SPEC
python3 scripts/stage5_mini_representation.py                 # representation_report.json
python3 scripts/stage5_mini_report.py                         # docs/mini_benchmark_report.md
```

不修改任何算法 / Skill / 评测口径；不发起新的 Test 评测；mini 验证只用已提交的四臂结果。

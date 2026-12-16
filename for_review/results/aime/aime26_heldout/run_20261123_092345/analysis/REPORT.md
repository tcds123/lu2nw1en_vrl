# 运行分析报告 — `run_20261123_092345`

生成时间: 由 analyze_run.py 离线生成 (不改动任何原始日志)

## 2. 最终评测 (多 seed)

### 评测 `aime25` (30 题; args: eval_k=8 seeds=3)

| skill | mean_pass | seeds | 逐 seed | Δvs S0 | 逐 seed Δ | 失败类型 |
|---|---|---|---|---|---|---|
| s0 | 68.5% | 3 | 69.2% 65.8% 70.4% | — | — | {"correct": 493, "wrong_answer": 166, "truncated": 61} |
| best_skill_evolved | 71.1% | 3 | 72.1% 69.2% 72.1% | +0.026 | +0.029,+0.033,+0.017 | {"correct": 512, "wrong_answer": 150, "truncated": 58} |

- `best_skill_evolved` vs s0: 救回 5 题 ['17', '18', '23', '28', '9']; 弄坏 1 题 ['27']

| skill | correct | truncated | wrong_answer |
|---|---|---|---|
| s0 | 493 | 61 | 166 |
| best_skill_evolved | 512 | 58 | 150 |

## 3. API 调用
- 未找到 trace/ 目录 (可能 TRACE_DIR=off 或在旧版本运行)。

## 4. 方向提示 (由上面的数字直接推出, 供后续决策)

- 未发现明显异常信号; 按上面表格判断哪类改法/哪类失败最值得继续投入。


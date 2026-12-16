# 运行分析报告 — `run_20261120_101748`

生成时间: 由 analyze_run.py 离线生成 (不改动任何原始日志)

## 2. 最终评测 (多 seed)

### 评测 `aime25` (30 题; args: eval_k=8 seeds=3)

| skill | mean_pass | seeds | 逐 seed | Δvs S0 | 逐 seed Δ | 失败类型 |
|---|---|---|---|---|---|---|
| s0 | 59.3% | 3 | 62.9% 58.8% 56.2% | — | — | {"correct": 427, "wrong_answer": 212, "truncated": 81} |
| best_skill_evolved | 61.3% | 3 | 62.9% 59.6% 61.3% | +0.019 | +0.000,+0.008,+0.050 | {"correct": 441, "wrong_answer": 212, "truncated": 67} |

- `best_skill_evolved` vs s0: 救回 3 题 ['17', '23', '9']; 弄坏 3 题 ['10', '11', '8']

| skill | correct | truncated | wrong_answer |
|---|---|---|---|
| s0 | 427 | 81 | 212 |
| best_skill_evolved | 441 | 67 | 212 |

## 3. API 调用 (来自调用级 trace)

| stage | calls | ok | failed | 截断 | 截断率 | 重试 | 平均思考字符 | p50 s | p90 s | prompt tok | completion tok |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aime25_best_skill_evolved | 720 | 720 | 0 | 67 | 9.3% | 0 | 0.0 | 59.98 | 147.49 | 345984 | 2524557 |
| aime25_s0 | 720 | 720 | 0 | 81 | 11.2% | 0 | 0.0 | 61.29 | 146.99 | 306384 | 2506378 |

- 平均输出 3494 tokens/次调用 (含思考): 用此估算成本。

## 4. 方向提示 (由上面的数字直接推出, 供后续决策)

- 截断 148/1440 次 (finish_reason=length): 输出预算不足, 增大 B_MAX_COMPLETION_TOKENS (按次计费的套餐下这是免费的分数提升)。


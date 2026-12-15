# DeepSeek-V4-Pro 在 LiveMath 上的 S₀ 复现 (2026-12-14)

> 并行任务（与 Thinking 根因排查分离）。用户要求：Pro 在 LiveMath 数据集上复现，Non-thinking。

## 背景核对
- 此前 `outputs/rq3/deepseek-v4-pro/` 全部是 **APPS-Plus**（`appsplus_capped_seed42`），**不是 LiveMath**。
- LiveMath 历史跑只有 **DeepSeek-V3.2**（runE 等）。**Pro 从未在 LiveMath 上跑过**。
- 本轮首次补做。

## 协议
- 数据集: `livemathematicianbench_1-3-6_seed42`, val53 + train18 = select71
- 模型: deepseek-v4-pro @ llm-openai-api
- 参数: `chat_template_kwargs: {enable_thinking: false}`, max_tokens=16384, T=0, 非流式
- 评分: 单次 em（严格全对），`math_evaluate` 抽取标签
- 脚本: `scripts/runF_pro_thinking_probe.py`（val53, no_think）+ `/tmp/pro_train18.py`

## 结果
| 子集 | n | em=1 | pass | 截断(length) |
|---|---:|---:|---:|---:|
| val53 | 53 | 14 | **0.2642** | 0 |
| train18 | 18 | 2 | 0.1111 | 0 |
| **select71** | 71 | 16 | **0.2254** | **0** |

**Pro 在 LiveMath 上正常作答，0 截断，全部 finish=stop。**

## 与 GLM-5.2 同口径对比（均 Non-thinking）
| 模型 | val53 | train18 | select71 | 口径 |
|---|---:|---:|---:|---|
| GLM-5.2 | 0.2138 | 0.1111 | 0.1878 | mean_pass (k=3) |
| **Pro** | **0.2642** | 0.1111 | **0.2254** | 单次 em（更严） |

**口径注意**: GLM 是 k=3 mean_pass（部分对算分），Pro 是单次严格 em（全对才算）。**Pro 用更严口径仍 ≥ GLM**，说明 Pro 在 LiveMath 上表现不弱于 GLM。

## 关键含义
- **LiveMath 有可复现的健康基线**: Pro(0.2254 em) / GLM(0.1878 mean_pass)，两者都 Non-thinking、能完整作答。
- 与 Thinking 模式的对比: 同 3 题 Pro/GLM Non-thinking 都秒答，而 GLM/Flash Thinking 16K/32K 全截断——**LiveMath 上非零分数目前只能从 Non-thinking 拿到**。
- Pro 可作为第二个可用科研 Solver（此前只有 GLM 有 LiveMath 数据）。

## 证据
- `outputs/xmodel/pro_livemath_s0_72_20261214.jsonl` (val53)
- `outputs/xmodel/pro_livemath_s0_train18_20261214.jsonl` (train18)

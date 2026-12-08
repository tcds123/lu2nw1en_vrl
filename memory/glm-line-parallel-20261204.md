# GLM 线并行推进 — 流式修复 + S₀ Train785/Val394 (2026-12-04)

> 用户 2026-12-04 周末指令 §二: 立即恢复 GLM, 不等待 Pro; B/C 流式解决 API 长尾; 完成 Train785/Val394 S₀; 构建自身失败池; then SkillOpt + net_gate Evolver。
> 硬约束同 Pro 账本: 不覆盖历史; 不用 Test; 不缩规模; 不擅增预算。

## B/C 流式修复 (用户批准方案)
- 根因 (#168): GLM-5.2 长思考题非流式下服务端整段 flush → 客户端 read 空闲超时 (>300s) → 批量转 infra。
- 修复: `scripts/qwen_stream_patch.py` 纯传输层 — 把 HTTP 响应从"等整 JSON"改为"边收 SSE 边累积", 再拼回与非流式完全同形的 chat.completion JSON。模型/解码/温度/thinking/max_tokens 全不动 → 输出分布等价。
- 等价性 Mock: `scripts/mock_stream_patch.py` 13/13 PASS (content 拼接/finish/usage/reasoning/空块必抛错/HTTP 错误透传/install 幂等/非流式透传)。
- 优先级: 流式 16384 (默认); 若 16384 持续不可用 → 流式 8192 (`--max-tokens 8192`)。统一该模型全部实验臂。

## 实端点探针 (2026-12-04, 用户批准后)
- 探针题 4367: 流式 16384 OK, hard=1, agent_ok=True, latency 87s, completion 2882 tok, HTTP attempts 2 (1 retry, 成功)。
- 探针题 362: **发现测量 bug** — 流式下跑到 471s, completion_tokens=16384(=cap), response 空,
  `fail_reason=EmptyCode: extraction failed` 但 `agent_ok=True, pass_rate=-3.0, hard=0`。
  即 cap 截断 → 空内容, 却被当成"模型解错"记成合法失败 → 会污染失败池、虚增 regress。
- 落盘: `outputs/rq3/glm-5.2-s0-v2/probe_16384/`。

## 截断捕获补丁 (2026-12-04, 解决 362 bug)
- 根因: `run_one` (只读生产代码) 只返回 (text, usage); usage 无 finish_reason; run_one 截断空内容
  → EmptyCode 却 agent_ok=True pass=-3.0。
- 修复: `scripts/trunc_capture_patch.py` 包最内圈 `_post_chat_completion`, 线程本地记录每响应
  `{finish_reason, usage}`。runner (`rq3_a`/`rq3_b`) 在 run_one 前后 reset/last(), 把
  `finish_reason / resp_completion_tokens / suspected_truncation` 写进 call_log 行, 并在 summary 列
  `suspected_truncation_ids`。
- 判定: `finish_reason=="length"` 或 `completion_tokens>=max_tokens` → suspected_truncation=True。
  **不进合法失败池**, 须人工裁定 (重跑更大 cap? 网关 content 截断?)。不改 run_one / 判定契约, 不动模型参数。
- 同时修正 attempts 计数: 旧"进程内取差"在并发下串号 → 改**线程本地**计数 (run_one 与 worker 同线程, 精确)。
- Mock: trunc_capture 4/4 PASS; stream patch 13/13 PASS。

## 数据口径
- split = **boltonsplit** (与 Pro 同: train 785 / val 394 (valid 390 + infra 4) / test 2765)。
- 旧 GLM v1 cache (capped_seed42, 80/100 题, 缺 evidence 字段) **不能**作 net_gate cache → 须全量重评。
- 复用: 从 v1 合法题 seed (与 Pro valid 题集交集): train 54 题, val 65 题 (agent_ok=True 才 seed; infra 不 seed 会重评)。seed 文件 `outputs/rq3/glm-5.2-s0-v2/seed_{train,val}_legal.json`。
- 待评: train 731 + val 329 = **1060 调用** (不含 retry)。

## runner 改动 (rq3_a_s0_train.py / rq3_b_eval_val.py)
- `--stream 1` 走流式 (纯传输层, 计数包最外层)。
- 默认从已有 cache 复用合法 agent_ok=True 题 (不重烧), 只评缺失/infra 题; `--seed-cache` 显式 seed 文件。
- 逐题原子落盘 (全量也落 → 断点可续)。
- SPLIT_DIR 改 boltonsplit (原 capped_seed42 仅 80 train)。

## S₀ runner 启动计划
1. train785 流式16384 workers=2 rpm=8 → `outputs/rq3/glm-5.2-s0-v2/`。
2. val394 流式16384 workers=2 rpm=8。
3. `scripts/glm_s0_finalize.py` 整成 evolver `--s0_cache_train` (dict, agent_ok滤净) / `--s0_cache_val` (list)。
4. 下游: SkillOpt 公平协议 → net_gate Evolver (`scripts/xmodel_evolver_glm_launch.py`)。

## 共享网关调度
- 与 Pro (PID 35094, Iter3) 共享 http gateway。Pro 现在是 interview 阶段 (gating 谷), 可并行低并发 GLM (workers 2 / rpm 8)。若 429 连发 → 降 workers/rpm 或等 Pro 进入 gating 后错峰。

## 产物
- seed: `outputs/rq3/glm-5.2-s0-v2/seed_{train,val}_legal.json`
- finalize: `scripts/glm_s0_finalize.py`
- launcher: `scripts/xmodel_evolver_glm_launch.py` (net_gate 1 + skip_test 1 + 流式)

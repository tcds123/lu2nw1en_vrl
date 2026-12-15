# Flash (deepseek_v4) Thinking 实测确认 + Solver 链路修复 (2026-12-14)

> 结论先行: **Flash 的 Thinking 真实可用**, 此前"Flash Thinking 全截断 = 模型推理太长"的定性**错误**——
> 根因是**错误的开思考字段 + 非流式**, 模型根本没进入 thinking 模式。修好后 Thinking 真实流出、可结束、可评分。

## 1. 决定性发现: 字段写错

集团 Flash 实际是路由 `deepseek-v4-flash` → 网关回显 `model=deepseek_v4` (llm-openai-api 前缀,
`max_context=128000, max_output=32768`)。此前所有"Flash Thinking"实验用的是:
- 顶层 `reasoning_effort: 5` (非 OpenAI 合法档位 low/medium/high, 更无 max)
- `chat_template_kwargs: {"thinking": true}` / `{"enable_thinking": true}`

**实测 (同一题、同预算、温度 0): 上述写法全部被静默忽略**, 模型走普通内容生成。

| 写法 | `reasoning` 字段 | 结论 |
|---|---|---|
| 无 | 空 | 不思考 |
| `reasoning_effort: low/high/max` | 空 | **被忽略** |
| `chat_template_kwargs.enable_thinking: true` | 空 | **被忽略** |
| `chat_template_kwargs.enable_thinking + reasoning_effort` | 空 | **被忽略** |
| **`thinking: {"type": "enabled"}`** | **非空 (798~3749 tok)** | **真思考** ✅ |
| `thinking: {"type": "disabled"}` | 空 | 关思考 ✅ (开关生效) |

→ 与 glm-5.2 同结论: **真正开关是 OpenAI 风格 `thinking.type`**; 集团 `configs` 里 GLM 的
`extra_body.chat_template_kwargs.thinking=False` 是**误导性**写法 (网关忽略, 靠后端模板默认关思考)。

## 2. 第二个阻塞: 该部署必须流式

非流式方式在 `deepseek_v4` 上不可用 (非流式请求不返回结果 / 要打满才出)。必须 `stream:true` 并由客户端
聚合 SSE: `delta.reasoning_content` → reasoning, `delta.content` → content, 末尾 `usage` 带
`reasoning_tokens`。`qwen_backend._post_chat_completion` 强制 `stream:False` 且自身 `json.loads`,
SSE 文本到达前就抛 "non-JSON response"。

## 3. 真实 LiveMath 定理题 (S₀ + deepseek_v4, `thinking:{type:enabled}`, 16K/32K)

| qid | 预算 | finish | ct | reason_chars | em | 说明 |
|---|---|---:|---|---:|---:|---|
| 202512:25 | 16384 | **stop** | 8927 | 38034 | **1** | 出 `<answer>D</answer>` ✅ |
| 202602:10 | 16384 | **stop** | 15176 | 54520 | 0 | 出 D (gold C)|
| 202602:41 | 16384 | length | 16384 | 63981 | 0 | 最难题打满 |
| 202512:25 | 32768 | **stop** | 9837 | 41671 | **1** | ✅ |
| 202602:10 | 32768 | **stop** | 14801 | 54299 | 0 | |
| 202602:41 | 32768 | length | 32768 | 126152 | 0 | 推理 12.6万字符 |

同题 measured **思考时间** 120-330s; 短题 9k-15k token 内 stop, 最难题 32K 仍不够。
对照组 (旧写法 `chat_template_kwargs.thinking`) 同题 3/3 全截断 32K → **证实此前"全截断"是字段 bug**。

## 4. Solver 链路修复 (代码)

| 位置 | 问题 | 修复 |
|---|---|---|
| `scripts/flash_thinking_patch.py` (新) | — | 出站注入 `thinking:{type:enabled}` + `stream:true` + 直接 urllib POST (绕开原始 `_post` 的 json.loads) + SSE 聚合; 不改温度/模型/预算 |
| `runf_lib/tf_global_v2_math.run_one` | 只认 `reasoning_content`, Flash 用 `reasoning` 字段 | 双字段 `reasoning_content‖reasoning‖reasoning_text`; 记录 `n_reason_chars/n_completion_tokens` |
| 启动器 | GLM 的 `AIGC-USER` 取错 (glm-5.2 的 `aigc_user` 为空 → 启动器回退 "zhuldz"; 而 config 用 "midea") | Flash 用 header `AIGC-USER: zhuldz` 实测 200 |

端到端 `run_one` (经 patch) 实测: pass_rate=1.0, finish=stop, `reasoning_chars=38841`, content `<answer>D</answer>` 正确, 中文推理正常。

## 5. S₀ 全量 (select71 × k5, 32K, Flash+Thinking) — 进行中

预热证据 (前 5 题): 每题单样本 12-30k token, ~9k-200s+/样本, 部分截断。
→ **成本极高**, 影响三臂规模决策 (见 `memory/xflash-three-arm-launch-20261214.md`)。

## 6. 纠正的历史结论

- `docs/flash_thinking_rootcause_20261214.md` 中"根因=模型推理长度 >> 预算" **仅对旧字段下成立, 应视为字段 bug 的直接后果, 不是模型行为结论**。
- `docs/glm_thinking_on_validation_20261214.md` 的 GLM `enable_thinking:true` "生效" 结论依据的是非流式 + reasoning chars, 未区分字段; 需以 `thinking.type` 重测 (本文件 §1 对 Flash 已定)。

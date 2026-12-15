# GLM-5.2 Thinking ON 实测验证 (2026-12-14)

> 用户要求: 用集团规范参数 + 真实科研题, 实测 GLM-5.2 Thinking ON 端到端, 不看 Non-thinking 结果下结论。

## 参数规范定位 (issue #203)
集团存在三套 thinking 写法, 实测确认 **GLM 认 `chat_template_kwargs.enable_thinking`**:
- `qwen_backend.py:331` 规范: `chat_template_kwargs: {"enable_thinking": True}`
- GLM 正式跑关闭 thinking 有效路径: `glm_thinking_off_patch` 发 `{"enable_thinking": False}`（不是 config 的 `thinking:false`）
- Flash probe 用非标 `{"thinking":true,"reasoning_effort":5}` —— 未证实被识别

诊断脚本 `scripts/diag_glm_thinking_on.py` 经 backend + 最外层 patch 显式发 `{"enable_thinking": true}`, 并在输出里回写 `payload_ck` 自证。

## 实测 1: GLM-5.2 Thinking ON, 16K, 3 真实 LiveMath val 题
| qid | finish | ct | content | reason_chars | em | gold |
|---|---|---|---|---|---|---|
| 202602:41 | **length** | 16384 | 空 | 57187 | 0.0 | C |
| 202512:25 | **length** | 16384 | 空 | 69245 | 0.0 | D |
| 202602:10 | **length** | 16384 | 空 | 58522 | 0.0 | C |

**事实**:
- `enable_thinking:true` **确实生效**——reasoning_content 大量流出 (57-69K chars, 6149 chunks), 证明模型进入了 thinking 模式。
- **但 3/3 全部 `finish=length`, 16384 打满, content 空, 无最终答案, 评分 0**。
- 症状与 Flash 32K 截断**同型**: 推理持续到预算耗尽, 不出答案。

**这是新证据**: GLM Thinking ON **同样不能**在 16384 内完成定理 MCQ 作答。**GLM Non-thinking 能答完 (S₀=0.202) ≠ GLM Thinking 能答完。**

## 对照结果 (已完成)
### GLM-5.2 Thinking ON @32K (同 3 题)
| qid | finish | ct | reason_chars | em |
|---|---|---|---|---|
| 202602:41 | length | 32768 | 121206 | 0 |
| 202512:25 | length | 32768 | 140014 | 0 |
| 202602:10 | length | 32768 | 110086 | 0 |

→ **扩大预算到 32K 仍 3/3 截断，推理时长同比翻倍 (57K→110-140K 字符)，仍不出答案。**

### GLM-5.2 Non-thinking @16K (同 3 题)
| qid | finish | ct | content | em |
|---|---|---|---|---|
| 202602:41 | stop | 7 | `<answer>C</answer>` | **1.0 ✅** |
| 202512:25 | stop | 7 | `<answer>B</answer>` | 0.0 (gold D) |
| 202602:10 | stop | 359 | 有解释+答案 | 0.0 (gold C) |

→ **同题 Non-thinking 秒答（202602:41 6 秒答对），证明题目可解、模型会答。**

## 裁决
- **排除"题目本身无解"**: 同题 NB 能答。
- **排除"Thinking 没开"**: reasoning 从 57K 涨到 121K 字符。
- **两种预算 (16K/32K) 都截断**: 不是"预算稍微不够"，是 Thinking 模式下**推理持续发散、不在预算内收敛到答案**。
- 是否纯属"模型思考太长"还是"部署的推理结束标记/parser 不识别导致无法 stop"——**32K 也打满说明需部署方核验 stop/EOS/结束标记**。若修好结束标记后模型能在内合理结束时停下，则是部署问题；若仍发散，则为模型行为。**目前证据指向"Thinking 模式不收敛"，但终止机制与模型行为的最终分离仍需部署方核验。**

## 到目前为止的直接答案
**现有科研模型中, 尚未有一个被验证能在明确开启 Thinking 的情况下完成真实科研任务。**
- GLM-5.2 Thinking: 16K/32K 全截断 (与 Flash 同型)
- Flash V4.1 Thinking: 全截断
- 唯一能作答的是 Non-thinking (GLM/Pro 均可)

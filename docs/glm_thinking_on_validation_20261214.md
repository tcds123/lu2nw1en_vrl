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

## 待判: 预算不足 vs 终止异常 (对照进行中)
- 同 3 题 GLM Thinking ON @32K: 看是否在更大预算内收敛出答案。
  - 若收敛 → 是**预算问题**（模型思考长, 需更大预算）。
  - 若仍 length → 疑似**终止/parser 异常**（推理无法自行结束）。
- 同 3 题 GLM Non-thinking @16K: 确认这几题本可答（排除题目本身无解）。

## 到目前为止的直接答案
**现有科研模型中, 尚未有一个被验证能在明确开启 Thinking 的情况下完成真实科研任务。** GLM-5.2 Thinking ON 实测在 16K 全截断（与 Flash 同型）。是否只是预算问题待 32K 对照裁决。

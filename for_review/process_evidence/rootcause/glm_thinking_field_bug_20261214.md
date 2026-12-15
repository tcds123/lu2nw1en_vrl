# GLM-5.2 Thinking 字段名错误 — 根因定位 (2026-12-14)

> **推翻此前"Thinking 不可用"结论的关键发现。**

## 起因
用户质疑: "Claude Code 里 GLM thinking 好好的, 为什么科研 Solver 里 thinking 就打满截断?"

## 关键对照
- **Claude Code 切 GLM**: `ccr-glm` 配置 → `aimp-glm/v1/chat/completions` + `glm-5.2`, Router.think 正常.
  即 Claude Code 用 **同一 Chat Completions 接口、同一模型** 跑 thinking 正常.
- **科研脚本**: 也用 aimp-glm/v1/chat/completions + glm-5.2, 但 **thinking 打满截断**.

→ 同一接口同一模型, 差异只在**请求体 thinking 字段的写法**.

## 决定性实验 (简单题验证字段生效)
同一 GLM-5.2 @ aimp-glm/v1/chat/completions, 只改 thinking 字段:

| 变体 | thinking 字段 | finish | completion_tokens | 解读 |
|---|---|---|---:|---|
| A 不带 | (无) | stop | 33 | 不思考 |
| B `chat_template_kwargs.enable_thinking:true` | | stop | **33** | **与 A 完全相同 → 该字段 GLM 不认, 未生效!** |
| C `thinking:{type:"enabled"}` | | stop | **130** | **真思考 (ct 4×), 正常 stop** |
| D `reasoning_effort:"high"` | | stop | **130** | **真思考, 正常 stop** |

## 根因
**`chat_template_kwargs.enable_thinking` 对 GLM-5.2 无效**（A==B）。之前所有"GLM Thinking"实验用的都是这个无效字段:
- 模型没进入真 thinking, 但仍在生成长篇正文(被当成 reasoning_content 输出)
- 于是打满 16K/32K 仍无最终答案 → 误判为"thinking 发散截断"

**真正的 thinking 字段是 `thinking:{type:"enabled"}`（或 `reasoning_effort`）**, 用它能正常思考并 stop 出答案。

## 影响
- 之前"Flash/GLM Thinking 全截断→Thinking 不可用"的结论 **作废**。
- 需用正确字段重新验证 Thinking 在真实科研题上是否可用。

## 待验证
用 `thinking:{type:"enabled"}` 在 3 道真实 LiveMath 题上跑 (进行中, `outputs/xmodel/...`), 看:
- 是否 finish=stop + 有 content 最终答案
- em 是否正确
- token 消耗

## 注意
- Flash 是否同样认 `thinking:{type:"enabled"}` 需单独测 (Flash 走 volcengine 部署, 字段可能不同)。
- backend 代码 `qwen_backend.py:330` 写死 `chat_template_kwargs.enable_thinking` — 若确认 GLM 用 `thinking:type`, 需改 backend 或 launcher。

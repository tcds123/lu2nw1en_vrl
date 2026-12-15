# Flash Thinking 根因研究 (2026-12-14, 受控 API 对照)

## 本轮冻结协议（用户批准）

以下历史对照不等同于本轮严格消融，不能单独排除服务商模板、参数映射或解析。新对照固定 `202601:45`、`202512:51`（select，shuffle=0），32K、温度 0.3、流式：A/B 仅差 Skill 注入；B/C 仅差作答要求；B/D 仅差 Thinking 配置，D 显式顶层 `reasoning_effort: "none"` 和 `chat_template_kwargs: {"thinking": false}`。两题各四组，另有同输入、同 2048-token 预算的 Optimizer ON/OFF，共 10 个生成请求，无自动重试。与 GLM 并行时 Flash 最多一个在途请求，遇异常暂停；不跑完整进化或 test106。

## 本轮实测结果（覆盖下方历史推断）

10/10 HTTP 200 并收到 `[DONE]`；0 次重试，264,279 completion tokens，逐请求耗时合计约 2h24m。所有 SSE 的 `reasoning_content`、`content`、usage、finish_reason 与旧聚合器一致；同一个公开 model alias 与 vLLM fingerprint 仅证明同一报告标识，不证明模型权重或服务端内部处理。原始 SSE、到达时间、请求和结果完整保存在 `outputs/xmodel/flash_rootcause_20261214_abcd/`。

| 条件（两题） | 可评分作答／正确 | 单次输出 tokens | 观测 |
|---|---:|---:|---|
| A 无 Skill | 0/2 / 0/2 | 32768 | `length`，仅 reasoning 字段 |
| B S₀ 原指令 | 0/2 / 0/2 | 32768 | 同 A |
| C 不要求完整证明 | 0/2 / 0/2 | 32768 | 同 A |
| D 显式请求关闭 Thinking | 0/2 / 0/2 | 32768 | `length`，推理式正文进入 content；首正文 1.365 s / 4.326 s，不是首个答案 |

8 次 Solver 请求都没有最终标签到达。`202512:51-B` 的 reasoning 确有一次正确标签 `<answer>B</answer>`，位于「最终输出应包含……但再确认」的上下文，之后继续推理直到截断；不算最终答案，不能支持客户端吞答案。另有 D 推测选项后仍继续推理。

| 优化器 | stop | completion tokens | 首 content | 结构护栏 | 实际编辑 |
|---|---|---:|---:|---|---|
| ON/5 | 是 | 835 | 25.964 s | 通过 | 干净的两条列表，第二条加入重合参数/非退化检查；数学效果未验证 |
| OFF | 是 | 1300 | 1.480 s | 通过 | 末尾含完整列表，前置有大段草稿及字面 `</think>`，均被当前护栏接受为正文，不是可直接使用的干净编辑 |

**可证结论**：在此部署、两题、32K 下，算力主要耗于持续分析，未观察到最终作答；S₀ 不是必要条件，C 不是有效修复，D 改变了字段归属但没恢复完成。本轮排除本地旧聚合器吞掉 API `delta.content`；不能排除网关对 effort、Thinking 切换或边界的处理，D 不是「底层确实没有 Thinking」的证明。OFF 优化器暴露通道/结构问题，不能直接替换现配置；ON 在此重建案例已能于 2048 内完整输出，不外推到所有历史请求。

**下一步最小修改尚无实测恢复证据**：优先让部署方给出同一模型请求的最终渲染（含 effort）、stop 配置以及 parser 之前的 `</think>`/EOS 边界。若证实映射或 parser 不匹配，只修对应部署配置；若模板正确而模型未发出结束边界，则没有证据表明现有客户端参数能修复。不要提升预算、重跑进化或把推理文本计作答案。已拒绝将 OFF 优化器的草稿视为可投产候选。

## 问题（历史记录）
Flash V4.1 Thinking 在 LiveMath 定理题全截断 (content 空), 是 S0 skill 诱导过度推理, 还是模型本身?

## 受控对照: 无 skill vs S0 skill (同题 202512:25, thinking 32K, effort=5)
| 条件 | ct | finish | content | reason_chars |
|---|---|---|---|---|
| S0 skill (failure-evo 中) | ~32K | length | 空 | ~10万 |
| **无 skill (本对照)** | **32768(打满)** | **length** | **空** | **123749** |
| **无 skill 第2题 202601:45** | **32768(打满)** | **length** | **空** | **98914** |

→ **无 skill 同样打满 32K、全截断、content 空**。**决定性: 瓶颈在模型本身 (对定理题的推理长度), 与 skill 无关。**

## 离线核查结论 (配置隔离等)
1. 配置隔离: `_initial_config` 用 role-prefixed env; Flash 启动器设通用 QWEN_CHAT_ENABLE_THINKING=true, _fix patch 在所有 role 统一改写→target/optimizer 都 thinking。但候选 skill 输出干净(无 reasoning 污染, 因 clean_skill_text 取 content 正文)。
2. 原始 Prompt: _build_system(s0)+_build_user, 结构正常(超纲数学题: measure equivalence/ℓ²-Betti 等)。
3. Chat Template / Reasoning Parser: thinking=true 时 reasoning_content 正确分离到独立字段, content 干净。非 parser 问题。

## 结论
- **Flash 零作答根因 = 模型对 LiveMath 定理题的推理长度需求 >> 有限预算 (16/32/64K)**, 非 skill/parser/配置问题。
- 恢复作答"最小修改"选项 (均需用户决策, 未执行):
  a) 更大预算 (128K) — 用户已否.
  b) 强制"先答后证"的 system 指令 (新机制, 非 skill 编辑) — 需实验验证.
  c) 换模型 — GLM Non-thinking 已证可答 (S₀ 0.202).
- 当前: 无 skill 对照已证明 skill 层无法解决, 即便 evolver 找对策略, 模型预算内不收敛。

## 证据
- outputs/xmodel/_probe/flash_noskill_think.jsonl
- paper_results/flash_thinking_failure_evo/README.md

---

## 补充 (2026-12-14 续): 接口能力与 Solver vs Optimizer 双对照

> **⚠️ 2026-12-14 用户纠正：以下"对照解读"中"根因已确定为模型自身推理长度"的定性【撤销】。** Optimizer 正常完成不能排除 Solver 条件下的 chat template / thinking 参数映射 / reasoning parser / stop-EOS 问题；任务依赖不等于推理长度需求已确认；32K 截断不能证明模型需超过 32K。**根因未确认。** 另发现关键疑点：Flash probe 用非规范 `{"thinking":true,"reasoning_effort":5}`，集团规范实为 `{"enable_thinking":true}`（见 `docs/glm_thinking_on_validation_20261214.md`）。下方原文仅存作证据记录。


### 集团接口能力矩阵 (实测)
| 模型 | 科研路由 | Chat Completions | Responses |
|---|---|---|---|
| Flash V4.1 | aimp-glm/v1 | ✅ | ❌ `Responses API is not supported` |
| GLM-5.2 | aimp-glm/v1 | ✅ | ❌ `Responses API is not supported` |
| DeepSeek-V4-Pro | llm-openai-api | ✅ | ❌ 404 `Not Found` |
| gpt-6.2-sol | mip-chat-app | — | ✅（仅此处） |

**结论**: 已验证的 Responses 接口（reasoning items/encrypted_content/previous_response_id/incomplete+reason）**只服务 gpt-6.2-sol**。所有科研模型（Flash/GLM/Pro）**仅支持 Chat Completions**，**无法用 Responses 替代科研链路**。Responses 路径的验收结论**不适用于**科研 Solver。科研 Thinking 只能在 Chat Completions 上解决。

### Solver vs Optimizer 同模型对照（outputs/xmodel/flash_rootcause_20261214_abcd/）
| 条件 | role | 请求 payload | 任务 | max_tokens | 观测 |
|---|---|---|---|---:|---|
| 202601:45-A/B Solver | solver | `thinking:true, reasoning_effort:5` | 解定理 MCQ | 32768 | `length`，ct=32768，content 空 |
| optimizer-off | optimizer | `thinking:false` | 改 skill Hypotheses 段 | 2048 | `stop`，正常编辑文本 |
| optimizer-on | optimizer | `thinking:true, reasoning_effort:5` | 同上 | 2048 | `stop`，正常编辑文本 |

**对照解读**:
- **不是 SystemPrompt/角色模板问题**: 两个 task 的 system 差异（solver 602 字 vs optimizer 240 字）不足以解释 32768 vs 2048 的差距。
- **不是 thinking 通道问题**: optimizer ON（thinking=true，effort=5）同样正常产出，证明该部署的 thinking 通道本身可用。
- **关键差异 = 任务推理长度**: 定理 MCQ 需要∞长证明推演 → 打满预算；编辑任务需要有限步 → 数百 token 收敛。同一个模型、同一部署、同一 thinking 参数，唯一变量是**任务本身需要的推理预算**。
- **不是客户端吞答案**: SSE 内 reasoning_content 持续流出到末尾才 `length`，无 content。
- **部署方仍需核验**（无法从客户端区分，非根因已定）: ①effort=5 是否真正进入最终渲染；②ON/OFF 是否真正改变推理模式而非仅输出字段（optimizer 两个条件输出几乎相同，且 optimizer-on 的草稿与 off 类似，暗示降级为同一模式）；③模型是否发出合法的推理结束标记 + 最终答案；④服务端 stop/EOS/parser 状态。
- **结论**: 根因=**Flash 对 LiveMath 定理题的推理长度需求远超有限预算**（模型自身行为/预算上限），非 skill、非 parser、非客户端、非角色模板。这属于用户预先接受的"模型自身推理行为或预算限制"根因类型。

### 科研模型 Thinking 可用性最小判别验收（待执行）
针对 Flash/GLM/Pro 各做最小判别用例：①Thinking on/off/强度；②在合理预算内结束推理并提交正式答案；③真实 LiveMath/APPS-Plus 可评分结果；④S₀ 注入后仍可用；⑤Evolver 正确处理推理输出/最终答案/预算截断/异常。用已有诊断题 + 最小真实请求，不反复用官方测试集调试。

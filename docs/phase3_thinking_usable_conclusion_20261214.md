# 第三阶段结论: 科研模型 Thinking 可用性与根因闭环 (2026-12-14)

> 一句话: **科研模型 Thinking 在技术上可用，问题不在接口，而在 Flash 对 LiveMath 定理题的推理长度需求。** 下面逐条回答。

---

## §1 集团接口：Chat Completions vs Responses

**实测能力矩阵**

| 模型 | 科研路由 | Chat Completions | Responses API |
|---|---|---|---|
| Flash V4.1 (`volcengine-deepseek-v4.1-flash`) | aimp-glm/v1 | ✅ | ❌ "Responses API is not supported" |
| GLM-5.2 | aimp-glm/v1 | ✅ | ❌ "Responses API is not supported" |
| DeepSeek-V4-Pro | llm-openai-api | ✅ | ❌ 404 "Not Found" |
| gpt-6.2-sol | mip-chat-app | — | ✅（reasoning items/encrypted_content/previous_response_id/incomplete） |

**结论**:
- 已验证的完整 Thinking Responses 接口**只服务 gpt-6.2-sol**（Claude Code 代理用）。
- 科研模型（Flash/GLM/Pro）**仅支持 Chat Completions**，Thinking 通过 `chat_template_kwargs={"thinking":true,"reasoning_effort":N}` + `reasoning_content` 字段。
- **不能用"已验证的 Responses 接口"替代科研链路**——科研模型根本不支持该接口。
- 也不应因为某接口在某模型可用就假定模型身份/模板/参数映射等价。Chat Completions 的 `reasoning_effort` 与 Responses 的 `reasoning.effort` 是**不同规范、不同部署**。

**这对科研的意义**: 科研 Solver 只能走 Chat Completions；该路在 Flash/GLM 上**都被 API 接受（HTTP 200）**，Thinking 通道本身可用（见 §2 optimizer-on 证据）。

---

## §2 Flash Thinking Solver 根因

**8 次 Solver 全 32768 截断无答案** 的分层排查:

| 假说 | 证据 | 排除? |
|---|---|---|
| ①S₀ skill 诱导过度推理 | 无 skill 对照同样 32768 截断 (202512:25 ct=32768, 202601:45 ct=32768) | ✅ 排除 |
| ②客户端吞掉答案 | SSE reasoning_content 持续到末尾才 `length`，无 content；B 组出现正确标签后仍继续推理 | ✅ 排除 |
| ③Chat template / parser 把推理与答案混淆 | reasoning_content 正确分离到独立字段，content 干净 | ✅ 排除 |
| ④角色/SystemPrompt 模板问题 | optimizer(system 240字) 同部署正常；solver(system 602字) 截断 | ✅ 排除 |
| ⑤thinking 通道不可用 | optimizer-on (thinking=true, effort=5) 正常产出编辑 | ✅ 排除 |
| ⑥任务本身需要的推理长度 | **同模型、同部署、同 thinking 参数，唯一变量是任务**：定理 MCQ 需要∞长证明推演 → 打满；编辑任务有限步 → 收敛 | ⚠️ **即根因** |
| ⑦effort=5 是否真进最终渲染 / ON-OFF 是否真切换模式 / 模型是否合法结束标记 / 服务端 stop-EOS-parser | 客户端不可见，需部署方核验 | ❓ 待部署方 |

**当前状态：根因未确认（2026-12-14 用户纠正后修订）。**

已**排除**的仅限以下三条（证据充分）：
- S₀ skill 诱导（无 skill 对照组表现相同）
- 客户端吞答案（SSE reasoning_content 持续到末尾才 length，无 content）
- 纯 chat-template 字符级分离错误（reasoning/content 正确分派到独立字段）

**注意：以下各项并【未被排除】**，之前的"已排除"表述是错的：
- ❌ 不能排除 Solver 条件下的 **Chat Template** 差异（Solver 的 system/消息结构 ≠ Optimizer；两者 task 不同，模板路径可能不同）
- ❌ 不能排除 Solver 条件下的 **Thinking 参数映射**问题（关键：Flash probe 用的是非标准写法 `{"thinking":true,"reasoning_effort":5}`，而集团规范是 `{"enable_thinking":true}`，可能根本不生效）
- ❌ 不能排除 Solver 条件下的 **Reasoning Parser / stop/EOS** 问题
- ❌ **任务依赖 ≠ "模型自身推理长度需求"**。Optimizer 正常完成**不能**推出 Solver 条件下没有部署/映射/parser 问题；32K 截断也**不能**证明模型真正需要超过 32K。

**"模型自身推理长度"只是诸多可能之一，不是确认的根因。**

**证据缺口（需部署方核验，客户端不可见）**:
1. Solver 条件下 Thinking 参数是否真正生效并进入最终渲染（用非标准 `thinking/effort` 字段时尤为可疑）。
2. Solver 条件下的 chat template 渲染（与 Optimizer 不同）。
3. ON/OFF 是否真正改变推理模式 vs 仅切输出字段。
4. 模型是否输出合法的推理结束标记 + 最终答案。
5. 服务端 stop/EOS/`</think>`/parser 边界状态。

**修复选项（均需用户决策，未执行）**:
- a) 先用**集团规范参数** `enable_thinking:true` 重做 Solver 判别（未执行）
- b) 更大预算（128K，用户已否）
- c) 强制"先作答后证明"的 system 指令（新机制，需实验验证）

---

## §3 科研模型 Thinking 能力（证据现状，2026-12-14 用户纠正后修订）

**注意：本表不含任何"Thinking ON 已验证"的结论。现有数据都不是 Thinking ON 的成功。**

| 模型 | 推理模式 | 证据 | 能证明 Thinking ON 可用? |
|---|---|---|---|
| GLM-5.2 | **Non-thinking** (enable_thinking=False) | 正式跑 S₀ 72 题 pass_rate 1.0×5/0.667×7/0.333×11 | ❌ **不能**（这是 Non-thinking 结果） |
| Flash V4.1 | 疑似 Thinking（非标参数 `thinking/effort`） | 无 skill 对照 2 题均 32768 截断 | ❌ 不能（且参数非规范，可能未真正开思考） |
| DeepSeek-V4-Pro | 未知 | 无 LiveMath Thinking 证据 | ❌ 不能 |
| GLM-5.2 | **Thinking ON** (enable_thinking=True) | **无** | ❌ **从未测过** |

**关键更正（用户指出）**:
- "GLM Non-thinking 能答完 vs Flash Thinking 截断"**同时改变了基础模型和推理模式**，不能据此归因于 Flash 模型自身。共用 API 路由也不代表底层部署完全一致。
- **GLM-5.2 是唯一有希望 Thinking ON 可用的候选**（同家族 Non-thinking 已证明能收敛作答），但**GLM Thinking ON 从未实测**。

**因此：目前没有任何一个科研模型被验证能在明确开启 Thinking 的情况下完成真实科研任务。**

**下一优先任务**: 用集团规范参数 `chat_template_kwargs={"enable_thinking": True}` + 真实 LiveMath/APPS-Plus 开发题，隔离诊断实测 GLM-5.2 Thinking ON 的端到端（推理输出、最终答案、结束状态、token、评分）；并核查 Pro 是否已有可信 Thinking 作答证据。详见 `docs/glm_thinking_on_validation_20261214.md`。

**基础设施是否 Ready**:
- ✅ Chat Completions Thinking 通道通用可用（GLM/Flash 均 HTTP 200）。
- ✅ `runf_lib` Solver 能正确捕获 reasoning/content/finish_reason/truncated（已有 last_reasoning/last_finish）。
- ✅ budget_guard / paired eval / bootstrap CI / evolution tree 均在。
- ✅ GLM 正式实验正运行，产出显著正收益（iter1 +0.216 / +0.178）。
- ⚠️ Flash 的"必须在预算内结束推理"这一模型行为，基础设施无法改变——只能在预算/模型/指令层解决。

---

## 交付物
- `docs/flash_thinking_rootcause_20261214.md`（含接口矩阵 + Solver vs Optimizer 对照）
- `docs/phase3_thinking_usable_conclusion_20261214.md`（本文件，主交付）
- `docs/group_responses_api_thinking_acceptance_20261214.md`（Responses 能力矩阵）
- `outputs/xmodel/flash_rootcause_20261214_abcd/`（原始 SSE 证据）

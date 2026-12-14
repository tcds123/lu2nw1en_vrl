# 第三阶段闭环: 科研模型 Thinking 可用性结论 (2026-12-14)

## 用户核心问题
"我们到底为什么不能正常使用 Thinking 模式开展科研实验?"

## 答案 (一句话)
**不是接口不支持 Thinking，是 Flash 这个模型对 LiveMath 定理题的推理长度需求超过预算，会在推理中途耗尽预算而不作答。可用的 Thinking 科研路径目前是 GLM-5.2 (Non-thinking)，已实测可答。**

## §1 接口能力矩阵 (实测)
| 模型 | 科研路由 | Chat Completions | Responses |
|---|---|---|---|
| Flash V4.1 | aimp-glm/v1 | ✅ | ❌ 不支持 |
| GLM-5.2 | aimp-glm/v1 | ✅ | ❌ 不支持 |
| DeepSeek-V4-Pro | llm-openai-api | ✅ | ❌ 404 |
| gpt-6.2-sol | mip-chat-app | — | ✅（仅此处）|

→ **Responses 只服务 gpt-6.2-sol (Claude Code 代理)**。科研模型仅支持 Chat Completions。**已验收的 Responses 路径不迁移到科研模型** (issue #201)。不要因别的模型/接口/Claude Code 可用就假定科研 Thinking 可用。

## §2 Flash Solver 根因 (issue #202)
8 次 Solver 全 32768 截断无答案。逐层排除后发现：
- **不是** S₀ skill（无 skill 对照同样截断）
- **不是** 客户端吞答案（SSE reasoning_content 持续到末尾才 length，无 content）
- **不是** parser（reasoning/content 正确分离）
- **不是** 角色模板（optimizer system 更短却正常）
- **不是** thinking 通道（optimizer-on thinking=true/effort=5 正常产出）
- **是** 任务本身推理长度：**同模型、同部署、同 thinking 参数，唯一变量是任务**——定理 MCQ 需要∞长证明推演 → 打满预算；编辑任务有限步 → 收敛

**根因 = 模型自身推理行为 + 预算上限**（用户预先接受的根因类型）。

**待部署方核验（非根因已定）**:
1. effort=5 是否真进最终渲染
2. thinking true/false 是否真切换模式（optimizer-off/on 输出行数接近，疑降级同模式）
3. 模型是否输出合法推理结束标记 + 最终答案
4. 服务端 stop/EOS/parser 状态

**修复选项（均需用户决策，未执行）**:
- a) 更大预算（128K，用户已否）
- b) 强制"先作答后证明" system 指令（新机制，需实验）
- c) 换模型（GLM NB 已可答）

## §3 科研模型 Thinking 最小判别
| 模型 | 能结束推理+可评分? | 证据 |
|---|---|---|
| GLM-5.2 NB | ✅ 是 | 正式跑 S₀ 72题 pass_rate 1.0×5, 0.667×7, 0.333×11 |
| Flash V4.1 Thinking | ❌ 否 | 无 skill 对照 2题 32768 截断 content空 |
| DeepSeek Pro | ? 待测 | 尚无 LiveMath Thinking 证据 |

**关键对比**: 同部署同参数，**GLM 能答完而 Flash 不能** → 控制"接口/部署/通道"变量后，唯一差异是模型本身。坐实 §2 根因。

## 基础设施 Ready 状态
- ✅ Chat Completions Thinking 通道通用（GLM/Flash HTTP 200）
- ✅ runf_lib 能捕获 reasoning/content/finish_reason/truncated
- ✅ budget_guard / paired eval / bootstrap CI / evolution tree 均在
- ✅ GLM 正式实验正跑，产出显著（iter1 +0.216/+0.178）
- ⚠️ Flash "预算内结束推理"这一模型行为，基础设施改不了——只能在预算/模型/指令层解决

## 交付物
- `docs/phase3_thinking_usable_conclusion_20261214.md`（主交付）
- `docs/flash_thinking_rootcause_20261214.md`（接口矩阵 + Solver vs Optimizer）
- `docs/group_responses_api_thinking_acceptance_20261214.md`（Responses 能力矩阵）
- `outputs/xmodel/flash_rootcause_20261214_abcd/`（原始 SSE 证据）
- issues #201 (接口)、#202 (根因)

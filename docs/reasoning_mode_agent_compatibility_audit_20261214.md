# Reasoning Mode & Agent Compatibility Audit

2026-12-14 ｜ 范围：科研实验 API 与日常 Claude Code Agent。离线核查，不新增模型请求、不变更生产配置。本文是技术核查和后续试验设计，不将历史 Non-Thinking 结果重分类，不将 Flash 两题对照外推为 Agent 失败。

## 1. 结论与证据分级

- **目前不能认证集团 API 整体具备“可靠、可控 Thinking”。** 已有证据证明个别部署能分栏输出推理与最终正文，但三个能力必须分开验收：①可请求且按预期映射；②目标任务能够在预算内正常提交；③工具多轮能续接，且不泄漏、不误用推理作为答案。每个模型 × 路由 × 协议分别验收。`thinking_requested`、`thinking_effective`、`reasoning_exposed`、`answer_completed` 与 `tool_continuation_ok` 应各自记账；其中 effective 没有服务端证据时记 unknown，不用首包延迟、推理长度或 UI 状态代填。一个请求可能推理正常、答案超限；也可能不暴露推理但正确完成工具链。这样才能区分基础设施限制与主动实验设计。
- **Flash 已定位到客户端聚合之前**：对受控 Solver 样本，网关交付的流本身没有最终答案。无法再仅凭已解析 SSE 将问题分成模型未结束推理、参数映射、模板、服务端 stop/EOS 或 parser。D 返回正文中的推理不证明后端开关状态；UI 不显示 Thinking 同理。
- **证据标签**：`参考`=厂商文档/源模板；`请求`=配置或实际出站字段；`线证`=归档响应或经过的工具回合；`服务端`=实际渲染、生成边界或部署真值；`未知`=未有可审计记录。仅有响应字段不能替代服务端证据；请求中的 alias/fingerprint 不能替代权重版本。

## 2. 官方参考：不要把三种 Effort 混为一谈

| 模型/协议 | 参考实现或官方接口 | 不可据此推断 |
|---|---|---|
| DeepSeek V4.1 Flash 1017 原生编码 | [固定 revision README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/encoding/README.md)、[encoding.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/encoding/encoding.py)：Thinking 模式首消息插入数字文本前缀；`5` 是 1–100 的软强度值，不是 token 限制；`low/high/max` 映射 50/75/100，默认 75；assistant `<think>` 开始，生成 `</think>` 后才是结果。 | 网关传给内部模板的值、是否对数值校验/截断/回退、是否使用官方 1017 权重和模板。 |
| DeepSeek 官方托管接口 | [Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/) 列出 OpenAI `thinking.type` 与 `reasoning_effort=low/high/max`，Anthropic-compatible `output_config.effort=low/high/max`。[Claude-compatible 指南](https://api-docs.deepseek.com/guides/anthropic_api/) 单独维护。官方 Thinking 工具用法要求有 `tools` 的后续请求按契约回传 `reasoning_content`；无工具会话则不同。 | 集团 OpenAI `chat_template_kwargs`、Anthropic bridge 与厂商托管 API 一致；数字 5 等同于官方 API `low`。 |
| DeepSeek V4 Pro 原生参考 | [固定 revision 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/README.md) 区分 Non-Think、Think High、Think Max（Max 使用特殊输入提示）。[V3.2 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/README.md) 也描述 Thinking 与工具/`reasoning_content`。 | 内部 `deepseek-v4`、`deepseek-v4-pro` alias 的 checkpoint 或是否启用 Max；也不能用 V4.1 Flash 参数配置 V3.2。 |
| GLM-5.2 原生参考 | [固定 revision 模型卡与模板](https://huggingface.co/zai-org/GLM-5.2/blob/cf457fa734ab149ffef225f80893eb38c6ff5cdc/chat_template.jinja)：该模板 `enable_thinking` 未指定或为真时插入推理前缀；该版只将显式 `high` 走 High，其它进入 Max 分支；`clear_thinking` 与最近用户消息决定历史 reasoning 是否被重放。 | 内部使用的 GLM 模板、默认行为、是否支持其它档、是否将 Anthropic `effort` 转为这个字段。 |
| Anthropic Messages 协议 | [官方 Python SDK 请求类型](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/message_create_params.py)、[output_config](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/output_config_param.py)、[ThinkingBlockParam](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/types/thinking_block_param.py)：手动预算、模型特定 adaptive 与 `output_config.effort` 是不同接口；回传签名块须原样、保持顺序。一般 `tool_use`/`tool_result` 按 ID 关联。官方文档站本环境代理 403，使用公开官方 SDK 类型交叉核对，SDK 类型不是模型支持矩阵。 | 集团 bridge 保留、验证、生成、合成或忽略签名；显示层没有文字等于无推理。 |

**协议兼容不等于行为等价。** DeepSeek 官方 Anthropic-compatible 指南本身就记录 `adaptive` 视同 enabled、忽略 `budget_tokens`、`output_config` 只支持 effort、`redacted_thinking` 不支持；不能用原生 Anthropic 承诺推断兼容网关，也不能把不同视为故障。科研 OpenAI 路径和 Claude Code Messages 路径应分别取证。官方 Thinking 指南还说明某些采样参数会被忽略或钳位；历史 Flash 对照的 0.3 是已验证的请求值，不是后端采样真值。D 的顶层 `reasoning_effort="none"` 也不能从官方 **Responses** `reasoning.effort="none"` 等价推导。平台验收同时索取有效 sampling。

`effort=5` 的可追溯来源仅到 Flash 本地启动器的默认值（`scripts/runF_flash_thinking_failure_evo.sh:14`），由最外层 `_flash_fix` 直接写入 JSON（同文件 `:55`），以及归档 B 请求的显式值；不是 SDK 自动选择，也不是 Agent 的档位。服务端映射未取证。

## 3. Flash 原始线证与部署方一次性核查单

`outputs/xmodel/flash_rootcause_20261214_abcd/202601-45-B/` 是首选成功关联的失败样本：`request.json`、`http.json`、`arrival.jsonl`、`response.sse`、`result.json` 均在。出站 `stream=true`、budget 32768、`chat_template_kwargs.thinking=true/reasoning_effort=5`、无 stop；返回 HTTP 200、`length`、32768 completion tokens，104,304 字符独立推理、空 content。原始 SSE 含 completion ID，无所需的 HTTP trace-ID 响应头；用 SSE ID + UTC 时间和模型 alias 私下关联，先不要发送完整题面、Skill、响应或凭证。第二条可复核 `202512-51-B`，同样 length/32768/空 content；内部一句拟写答案后继续推理，不是最终提交。细节见 [Flash 对照](flash_thinking_rootcause_20261214.md)。

请求部署方针对首选 B 返回最小脱敏诊断：
1. 实际权重版本/量化、推理引擎及模板/parser 的版本或配置哈希；确认请求路由选中哪一个 deployment。
2. 最终渲染的角色顺序与边界 token 的 ID/转义表示；是否只有一次 assistant `<think>`，数字 5 是否仅渲染一次；返回参数规范化后的实际值、缺省、优先级与回退原因，不要求复制完整 prompt。
3. 生效的 `max_new_tokens`（以及 reasoning 与 final 是否共享）、上下文上限、stop 字符串与 token IDs、EOS、停机原因为何；给出 parser 前结束标记是否出现及 token 位置，必要时仅给脱敏边界附近 token。
4. Parser 状态在何处从 reasoning → content；`</think>` 是生成后被 stop 过滤、被 parser 消费，还是根本没出现；响应 `finish_reason` 如何映射、是否有待刷新的 final buffer。若没有结束标记且预算打满，先记录预算内行为；若标记出现但有后续正文未发出，优先修 parser/stop 配置。单一同协议复测验证修复即可，不重跑 A/B/C/D。
5. D 与 Optimizer OFF 可作为辅助；OFF 原 SSE 把字面 `</think>` 和草稿发到了 content，既不是本地伪造，也不能仅凭该现象断言服务端实现有 bug；需要平台明确 OFF 合同是仅控制输出通道，还是更改模型模板/推理行为。

## 4. 科研路径、Claude Code 活动路径与能力矩阵

**科研 OpenAI-compatible。** `Run F` Flash 启动器令 Solver 与候选生成共用模型和最外层 Thinking patch；Solver 32768，facet_edit/expand 各 2048。诊断链先以 Solver 重采样失败，再由本地分类器/摘录构造 evidence；此路径的 Patcher/Expand 调 `chat_target` 而非独立 optimizer 角色，不能只凭 `OPTIMIZER_BACKEND` 推断实际分流（`runf_lib/skill_evolver_math_f.py:181,968,987,2799,3969`）。APPS-Plus 的 `tf_skill_optimizer_appsplus.py:164,237` 也存在调用时传 `reasoning_effort=None` 的路径；有效模型/开关须按相应入口和阶段核查，而不能把 Run F 当前设置推广到所有 GRPO/评测入口。GLM launcher 在该路由显式 `enable_thinking:false`；Pro launcher 设环境 false 但没有 GLM 的显式补丁，qwen backend 省略 false，因此在这种入口不能写成“后端 OFF”（`scripts/runF_crossmodel_launch.sh:41,93`；`scripts/glm_thinking_off_patch.py:26`）。

**当前 Claude Code 不是在走已安装的 GLM CCR。** 实测 CLI `2.1.346`，当次 shell `ANTHROPIC_MODEL` 及三个默认模型 slot 都是 `gpt-6.2-sol`；`ANTHROPIC_BASE_URL` 为 loopback。根据监听 socket 的进程归属，当前 endpoint 是 `/data/zhuldz/model-launch/gpt6-header-proxy.js`，不是本机另外运行的 CCR；代理实际进程环境 `GPT6_REASONING_EFFORT=medium`，源码时间早于进程启动。已检查的 Claude Code env 未设 `CLAUDE_CODE_EFFORT_LEVEL`、`MAX_THINKING_TOKENS` 或 max output override；当前入口的模型状态仍以逐请求为准。代理源码与活动进程提供比“读取一个配置文件”更强的证据，但不是 HTTP 线证。

**桥接关键事实**（下列引用为本机外部源码 `/data/zhuldz/model-launch/gpt6-header-proxy.js`）：`POST /v1/messages` 转集团 OpenAI **Responses**（`:387–394`），`model` 来自入口 payload，`max_tokens → max_output_tokens`（`:132–152`）；上游 `reasoning.effort` 由代理进程的 `medium` 填写，不读 Claude Code 的 `thinking`、手动 thinking 预算或 `output_config.effort`。所以这个桥接路径下，UI 改档**不会经这些字段改变上游 effort**；也不能据此宣布底层未推理。未新增真实诊断请求，现有代理日志没有逐请求 payload：无法证实 Claude Code 当次入口 Thinking 字段、集团是否兑现 medium，也无法恢复过去每一请求的状态。公开 OpenAI [Responses SDK 类型](https://github.com/openai/openai-python/tree/main/src/openai/types/responses) 只作为协议参考；未找到可核验的 `gpt-6.2-sol` 公开权重映射，不能将内部代号当作公开模型版本。

**多轮工具不是全有或全无。** 代理将 Anthropic `tool_use.id` 和 `tool_result.tool_use_id` 分别转为 Responses `function_call.call_id` / `function_call_output.call_id`，工具 JSON 也有独立流事件处理（`:64–95,124–145,267–292`）。然而 assistant history 仅转 text/tool_use，思考块与签名不回传；Responses reasoning summary/item 不会转换回 Anthropic，未见 `previous_response_id` 或等效推理状态链（`:64–121,157–185,257–306`）。文本和工具历史可用，不等于保留推理状态；若提供方要求复传 reasoning item/opaque state，当前桥接无法满足该契约。另一个独立风险是 `response.failed/error` 被翻译成 `end_turn`，且没有明确处理 `response.incomplete`→`max_tokens`（`:295–330`）；故 UI 正常结束不能作为后端未超限的证据。没有脱敏端到端工具 trace，不能推断工具续接在真实请求中的成功率、质量或历史损失。

| 实际使用标识／协议 | 官方 Thinking 参考；内部默认/控制 | 已验证的结束与字段 | 工具链与 Claude Code |
|---|---|---|---|
| `volcengine-deepseek-v4.1-flash`，科研 OpenAI Chat；权重未认证 | 原生 1017 支持数字；研究 ON/5、D OFF 请求有线证；空缺配置默认未知、effective 范围未知。 | 短题历史有 stop；本轮 Solver ON 0/6、D 0/2；Optimizer ON 干净 stop、OFF 内联草稿，D/ON 说明通道行为不同。 | 科研为单轮，无工具；没有该部署 Claude Code 的有效证据。 |
| `glm-5.2`，科研 GLM Chat；权重未认证 | 官方原生模板支持开关与 High/Max；内部历史不显式传 false 时出现长 reasoning，显式 `enable_thinking:false` 有行为对照；内部分档未知。 | APPS-Plus 历史 6 个显式 OFF 验证均 stop、219–882 completion tokens（复核 `outputs/rq3/glm-5.2-verify-reasoning_20261206/calls_s0.jsonl` 六条及 `docs/phase2_issues_202611.md:4050`）；不代表各入口或复杂 Thinking 正常。 | 科研单轮；安装的 GLM CCR 不等于当前 Agent 活动路径，未取得该部署独立多轮 trace。 |
| `deepseek-v4` / `deepseek-v4-pro`，科研 Pro Chat；两个 alias 不保证同部署 | Pro 原生模式见 §2；使用入口可能省略 false，默认/effective 档位未认证。 | 历史有长 reasoning 伴正文、即便部分 length 仍可提取代码；有正常作答，但不能归为严格已验证 ON/OFF 或迁移至 Agent。 | 未验证该路由的工具/schema 与多轮续接。 |
| `deepseek-v3.2`，科研历史 Chat；权重未认证 | 原生支持推理与工具；历史结果证明该配置任务可用，非 Thinking 开关或 effort 能力验收。 | 有历史评测结果；没有足够逐请求原始字段判定默认、ON/OFF 与显式推理。 | 公开 V3.2 支持推理工具用法；内部多轮未验证，不能把 Speciale 的限制混入。 |
| `gpt-6.2-sol`，当前 Claude Code Messages → 本地代理 → 集团 Responses；权重未认证 | 本机生效映射是请求 `medium`，不响应 Anthropic Thinking/effort；集团 effective 与默认未知。 | 静态可证不展示 reasoning items、结束映射不完备；无逐请求线证，不能判断内部推理强度。 | 常规 function call/result 有源码映射；reasoning item、签名与状态不保留，端到端多轮待验。 |

## 5. 论文、Agent 与验收：最少但可辨别的后续工作

**当前 Evolver 原则上能用 Thinking Solver**：输入仍可由 Skill 注入，评分只消费最终 `content`；Run F `tf_global_v2_math.py:200–244` 可选择采集 reasoning 和结束原因。当前困难是工程和可辨识性：`run_one` 使用显式环境预算再受后端 cap 约束；按题返回的最后一条 reasoning/finish 不代表 k 次都相同；逐条采集依赖 callback，配对路径不总启用；`skill_evolver_math_f.py:987–1006` 将空正文的轨迹首尾放入证据，但把 `pass_rate == 0` 样本都纳入诊断，无法仅凭这一分组区分错误答案与预算内无答案。Optimizer 与 Solver 需要独立预算和输出边界验证，纯结构护栏不会挡住内联草稿。`scripts/qwen_stream_patch.py:72–80` 仅适合这里验证过的单候选文本 SSE，不解析 tool call 增量、也不应移植为 Agent 的通用流式解析器。以上不是更改 Evolver 搜索的依据。

**科研问题要拆成两个。** (i) 同基础模型上 Skill 是否仍有增益；(ii) Thinking 配置下 Evolver 能否自主发现有效 Skill。先测迁移，不把现有 Evolved Skill 的结果写成已验证 Thinking 自主进化。内部推理和外部 Skill 可以互补（Skill 提供检查或搜索顺序）、替代（更多推理自行发现规则）、互扰（重复论证、增加开销、诱导错误证明目标）；这些是待检验假设，不能用六次失败诊断标签证明。

**兼容性验收底线**：每次测试保留 requested/effective/observed 的独立证据；明确 provider 返回的是完整、摘要、opaque 还是没有 reasoning，并依据协议而非内容强行统一。单轮 fixture 应同时包含一次已知正向输出与一次受控预算结束，验证 `stop`/`length`、上限以及最终字段。若供应方无法提供 effective 证据，仅可称“所测请求组的可观察行为”，不称档位已校准。

**先验收，再做小型 2×2。** 确定 effective OFF/ON、固定同模型/权重、模板/parser 版本、deploy 与预算政策；少量同任务分布的正向与超限控制先能区分正确答案、错误答案、预算未答及 API 异常。通过后才冻结同题配对四格 `{S₀, 已冻结 Evolved}×{OFF, ON}`，选出独立于进化/调参的题集；样本数由可接受 CI 或最小有意义效应预注册，不用 test106 调协议。每题四格用预注册顺序交错、记录部署指纹和缓存命中，避免把时段或服务版本差异当作模式效应。主报告端到端正确率 + 完成率；条件准确率只做描述（作答是后处理事件，不能据此替代端到端因果量）；报告成本/延迟、API 异常及 token，按题成组 bootstrap（重复采样仍按题聚类）。交互项 `[(E−S₀)_ON − (E−S₀)_OFF]` 明示区间，宽区间不等于没有交互。固定相同总预算回答“同预算收益”；需要成本前沿时另标不同预算，不混用估计。只有 Thinking 端到端反馈有效后，才另做少量自主进化并在独立集验收。

**Agent：最小证据设计（不执行，需后续授权）。** 先让平台从正常、无敏感信息的诊断会话做两级元数据 trace：Claude Code → 入口 `/v1/messages`（effective model、`thinking.type`、预算、effort、块类型），入口 → provider（翻译后字段和 chosen deployment），同时记录响应 reasoning/text/tool 的块类型、顺序、签名有无、stop、usage，不落命令/提示词/签名正文。将主会话、子任务模型、摘要/compact 和预检请求分开：即使主会话选择某模型或档位，不能替其他请求下结论。trace 仅保留按回合的布尔字段/枚举以及串联 ID；不保留认证 header、工具参数、用户 data 或完整推理。若历史只有 transcript 中的 model、usage 或 thinking block，可证明当时返回过相应类型，不能证明出站 effort、服务端执行或整段工作都采用同一模式。没有可信历史 trace，就不用当前配置反推历史。每条候选协议最多先做一组短而已知能完成的 ON/OFF fixture；若字段差异仍不能区分映射，向平台要同 ID 的模板真值，再决定是否扫 effort。另做一个沙盒多轮 fixture：模型必须调用只读 `lookup`，工具回纯合成值；下一轮基于值再做一次工具调用并提交确定结果。检查 `tool_use.id` / `tool_result.tool_use_id` 与桥接 `tool_call_id` 是否一一对应、签名/redacted 块是否按该接口契约保序、tool JSON 是否完整、下一轮 reasoning 是否存在或由可信状态机制重建。常规回合通过后，只在确有项目需求时再覆盖 compact/resume 和并行工具。一次工具成功不能证明两个协议、所有模型或长上下文都支持。

**使用默认值建议。** 目前论文沿用历史冻结条件，署明部署和测量口径；未认证 Thinking 不作为总体模型能力结论。Agent 的简单任务可选平台已验证的低成本档；复杂审计、统计或跨文件工作在验收后选更强档，比较最终正确性、首次成功率、错误改动/返工、工具调用数、端到端时延与总成本，而不是只看一次响应耗时或推理字符数。

**责任分工。** 项目侧可做逐请求阶段配置隔离、请求与响应关联台账、shadow 聚合、格式校验、把截断从数学错与基础设施错中区分、冻结实验协议；不把任意 reasoning 当答案，不改算法来掩盖基础设施问题。平台侧提供 deployment/version、有效模板参数、生成边界/stop/EOS、parser 状态及 Anthropic bridge 的工具/签名/上下文保留契约；仅凭客户端配置无法回答这些问题。

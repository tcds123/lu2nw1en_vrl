# DeepSeek Flash 原生 Thinking 调用与验收手册

**v2.1 · 四模型统一版（含本轮原件复核与实测）｜2026-12-15**

适用对象：公司 API 下的 DeepSeek Flash、DeepSeek-V3.2、GLM-5.2、DeepSeek-V4-Pro；数学研究线的 S₀、SkillOpt、Skill Evolver。

本文件保留 v1.0 已完成的 Flash 验收记录，并整合用户提供的 GLM、Pro、V3.2 公司 API 文档、此前相关实验报告及统一执行指令。后续只维护这一份手册，不再为每个模型分别布置任务。

> **核心原则：用真实出站请求记录配置，用原生独立推理字段确认模式，用实际返回的推理轨迹研究行为，用最终答案评价算法。**
>
> Flash 已完成四请求接口验收；其余模型的文档规定、历史观察、待验证参数与新的实测结果必须分开标记。文档分析不等于生产接口验收，更不等于正式数学实验完成。

## 0. Claude Code 统一执行指令（先读）

请直接以本文件作为一次性任务书，按第 8 节逐个核实模型，在同一任务中逐个反馈并更新第 10 节。不需要每个模型再等待用户发送一条独立指令。

- **Flash：**保留已有四组有效实测，默认零新增 API 请求，不重新验证开关。
- **V3.2 → GLM-5.2 → Pro：**依次核对各自的真实路由、模型、授权及出站协议。V3.2 优先是因为现有全 Thinking 三臂适配优先；若该路由受阻，记录原因并直接转到下一个模型。顺序是工作安排，不代表模型能力排序。
- **复用优先：**先检查已有原始请求与响应，证据够则直接归档；证据不够时只补相应的单题接口组合。每个待验收模型原则上最多 4 次新 HTTP 请求，整批初始上限 12 次（包括失败请求）；不把 12 次当作必须用完的额度。不自动重试或网格搜索，不因某一模型卡住而阻塞后续模型。若确有必要超出上限，先汇报具体阻塞与所需补证。
- **统一诊断、分别配置：**所有模型优先用同一道抽球题，固定同一模型内部的采样参数与预算，只改变要核实的模式参数及 `stream`。不注入 Skill、不要求显示思维过程、不用 select71/test106 做开关检测。
- **直接 HTTP：**使用已授权远程接口，保留最终 HTTP payload、原始 JSON/SSE、独立推理与正文；不依靠项目配置名或 SDK 打印结果证明真实模式。不安装/下载本地模型，不需要 GPU。
- **保持正式研究不受影响：**不暂停、不重启、不改变当前 V3.2 S₀ 或 GLM 正式运行协议；不触发新的完整基线、三臂或进化实验，不因历史证据缺失自动重跑。若有明确协议问题，仅隔离相关路径并记录必要修复建议。
- **逐模型反馈：**完成一个模型或确认阻塞后，立即在同一任务中提交简短验收结果、证据路径与结论，然后继续下一个。最终把全部结果回填本手册，不新建四份手册。可以单独保存原始证据、日志与机器可读元数据。

本轮的成功条件是获得各接口实际支持的 ON/OFF 配置及可观察推理证据，或明确记录未能确认的原因；不要求四个模型都必须支持 Thinking 开关，不要求任何模型准确率提升。

## 1. 四模型协议速查与当前证据等级

下表区分公司文档、已验证的生产路由与实际验收；逐请求结果见第 10 节。文档参数不等于实测结果。

| 项目                      | Flash                       | V3.2                                                         | GLM-5.2                                      | Pro                                                    |
| ------------------------- | --------------------------- | ------------------------------------------------------------ | -------------------------------------------- | ------------------------------------------------------ |
| 公司路由（`/t-aigc/` 后） | `aimp-deepseek-v4-flash`    | `d-edp-deepseek-c`                                           | `aimp-glm`                                   | `aimp-deepseek-v4-pro`                                 |
| 文档模型名                | `deepseek_v4`               | `/model/DeepSeek`（示例）                                    | `glm-5.2`                                    | `deepseek_v4`                                          |
| 文档默认 Thinking         | OFF                         | 未声明                                                       | ON                                           | OFF                                                    |
| ON                        | `reasoning_effort="high"`   | 文档未声明；历史 `reasoning_effort="high"` 有推理证据，须核对路由 | `chat_template_kwargs.enable_thinking=true`  | `chat_template_kwargs.thinking=true`                   |
| OFF                       | `reasoning_effort="none"`   | 文档未声明；历史 `thinking.type=disabled` 是待核实候选       | `chat_template_kwargs.enable_thinking=false` | `chat_template_kwargs.thinking=false`                  |
| 独立推理字段              | `reasoning_content` 已实测  | 文档未列；历史报告有 `reasoning_content`                     | `reasoning_content`（文档）                  | 正文说明称 `reasoning`，响应示例为 `reasoning_content` |
| 独立推理 Token            | 实测 ON 正值、OFF 为0       | 文档未列                                                     | 文档 ON 示例为0，与独立推理不一致            | 文档示例未提供                                         |
| stream 默认值             | 本版不作推断；显式设置      | false                                                        | true                                         | 本版不作推断；显式设置                                 |
| 预算/上下文               | 默认输出32768；实际上限另核 | 默认 `max_tokens=None`，输入与输出受上下文限制；数值未给     | 文档称202752 Token，范围描述有笔误           | 上下文200K，默认最长输出32K                            |
| 文档要求 AIGC-USER        | 是                          | 未列为必需头                                                 | 是                                           | 是                                                     |
| 当前验收                  | **PASS（四组原件复核）** | **PARTIAL**：生产路由流式 ON 已确认；文档路由授权待核 | **PASS（四组 HTTP 实测）** | **BLOCKED**：专属路由授权待核 |

所有 URL 都是公司 API，路径以 `/v1/chat/completions` 结尾（具体地址见各节）。模型身份至少记录 URL、请求模型标签及原始响应标签；若服务端无实际版本信息，不宣称已独立鉴定权重。Flash 与 Pro 的请求 `model` 相同，必须按专属路由区分。

证据等级约定：

- **DOC：**公司文档明确给出，未独立复测。
- **OBS：**历史报告中存在直接响应观察，但路由、对照或原件链可能尚未闭合。
- **PASS：**同一部署的实际出站请求、原始响应、模式对照及对应传输方式均满足本手册标准。
- **PARTIAL / UNVERIFIED：**只能确认部分能力，或证据不足；不把 HTTP 200 当作模式通过。
- **FAIL / BLOCKED：**明确与合同不符，或网络、授权、服务异常导致无法完成；写清具体原因。

## 2. DeepSeek Flash：保留已验证的完整接口规范

**当前状态：PASS（根据 2026-12-15 实测报告）。不再重复四请求。**

### 2.1 已核实的 Flash 接口合同

| 项目           | 已确认配置                                                   |
| -------------- | ------------------------------------------------------------ |
| 请求方法       | POST                                                         |
| API 类型       | OpenAI-compatible Chat Completions                           |
| 已实测 URL     | `https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-flash/v1/chat/completions` |
| 请求模型名     | `deepseek_v4`                                                |
| 响应模型名     | `deepseek_v4`                                                |
| Thinking ON    | `"reasoning_effort": "high"`                                 |
| Thinking OFF   | `"reasoning_effort": "none"`                                 |
| 非流式         | `"stream": false`                                            |
| 流式           | `"stream": true`                                             |
| 非流式推理字段 | `choices[0].message.reasoning_content`                       |
| 流式推理字段   | `choices[*].delta.reasoning_content`                         |
| 最终回答字段   | 非流式 `message.content`；流式 `delta.content`               |
| 服务端推理计数 | `usage.reasoning_tokens`                                     |

接口验证针对具体的 **URL + 模型名 + 参数协议**。不要把旧 `aimp-glm` 网关、其他 Flash 别名、V3.2、GLM 或红区接口自动认作已通过同一验收。`deepseek_v4` 是本次接口返回的服务名称，并非对服务器实际权重版本的独立鉴定。

红区专属 URL（公司文档提供，本次未实测）：

```
https://aimpapi-red.midea.com/t-aigc/aimp-deepseek-v4-flash/v1/chat/completions
```

所有请求均应在公司许可的网络环境和授权范围内进行。API Key 可能绑定应用和算法服务，不能默认其他路由的 Key 可以通用。客户端仅发起远程 HTTP 请求，不要求本地 GPU、模型权重或 CUDA。

### 2.2 Flash 请求格式与开关

#### 2.2.1 请求头

```http
AIGC-USER: <MIP账号>
Authorization: Bearer <已授权的API_KEY>
Content-Type: application/json
```

建议从环境变量或公司批准的凭据管理方式读取账号和 Key，不将真实凭据写入代码、日志、实验报告、Git 或共享文档。

#### 2.2.2 开启 Thinking：推荐的已实测写法

```json
{
  "model": "deepseek_v4",
  "messages": [
    {
      "role": "user",
      "content": "一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？"
    }
  ],
  "reasoning_effort": "high",
  "stream": false,
  "temperature": 1.0,
  "top_p": 1.0,
  "max_tokens": 8192
}
```

#### 2.2.3 关闭 Thinking：推荐的已实测写法

保持其他字段不变，仅将开关改为：

```json
{
  "reasoning_effort": "none"
}
```

上面是需要替换的字段片段，不是完整请求。不要同时保留此前开启 Thinking 的 `chat_template_kwargs` 或其他开关字段。

#### 2.2.4 切换流式与非流式

保持 Thinking 开关及其他任务参数不变，仅修改：

```json
{"stream": true}
```

或：

```json
{"stream": false}
```

四种组合均已实测通过。`stream` 决定传输形式，不是 Thinking 开关。

已复核四份原始 `request.json`：抽球题，全部 `temperature=1.0`、`top_p=1.0`、`max_tokens=8192`。公司文档建议 Flash 的 `temperature=1.0`、`top_p=1.0`，默认 `max_tokens=32768`。正式研究必须使用事先冻结的参数，不应因为此示例而悄悄改变已有协议。

#### 2.2.5 其他文档支持的写法与验证边界

| 配置                                    | 公司文档说明                | 本次 Flash 专属接口的证据 |
| --------------------------------------- | --------------------------- | ------------------------- |
| `reasoning_effort="none"`               | 关闭                        | 已实测                    |
| `reasoning_effort="low"`                | 推理力度 50                 | 本次未测                  |
| `reasoning_effort="high"`               | 推理力度 75；启用后默认力度 | 已实测                    |
| `reasoning_effort="xhigh"`              | 推理力度 75                 | 本次未测                  |
| `reasoning_effort="max"`                | 推理力度 100                | 本次未测                  |
| 不发送 Thinking 相关字段                | 默认不思考                  | 文档规定；本次未单独测    |
| `chat_template_kwargs.thinking=true`    | 开启                        | 文档支持；本次未测        |
| `chat_template_kwargs.reasoning_effort` | 1—100 的整数力度            | 文档支持；本次未测        |
| `enable_thinking`                       | 本文档未定义                | 不作为本接口验收依据      |
| `thinking.type`                         | 本文档未定义                | 不作为本接口验收依据      |

细粒度写法示例（仅文档支持，不是本次实测结论）：

```json
{
  "chat_template_kwargs": {
    "thinking": true,
    "reasoning_effort": 75
  }
}
```

嵌套 `reasoning_effort` 优先级高于顶层 `reasoning_effort`。建议选择单一开关体系，尤其不要混用顶层 `none` 和嵌套的开启配置。力度 75 或 5 不是 75 或 5 个 Token 的硬性配额；实际输出还受到 `max_tokens`、上下文及服务端限制影响。

### 2.3 Flash 原始验收记录（2026-12-15）

本次通过直接 HTTP 调用公司 Flash 专属接口，固定同一道抽球题、相同采样参数与输出预算，不注入 Skill、不要求模型展示思考过程。请求和响应模型名均为 `deepseek_v4`。

| 组   | Thinking | stream | 原始推理字段                 | reasoning_tokens | 完成状态     | 答案  |
| ---- | -------- | ------ | ---------------------------- | ---------------: | ------------ | ----- |
| A    | high     | false  | message 中非空               |               65 | stop         | 15/28 |
| B    | none     | false  | message 中为 null            |                0 | stop         | 15/28 |
| C    | high     | true   | delta 中有 13 个非空推理增量 |               48 | stop；[DONE] | 15/28 |
| D    | none     | true   | delta 中始终为 null          |                0 | stop；[DONE] | 15/28 |

四条请求均为 HTTP 200；两条 SSE 均包含独立 usage 数据块。

本次最关键的控制结果：OFF 组正文仍包含完整推导，但原生推理字段为 null。这说明普通回答中的解释性推导不能替代原生 Thinking 证据。ON 组只用了 48 或 65 个推理 Token，也说明原生 Thinking 不需要达到某个长度阈值。

**开关验收已经完成。** 不需要重新使用几十道数学题证明 Thinking 是否开启。只有部署、路由、模型名、客户端解析路径或协议发生实质变化时，才有必要复用或补充最小接口验证。

注意：本次没有触及五分钟网关限制，也没有验证真实 LiveMath 长推理和完整 Skill 编辑的生产路径；不能把一道题的成功外推为正式数学实验已跑通，更不能据此判定 Thinking 提高了正确率。

### 2.4 既有 Flash 专用脚本与复现命令

配套文件 `flash_thinking_probe.py` 使用 Python `requests` 直接发出请求，避开项目内多层模型包装。默认仅发送一次请求，不自动重试、不自动切换路由，也不会加载本地模型。它只适用于 Flash 专属路由，不能不加修改地拿来验收 V3.2、GLM 或 Pro；本版统一任务不要求另行下载或运行这个旧脚本。

依赖：Python 3 和 `requests`（使用现有环境；不要求 GPU）。请按公司许可的方式设置 `AIGC_USER` 和 `AIGC_API_KEY` 环境变量。若需交互式输入，可在 Bash 中使用：

```bash
read -r -p "MIP account: " AIGC_USER
read -r -s -p "API key: " AIGC_API_KEY
printf '\n'
export AIGC_USER AIGC_API_KEY
```

四种调用方式：

```bash
# Thinking ON，非流式
python flash_thinking_probe.py --thinking on --stream off --out outputs/flash_probe_A

# Thinking OFF，非流式
python flash_thinking_probe.py --thinking off --stream off --out outputs/flash_probe_B

# Thinking ON，流式
python flash_thinking_probe.py --thinking on --stream on --out outputs/flash_probe_C

# Thinking OFF，流式
python flash_thinking_probe.py --thinking off --stream on --out outputs/flash_probe_D
```

上述命令是复现参考，不是要求再发四次请求；已有有效实测应优先复用。每次运行指定新的输出目录，避免覆盖历史证据。可通过 `--max-tokens`、`--temperature`、`--top-p` 修改建议的诊断参数；通过 `--messages-json` 读取授权的消息列表。使用正式任务时，必须先冻结对应角色的真实评估参数。

脚本保存：

```text
outputs/flash_probe_C/
├── request.json      # 已构造的实际 HTTP 请求正文（不含认证头）
├── response.sse      # 接收到的原始 SSE 正文（非流式为 response.json）
├── reasoning.txt     # 服务端独立推理字段的聚合文本
├── answer.txt        # 最终回答正文
└── metadata.json     # 模式证据、usage、结束状态、模型名、异常等
```

脚本是 v1.0 手册随附的独立参考实现，不是 Claude Code 已验收的项目生产补丁。此前执行的离线模拟测试仅验证参考解析逻辑，不代表在公司服务器进行过新的真实 API 调用。

## 3. DeepSeek-V3.2：文档与既有观察需要对齐

### 3.1 公司文档接口

- URL：`https://aimpapi.midea.com/t-aigc/d-edp-deepseek-c/v1/chat/completions`
- 方法：POST。
- 文档请求/响应示例模型标签：`/model/DeepSeek`。
- 文档列出的必需头：`Authorization: Bearer <API_KEY>`、`Content-Type: application/json`。没有列出 `AIGC-USER`，不能自动套用其他三个接口的必需头；若实际获准部署另有要求，依据该部署配置。
- **模型版本边界：**该文档用通用 `/model/DeepSeek` 标签，没有给出能独立鉴定 V3.2 权重的版本号。先对照当前 V3.2 S₀/Evolver/SkillOpt 的实际 URL、模型名及授权服务，确认是否对应本路由。不得把另一条 V3.2 兼容路由的观察直接归入本接口。

文档中的请求参数：

| 参数                                     | 默认/说明                                                    |
| ---------------------------------------- | ------------------------------------------------------------ |
| `model`、`messages`                      | 必填；messages 角色 system、user、assistant                  |
| `temperature`                            | 0.7，范围 0–2；文档建议不要同时改 temperature 与 top_p       |
| `top_p`                                  | 1.0                                                          |
| `n`                                      | 1                                                            |
| `max_tokens`                             | None；输入与最大生成量不能超过实际上下文限制，文档未给数值上限 |
| `seed`                                   | None                                                         |
| `stop`                                   | 未指定停止序列；最多4个                                      |
| `stream`                                 | false                                                        |
| `stream_options`                         | 仅 `stream=true` 时可用；`{"include_usage":true}` 请求返回 usage |
| `logprobs` / `top_logprobs`              | false / None；后者按文档说明使用                             |
| `presence_penalty` / `frequency_penalty` | 0.0，范围 -2 到 2                                            |
| `repeated_penalty`                       | 1.0                                                          |
| `logit_bias` / `user`                    | None                                                         |

文档中的非流式返回包含 `message.content`、`role`、`model`、`usage.prompt_tokens/completion_tokens/total_tokens`；没有列出 `reasoning_content`、`reasoning` 或独立 `reasoning_tokens`。普通流式响应包含 `delta.content`，示例 `model` 可为空字符串，`finish_reason` 中间可为空字符串；正常结束示例为 `stop`、`matched_stop=1`，最后 `[DONE]`。启用 `include_usage` 时可出现独立 `choices=[]` 的统计块，且 ID 与生成块可能不同。

文档列出 400、403、500、503、504，但没有给出504的具体超时秒数，不得照搬 Flash/Pro 的5分钟。

### 3.2 必须保留的区别：文档未提供 Thinking 开关

**本次 V3.2 API 文档完全没有说明如何开启或关闭原生 Thinking，也没有声明默认模式。**

此前实验报告存在以下线索，但不是本接口完整验收：

- 历史使用 `enable_thinking=false` 的 V3.2 正式实验，缺少足以证明真实出站协议及独立推理的完整原件，不能直接定性为真实 OFF。
- 后续 V3.2 S₀ 有显式 `reasoning_effort="high"` 配置、非空 `reasoning_content` 及已保存独立推理轨迹的报告；生产记录的最终 HTTP payload/角色及路由证据仍需对应核实。
- 曾报告直接 HTTP 的 `thinking={"type":"disabled"}` 请求很快返回、独立推理为空。这是候选关闭方式的初步观察；当前材料不能确认与本路由、同一模型和同一受控配置完全一致。
- 曾报告不发送 Thinking 字段时返回较短正文、没有独立推理；这只是当时请求的可观察行为，不能证明该文档路由始终默认 OFF。
- `--target-effort none` 曾在实际出站时仍被包装层转换为 `reasoning_effort="high"`。该对照无效，不能用作 OFF 证据。
- 不能借用 Flash 的 `reasoning_effort="none"`、GLM 的嵌套 `enable_thinking` 或 Pro 的嵌套 `thinking` 并直接宣称适用。

### 3.3 文档基准请求（不带 Thinking 参数）

```json
{
  "model": "/model/DeepSeek",
  "messages": [
    {
      "role": "user",
      "content": "一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？"
    }
  ],
  "stream": false,
  "temperature": 0.7,
  "top_p": 1.0,
  "n": 1,
  "max_tokens": 8192
}
```

8192 为建议的诊断预算，并非文档默认值。本请求称为 **DEFAULT / 字段省略参照**，不直接命名为已验证 OFF。

流式版本额外设置：

```json
{
  "stream": true,
  "stream_options": {
    "include_usage": true
  }
}
```

非流式时不传 `stream_options`。保持每个模式的其他参数一致。

### 3.4 最小候选验证（仅在核实路由后执行）

优先离线定位已保存 V3.2 原始请求与响应，核实是否与 3.1 中的部署对应。如果实际生产路由不同，分别记录，不借用这个通用文档保证另一部署的行为。已有相同部署和协议的有效样本优先复用。

在匹配路由的前提下，优先候选 ON：

```json
{"reasoning_effort": "high"}
```

优先核对既有候选 OFF：

```json
{"thinking": {"type": "disabled"}}
```

这两个都是基于历史观察的**待验证请求片段，不是 V3.2 公司文档支持的正式写法**。不要把它们同时放在一个 payload 内。若此前 OFF 原件确实与该部署匹配，可用候选 OFF 做受控对照；若匹配证据缺失，允许把上述关闭字段作为明确标注的实验候选，或使用文档基准请求作为省略字段的参照。先确定并记录对照选择，不反复遍历参数。

计划最多4个初始组合：候选 ON 与候选 OFF/DEFAULT，各自非流式与流式。若前两次已发现路由拒绝、授权错误或候选开关根本不可用，可提前结束本模型并继续后续模型；不用为了填满表格而发送无意义请求。

特别注意：候选 ON 和候选 OFF 使用不同的参数体系，它们只能检验两种实际请求配置是否产生预期的可观察差异，不能视为同一个开关字段的严格单因素试验。若只是 ON 对 DEFAULT，结论必须写为“默认请求与候选 ON 的差异”，而不是“已验证 OFF”。

如果 `high` 返回有实质内容的独立推理，可确认该请求观察到了原生推理；如果对照请求无轨迹但文档不说明关闭语义，保留“OFF 未确认/与关闭一致但非官方合同”的限定，结合相同部署的明确对照与原始字段差异评价。若无任何独立字段或无法确认开关，结论为证据不足，不靠总 Token、速度或正确率补足。

## 4. GLM-5.2：默认 Thinking ON，使用嵌套 enable_thinking

### 4.1 公司文档接口

- URL：`https://aimpapi.midea.com/t-aigc/aimp-glm/v1/chat/completions`
- 方法：POST；模型标签：`glm-5.2`。
- 必需头：`AIGC-USER`（MIP账号）、`Authorization: Bearer <API_KEY>`、`Content-Type: application/json`。
- 默认思考模式，`stream` 默认 true；temperature=1、top_p=1、top_k=-1、repetition_penalty=1。
- `max_tokens` 限制最大输出。文档写“理论上不能超过模型能力上限202752 Token（输入+输入）”，疑似笔误；不自行确认是总上下文还是输出容量，不将202752当成已验收的输出上限。

### 4.2 明确的 Thinking 参数（DOC，待实测）

ON：

```json
{"chat_template_kwargs": {"enable_thinking": true}}
```

OFF：

```json
{"chat_template_kwargs": {"enable_thinking": false}}
```

正式调用必须显式设置，不依赖默认值。顶层 `enable_thinking`、`thinking.type`、`reasoning_effort`、嵌套 `thinking` 均未在此文档中定义为 GLM 开关，不能把其他模型的参数照搬到该路由。

完整诊断请求示例：

```json
{
  "model": "glm-5.2",
  "messages": [
    {
      "role": "user",
      "content": "一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？"
    }
  ],
  "stream": false,
  "chat_template_kwargs": {
    "enable_thinking": true
  },
  "temperature": 1.0,
  "top_p": 1.0,
  "max_tokens": 8192
}
```

### 4.3 独立推理字段与统计异常

文档明确说明思考内容独立于最终回答，非流式读取 `choices[0].message.reasoning_content`；流式示例中出现 `choices[0].delta.reasoning_content`（OFF 示例为 null），真实 ON 增量行为仍需验收。

非流式文档 ON 示例（数值来自文档，而非新实测）：

| 字段                        | 值                               |
| --------------------------- | -------------------------------- |
| `message.reasoning_content` | 非空，存在完整需求分析和草稿构思 |
| `usage.prompt_tokens`       | 48                               |
| `usage.completion_tokens`   | 1758                             |
| `usage.total_tokens`        | 1806                             |
| `usage.reasoning_tokens`    | **0**                            |
| `metadata.weight_version`   | `default`                        |

因此，GLM 的推理 Token 计数可靠性必须独立验收。非空实质推理轨迹与 `reasoning_tokens=0` 同时出现时，记录原生推理证据及计数不一致；不要因计数为0否定轨迹，也不要擅自修正为推算的 Token 值。当前不能判定是文档示例问题还是服务端计数实现问题。

流式文档：

- 中间 `finish_reason` 可为 `""` 或 `null`。
- 正常结束示例为 `finish_reason="stop"` 且 `matched_stop` 非空（示例值151336）；随后 `[DONE]`。
- 文档的 OFF 流式示例没有最终 usage 块；因此缺失 usage 是需独立记录的统计可用性问题，不自动视为 Thinking 失败。
- 必须独立处理可能存在的 usage 数据块，不自行制造 `reasoning_tokens`。

### 4.4 验收与现有 Run 的必要核查

按第8节的 A/B/C/D 四组合，分别设置嵌套 `enable_thinking` 与 `stream`；同一题、相同预算和采样配置。只缺哪组证据补哪组。

离线核查当前名义上的 GLM OFF 正式运行是否真正发送了 `chat_template_kwargs.enable_thinking=false`，有没有被默认 ON、顶层字段、其他模型适配器覆盖。检查现有原始响应的独立推理字段和实际模型路由；没有证据则标记未知，不因正确率或总 Token 倒推。保护当前进程和既定协议。

## 5. DeepSeek-V4-Pro：默认 OFF，使用嵌套 thinking

### 5.1 公司文档接口

- 直接 HTTP URL：`https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-pro/v1/chat/completions`
- OpenAI SDK base_url：`https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-pro/v1/`
- 方法：POST；模型标签：`deepseek_v4`。
- 必需头：`AIGC-USER`、`Authorization: Bearer <API_KEY>`、`Content-Type: application/json`。
- 默认非思考模式。服务暂支持200K上下文，`max_tokens` 默认32K。不得把200K直接当成输出预算，也不要未经实测承诺64K。
- 文档列出的504响应超时为5分钟。流式是否绕开服务端总超时未验证。

### 5.2 Thinking 参数（DOC，待实测）

ON：

```json
{"chat_template_kwargs": {"thinking": true}}
```

OFF：

```json
{"chat_template_kwargs": {"thinking": false}}
```

完整诊断请求：

```json
{
  "model": "deepseek_v4",
  "messages": [
    {
      "role": "user",
      "content": "一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？"
    }
  ],
  "stream": false,
  "chat_template_kwargs": {
    "thinking": true
  },
  "temperature": 1.0,
  "top_p": 1.0,
  "max_tokens": 8192
}
```

采样值和8192为本手册建议的诊断配置，非 Pro 文档中声明的默认采样值或输出预算。Flash 与 Pro 的 model 相同，不能使用 Flash URL 加 Pro 开关来证明 Pro。

OpenAI SDK 参考（文档使用 `extra_body` 传递自定义字段；本轮验收仍优先直接 HTTP）：

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-pro/v1/",
    api_key=os.environ["AIGC_API_KEY"],
    default_headers={"AIGC-USER": os.environ["AIGC_USER"]},
    max_retries=0,
)

response = client.chat.completions.create(
    model="deepseek_v4",
    messages=[{"role": "user", "content": "一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？"}],
    stream=False,
    max_tokens=8192,
    extra_body={"chat_template_kwargs": {"thinking": True}},
)
```

`extra_body` 是 SDK 参数；最终 HTTP 请求中的 `chat_template_kwargs` 应位于 JSON 顶层，不应出现名为 `extra_body` 的额外嵌套。

### 5.3 文档中的不一致与返回边界

| 项目               | 文档观察                                                  | 验收要求                                                     |
| ------------------ | --------------------------------------------------------- | ------------------------------------------------------------ |
| 推理字段名称       | 开头称 `reasoning`；JSON/SSE 示例均为 `reasoning_content` | 从原始响应确认实际字段；两者分别保留，不盲目合并             |
| 推理正文           | 非流式示例仅“思考：”，流式仅展示“思考”片段                | 验证聚合后是否有实质独立推理，而非只有标记；不设任意 Token 长度阈值 |
| `reasoning_tokens` | 示例没有该字段                                            | 保留缺失，不补0；不作为模式失败                              |
| 流式 model         | 示例为空字符串 `""`                                       | 原样保存；区分标签缺失、空值与非空不匹配                     |
| 结束原因           | 中间 `finish_reason=""`；结尾 `stop`；`stop_reason=null`  | 保留真实值，不要求 Pro 的 `matched_stop` 必须非空            |
| usage              | 末尾单独数据块、`choices=[]`；ID可能不同                  | 正常解析并关联同一 HTTP 流                                   |
| 文档标题           | “流式+非思考+合并思考字段”与其他示例有歧义                | 不把响应示例无依据地归给 OFF 组，实际做 ON/OFF 对照          |

文档的非流式 usage 示例：prompt_tokens=46，completion_tokens=175，total_tokens=221，没有独立推理计数。流式独立 usage 示例：46、297、343；均不是本轮实测。

### 5.4 验收与历史基线核查

按第8节 A/B/C/D 四组合，仅改变嵌套 `thinking` 与 `stream`。保存实际 `reasoning_content`、`reasoning` 及 `content` 的字段名、原值与聚合结果；如果两个独立字段同时存在，先核实语义，不能自动拼接重复内容。

离线核查之前 Pro 基线是否确实使用 Pro 专属路由、`model=deepseek_v4` 与显式 `chat_template_kwargs.thinking=false`。证据缺失时只标记，不重跑。SSE 中 model 空字符串不能证明切换模型，也不能单凭请求模型标签证明后端实际权重；必要时用同部署的其他非流式响应和服务记录辅助核实。


## 6. 统一调用和响应采集规范

### 6.1 共享直接 HTTP 参考

在既有实验环境中使用 Python 3 与 `requests` 即可，不需要 GPU。本节是可用于改造现有探针的参考代码，并未在公司服务器执行。优先复用已有合规探针与授权配置，不新建复杂框架。

按模型和第8节实验组构造完整 `payload`（见第2–5节），同一模型的 paired ON/OFF 使用对应字段，不能通过一个统一参数把不同模型强行转换为 `reasoning_effort`。不要混入其他 Thinking 字段，也不要启用未经文档或既有证据支持的 `stop`、额外模板设置或自动模型回退。

以下函数只执行一条请求，保存实际准备发送的请求体和收到的原始响应字节，供后续 JSON/SSE 离线解析。它不自动发起测试，也不判定验收，不是完整生产客户端。使用前由 Claude Code 从当前环境取得该路由已获授权的凭据；V3.2 文档未要求 MIP 账号，不擅自将它列为必需项。

```python
import json
import time
from pathlib import Path

import requests

ENDPOINTS = {
    "flash": "https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-flash/v1/chat/completions",
    "v32": "https://aimpapi.midea.com/t-aigc/d-edp-deepseek-c/v1/chat/completions",
    "glm": "https://aimpapi.midea.com/t-aigc/aimp-glm/v1/chat/completions",
    "pro": "https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-pro/v1/chat/completions",
}

MODELS = {
    "flash": "deepseek_v4",
    "v32": "/model/DeepSeek",
    "glm": "glm-5.2",
    "pro": "deepseek_v4",
}

def capture_one(provider, payload, key, output_dir, account=None):
    if payload["model"] != MODELS[provider]:
        raise ValueError("Unexpected request model for this profile")
    headers = {
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
    }
    if provider != "v32":
        if not account:
            raise ValueError("MIP account required by this route's document")
        headers["AIGC-USER"] = account
    elif account:
        # Only supply if the authorized V3.2 deployment actually requires it.
        headers["AIGC-USER"] = account

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    metadata = {"endpoint": ENDPOINTS[provider], "http_status": None,
                "request_model": payload["model"], "transport_error": None}
    raw_name = "response.sse" if payload["stream"] else "response.json"
    started = time.monotonic()

    with requests.Session() as session:
        req = requests.Request("POST", ENDPOINTS[provider],
                               headers=headers, json=payload)
        prepared = session.prepare_request(req)
        # 保存最终准备发送的请求正文，不保存真实认证头。
        body = prepared.body
        if isinstance(body, str):
            body = body.encode("utf-8")
        (output / "request.json").write_bytes(body)
        settings = session.merge_environment_settings(
            prepared.url, {}, True, None, None
        )
        try:
            with (output / raw_name).open("wb") as file:
                with session.send(
                    prepared, timeout=(10, 360),
                    allow_redirects=False, **settings
                ) as resp:
                    metadata["http_status"] = resp.status_code
                    metadata["content_type"] = resp.headers.get("Content-Type")
                    for chunk in resp.iter_content(chunk_size=4096):
                        if chunk:
                            file.write(chunk)
                            file.flush()
        except requests.RequestException as exc:
            metadata["transport_error"] = type(exc).__name__
        finally:
            metadata["elapsed_seconds"] = time.monotonic() - started
            (output / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
    return metadata
```

这里 `session.send` 的客户端 `stream=True`（来自 `settings`）用于捕获原始响应体；真正控制服务器流式生成的，是 JSON 中的 `payload["stream"]`。`timeout=(10,360)` 是建议的客户端连接/读取超时，不是服务端超时或总运行时长限制。部署变化时应确认 URL 和模型标签，不自动更改固定 profile；如合法新部署的标签不同，单独建记录。

### 6.2 非流式解析

只从原始 JSON 的 `choices[].message` 读取字段。检查 HTTP 状态、JSON 完整性与服务端 error 对象。保留 `reasoning_content`、`reasoning`、`content`、`finish_reason`、`stop_reason`、`matched_stop`、`usage` 和模型标签实际状态；不以 `.get(..., 0)` 把缺失统计替换成0。

```python
import json

data = json.loads(raw_response_bytes.decode("utf-8"))
choice = data["choices"][0]
message = choice["message"]

reasoning_fields = {
    name: {
        "present": name in message,
        "value": message.get(name),
    }
    for name in ("reasoning_content", "reasoning")
}
answer = message.get("content")
usage = data.get("usage")
finish_reason = choice.get("finish_reason")
```

上述示例仅展示字段读取。未完成或异常的响应要保留原件和解析错误，不假定每次都有 `choices[0]`。

### 6.3 流式 SSE 解析

同一 HTTP 响应流中可能先后出现推理增量、正文增量、结束标志、独立 usage 与 `[DONE]`。遵循事件边界而不是网络分块。Flash 已实测的独立增量路径是 `choices[*].delta.reasoning_content`；GLM/Pro 的文档也有该字段，V3.2 需从实测确定。

结构示意（不是新实测原文）：

```text
data: {"choices":[{"index":0,"delta":{"reasoning_content":"<推理片段>","content":null},"finish_reason":""}],"usage":null}

data: {"choices":[{"index":0,"delta":{"content":"15/28"},"finish_reason":"stop"}]}

data: {"choices":[],"usage":{"completion_tokens":100}}

data: [DONE]
```

统一规则：

1. 按 SSE 空行边界组装 `data:`，兼容 CRLF、多 data 行及 UTF-8 跨块。保留原始响应，不把收到的单个 TCP 块当作完整 JSON。离线重放应使用同一解析逻辑。
2. 按 `choices[].index` 分别聚合 `delta.reasoning_content`、`delta.reasoning` 和 `delta.content`。保留字段缺失、null、空串、只有标记、非空文本的区别。如果两个推理字段同时出现，保留两份原始轨迹，核实协议后才选择标准字段，不能直接拼成两倍长度。
3. `usage` 独立于 `choices` 处理；`choices=[]` 的数据块不能跳过。不能只因同一 HTTP 流中的 usage ID 不同而忽略它。GLM 或 Pro 缺少独立推理 Token 计数时不伪造。V3.2 流式启用 `stream_options.include_usage=true`。
4. `finish_reason=""` 和 `null` 常为中间态，不能当作终态或把后来 `stop` 误判为冲突；原样保留中间值。最终只记录服务端真实终态。保留 `matched_stop`、`stop_reason`，按模型文档解释，不统一硬编码。
5. 即使已收到 `stop` 也继续读取后续 usage 和 `[DONE]`。保存是否收到 `[DONE]`、传输异常及解析错误；HTTP 200 并不意味着完整。
6. 正文与推理严格分离。如果正文为空，不得用独立推理回填答案或 Skill，也不得从中抽取选项作为正式数学答案。
7. 响应 `model=""` 或字段不存在单独标注。非空返回模型不符时停止受影响路径；空值不是错配的充分证据，需结合路由及服务证据判断身份。不得补造响应标签。
8. 正式保存轨迹指服务端公开返回的文本，不宣称获得所有内部计算。只有普通正文推导、`<think>` 标签或“思考”占位标记不够证明有可观察的原生实质推理；不要要求模型在正文中伪造思维链。

### 6.4 旧补丁与旧脚本的适用范围

2026-12-15 汇报：`scripts/xmodel_skillopt_patch_stream.py` 已修复正文为空时用推理回填、客户端自行补造 `stop`/`length` 的行为；5项离线回归及两条真实 Flash SSE 离线重放通过。这是已汇报的解析修复，不等于所有生产路径验收；当时未改正在运行的进程。

v1.0 的 `flash_thinking_probe.py` 是固定 Flash 路由、`high/none` 的参考脚本。其对 `reasoning_tokens=0`、空模型标签及中间 finish_reason 的判断不能直接套用于其他部署。可复用原始响应保存方法，不复用 Flash 专属验收规则。尤其注意 GLM 的统计异常、Pro/V3.2 的空流式模型标签，以及中间 `finish_reason=""`。

只做与本轮直接相关的离线兼容性修复；不启动大型代码重构。检查旧实验影响时以实际调用过的代码版本和原始记录为准，有原件优先离线重解析；缺少原件标为证据不足，不全盘否定历史结果。

## 7. 验收判据：四种状态独立记录

每个请求分别记录：

1. 配置意图：ON、OFF 或 DEFAULT；真实出站参数及适用部署。
2. 原生推理证据：实际字段及是否返回有实质内容的轨迹；模式对照是否闭合。
3. 统计可用性：usage 是否存在、独立 reasoning_tokens 是否可用、有无矛盾。
4. 任务和传输状态：模型身份标签、HTTP、解析、结束原因、正文/编辑是否完整、评分（如适用）。

| 观察结果                                                | 判定                                                         |
| ------------------------------------------------------- | ------------------------------------------------------------ |
| ON + 有实质内容的独立推理字段                           | 该请求有原生 Thinking 的直接可观察证据；仍需对应部署的 OFF 对照来确认开关控制 |
| ON + 推理字段有内容但 `reasoning_tokens` 未返回         | 直接推理证据仍成立；统计缺失独立记录                         |
| GLM ON + 实质推理 + `reasoning_tokens=0`                | 原生推理证据与计数不一致分别记录；不能因0否定轨迹            |
| Pro ON + 仅“思考：”标记，无实质推理                     | 有字段但轨迹证据不足，不能称完整思维链保存已通过             |
| 明确 OFF + 完整响应无独立推理，且同部署 ON 返回独立轨迹 | 支持 OFF 与接口合同一致；不声称证明内部完全没有计算          |
| V3.2 未传字段且无轨迹                                   | 只能记录 DEFAULT 请求的可观察结果，不自动等价已验证 OFF      |
| OFF 却有实质独立推理                                    | 配置意图与观察冲突，核查实际出站开关/部署；不判 OFF 通过     |
| ON + 推理非空 + length + 正文空                         | Thinking 有证据；任务未完成                                  |
| ON + 原生字段缺失/为空                                  | 不能确认可观察原生 Thinking；可能为不支持、未暴露或解析问题，进一步区分 |
| 原始 SSE 有推理，保存文件为空                           | 优先排查解析或持久化；不能用客户端缺失否定服务器响应         |
| 正文有详细推导，独立字段缺失或 null                     | 正文推导不是原生模式证据                                     |
| 只有大量总 Token、耗时较长或准确率更高                  | 不构成 Thinking 证据                                         |
| 模型标签为空                                            | 标签未验证，不自动判定模型切换或身份通过                     |

模式、统计及任务三者均不能互相代替。`reasoning_content` 的接口语义及对照是核心；`reasoning_tokens` 是可能有用的辅助直接统计字段，但依部署不同可能缺失、为零或异常。不要把任何模型的计数实现作为其他模型的硬性门槛。

## 8. 一次统一验证任务：顺序、预算与停止条件

### 8.1 统一题目

> 一个袋子里有5个红球和3个蓝球，不放回抽取3个球，恰好抽到2个红球的概率是多少？

正确答案为 `15/28`。它只用于确认存在正常最终作答，不能用它评估模型推理能力。

建议诊断 `max_tokens=8192`，各模型内部保持一致：V3.2 使用文档默认温度0.7、top_p=1.0，其余建议 temperature=1.0、top_p=1.0。Flash 历史四组的实际参数以已保存请求为准，不把建议值冒充历史数值。对照不注入 Skill，不修改任务文本，不添加要求展示思考的指令。若复用旧证据，注明原题、配置和与本轮对照的可比性；不能将不同题目、路由或参数的响应伪装成完整受控四组。

### 8.2 验证矩阵

| Group | 意图          | stream | V3.2                                           | GLM                                          | Pro                                   |
| ----- | ------------- | ------ | ---------------------------------------------- | -------------------------------------------- | ------------------------------------- |
| A     | ON            | false  | `reasoning_effort=high`（候选）                | `chat_template_kwargs.enable_thinking=true`  | `chat_template_kwargs.thinking=true`  |
| B     | OFF / DEFAULT | false  | 第3.4节冻结的参照                              | `chat_template_kwargs.enable_thinking=false` | `chat_template_kwargs.thinking=false` |
| C     | ON            | true   | A 的候选 + `stream_options.include_usage=true` | `chat_template_kwargs.enable_thinking=true`  | `chat_template_kwargs.thinking=true`  |
| D     | OFF / DEFAULT | true   | B 的参照 + `stream_options.include_usage=true` | `chat_template_kwargs.enable_thinking=false` | `chat_template_kwargs.thinking=false` |

V3.2 的候选参数不是文档声明。执行前先核对实际部署及已有证据，选定 B/D 的参照配置。任何模型的 `stream` 必须实际出站，不允许被封装强制改成其他值。

### 8.3 具体执行顺序

1. **Flash：**核对已有四组的报告和路径，复用，不新增请求。若原始文件无法访问，保留“已汇报通过/原件未重核”说明，不为此默认重复整个验收。
2. **V3.2：**先确认当前实验真实 URL/模型标识以及旧 ON/OFF 证据属于哪个路由；只补最少组合。若无法确认服务身份或候选开关，记录 PARTIAL/BLOCKED，继续下一模型。
3. **GLM：**按文档嵌套开关验证缺失的组合，尤其注意 `reasoning_tokens=0` 与原生推理并存的可能；离线核对现有 GLM Run 的实际 OFF 参数。
4. **Pro：**确认专属路由，核实字段名及实质轨迹，保留 SSE 空模型标签与缺失推理计数。
5. 每完成一个模型即反馈结果并更新同一手册的状态与原件索引；最后提交统一对照表和必要生产适配建议。

每个待验证模型最多4个初始新请求，按 A/B/C/D 缺项补齐，允许采用既有可比真实样本而减少调用。整批不超过12个初始新增请求（含错误/超时），不自动重试。若在预算内需要改进一个明确的失败请求，说明原因、记录额外尝试并使用尚未消耗的额度；不为追求漂亮结果重采样。遇到共享 RPM 限流，优先保护正在进行的正式实验，降速或暂缓该诊断，不盲目并行。

### 8.4 停止条件

同一部署的 ON/OFF 对照能说明模式差异，且流式/非流式均获得所需直接证据，即停止该模型的开关验收。不测低/高/极高力度网格，不做几十题正确率比较，也不测试默认模式除非这是 V3.2 当前必须使用的参照。

若候选不支持、响应异常、字段未暴露、服务不可用或额度不足，在此轮给出 PARTIAL、FAIL 或 BLOCKED 及证据，而不是不断尝试。记录待核实事项，不阻碍其他模型。模式可观察性不充分时不要把 PASS 写进正式手册。

## 9. 正式数学研究接入与成本约束

接口验证不是 Solver/Optimizer 生产验收。该阶段结束后，如现有研究需要选择一个模型开展全 Thinking 三臂，仅对该模型的真实生产路径补必要的证据；无需对所有四模型开展完整进化实验。

共享的是逻辑配置和证据保存，不是供应商开关字段：

```text
S₀ / SkillOpt / Evolver
    → explicit model profile + role + thinking intent + budget
    → provider-specific request fields
    → actual HTTP payload + company API
    → raw JSON / SSE
    → separate reasoning / answer / usage / status
    → frozen scoring and evolution
```

| 生产调用           | 需要的最少证据                                               |
| ------------------ | ------------------------------------------------------------ |
| S₀ Solver          | 正确实际路由/模型/参数、独立推理、真实数学答案               |
| SkillOpt Solver    | 与 S₀ 的对应 Solver 配置一致                                 |
| SkillOpt Optimizer | 正确模型、真实独立推理、正常 Skill 编辑                      |
| Evolver Solver     | 与 S₀ 的对应 Solver 配置一致                                 |
| Evolver Optimizer  | 与 SkillOpt Optimizer 的模型、Thinking 与预算配置匹配，实际有效编辑 |

优先利用已执行合法请求或正式运行的第一个真实调用做验收，不为了检查开关再评估完整题库。Solver 与 Optimizer 预算可不同，但方法间对应角色公平匹配。防止底层2048/4096的隐性上限、默认模型覆盖、模式静默回退及全局 monkey patch 污染不同角色。

此前 SkillOpt 冒烟报告中出现 `Qwen/Qwen3.5-4B`：先区分默认字符串、日志标签、最终 HTTP 请求和实际远程服务；不能据此直接断言本地或远程真的执行了该模型。实验环境无需 GPU，不下载、不部署额外模型。对已有记录离线查证；后续在真实出站边界检查模型及路由，不允许非预期模型静默进入正式比较。

正式三臂要求同题集、初始 Skill、Solver 模型/采样/评分协议，优化方法采用公平的 Optimizer 配置和预算规则；不改变正在运行的协议。select65 不能视为 select71 的等价替代，test106 不参与候选选择、参数调节或开关测试。不要因为 Thinking 实测成功而预先宣称算法收益。

预算与失败处理：

- 区分推理力度、上下文窗口、最大生成预算。Flash/Pro 文档的默认32K不是所有部署的统一上限；GLM 的202752描述有疑点，V3.2 未给出数值上限。
- 固定预算下模型返回 `finish_reason=length` 且无有效答案时，按预先冻结的任务评分协议计失败或相应状态；不把它当网络异常无限重试。
- HTTP 400/401/403/404/415/419/429/500/503/504 等按具体路由文档和实际响应记录。Flash 文档另外列出413请求体超过10MB。GLM 本次提供的文档没有响应码/超时细则；V3.2 文档未给504具体时限。不要给所有路由统一赋予5分钟限制。
- Flash/Pro 文档中的504为5分钟；既有 Flash 四请求未触及上限，不证明流式可以绕开网关超时。区别客户端连接、读取超时与服务端总超时。
- 所有请求遵循公司授权及频率限制，不跨越权限、不暴露凭据、不自动更换 Key、路由或模型。历史和现有运行结果不因本轮发现某条路径异常而自动作废。

## 10. 统一证据归档与逐模型反馈模板

本节是 Claude Code 回填的位置。保留已通过的 Flash 记录，其余模型补充实际结果；不新增独立的模型指令文件。

### 10.1 证据目录

Flash 已有证据（本轮已在实验服务器复核，原件不随手册分发）：

| 组       | 原始响应                                            |
| -------- | --------------------------------------------------- |
| A        | `outputs/flash_protocol_20261215/A/response.json`   |
| B        | `outputs/flash_protocol_20261215/B/response.json`   |
| C        | `outputs/flash_protocol_20261215/C/response.sse`    |
| D        | `outputs/flash_protocol_20261215/D/response.sse`    |
| 完整验收 | `docs/flash_native_thinking_acceptance_20261215.md` |

其他模型建议使用同一批次根目录（时间戳由实际运行确定，不覆盖旧文件）：

```text
outputs/thinking_protocol_<run_id>/
  v32/{A,B,C,D}/
  glm/{A,B,C,D}/
  pro/{A,B,C,D}/
```

每个请求保存：

- `request.json`：最终准备发送的真实 payload，无认证头；元数据另记实际 URL、请求模型和授权服务标识（不含敏感凭据）。
- `response.json` 或 `response.sse`：收到的原始响应；异常时也保留可用的部分响应。
- `reasoning.txt`：来自已确认独立字段的服务端推理；若字段有歧义，可另保存 `reasoning_content.txt`、`reasoning_field.txt`，不盲目合并。
- `answer.txt`：最终正文或编辑内容，不用推理填充。
- `metadata.json`：时间、模型、请求及返回标签、角色、真实参数、HTTP/异常、各推理字段存在状态与实际字段名、usage、finish_reason、matched_stop、stop_reason、DONE、任务状态与验收结果。标注新请求、原件复用或文档示例；后者不计实测。
- 如需保存摘要或对外分享，只提供授权允许的脱敏样本；原始推理、题库、内部路径按公司要求限制访问。不得将真实 API Key、MIP 账号等凭据写入共享报告。

建议保留原始请求与响应哈希用于复核。若复用已有证据，记录原始路径和实际日期而非复制改名后冒充新运行。

### 10.2 当前统一验收总表

| 模型  | ON 非流式                 | OFF 非流式       | ON 流式                   | OFF 流式         | 默认模式           | 当前结论                  |
| ----- | ------------------------- | ---------------- | ------------------------- | ---------------- | ------------------ | ------------------------- |
| Flash | PASS，65 reasoning tokens | PASS，null/0     | PASS，13个非空推理增量/48 | PASS，null/0     | 文档 OFF；未单独测 | 四组已汇报通过；0新增请求 |
| V3.2  | 文档路由未测 | 文档路由未测 | 生产路由 ON 已验证；非文档路由 | 文档路由未测 | 文档未声明 | **PARTIAL**（生产路由）；**BLOCKED**（文档路由授权未核实） |
| GLM   | PASS，`message.reasoning_content` 非空 | PASS，字段为 `null` | PASS，302 个非空 `delta.reasoning_content` | PASS，字段缺失 | 文档 ON；未单独测 | **PASS**：四组 HTTP 200，原生推理证据闭合；计数未返回 |
| Pro   | 未执行 | 未执行 | 未执行 | 未执行 | 文档 OFF；未单独测 | **BLOCKED**：已配置 Key 对应共享网关，专属路由授权未核实 |

### 10.3 本轮实际复核（2026-12-15）

- **Flash：**A/B 的 JSON 和 C/D 的 SSE 原件均在，metadata 的 HTTP 200、`stop` 和 reasoning tokens 65/0/48/0 与旧报告一致。复用 4 条，0 新增。
- **V3.2：**复用 1 条已录制的真实 SkillOpt Solver 流式请求（同为抽球题，但有初始 Skill，不能与本轮无 Skill 对照混算）。`outputs/diagnostics/skillopt-model-identity-20261215/{request.json,response.sse,metadata.json,reasoning.txt}` 可核：`aimp-deepseek/v1`，请求和回显均为 `/model/DeepSeek-V3.2`，`reasoning_effort=high`，`stream=true`，HTTP 200，非空 `delta.reasoning_content`，usage 报 133，`stop`、`[DONE]`，任务成功。手册的 `d-edp-deepseek-c/v1` 是不同路由，模型示例也不同；没有找到对应授权配置，0 新增。未确认该文档路由、正式 OFF 或完整两种传输对照。

- **GLM 直接 HTTP：PASS。** `aimp-glm/v1/chat/completions`，请求及回显同为 `glm-5.2`，固定抽球题、无 Skill，`temperature=top_p=1.0`、`max_tokens=8192`。复用 0 条、新增 4 次、无重试，全部 HTTP 200。原件：`outputs/thinking_protocol_20261215/glm/{A,B,C,D}/`（脱敏请求、原生 JSON/SSE、独立轨迹与最终答案、元数据）。

| GLM 组 | 实际出站 `enable_thinking` / `stream` | 原始推理字段 | usage | 结束与任务 |
| --- | --- | --- | --- | --- |
| A | `true / false` | `message.reasoning_content` 非空 | 有；无 `reasoning_tokens` | `stop`，15/28 |
| B | `false / false` | `message.reasoning_content` 为 `null` | 有；无 `reasoning_tokens` | `stop`，15/28 |
| C | `true / true` | `delta.reasoning_content`：302 非空、1 空字符串、86 缺失 | 独立 SSE 块；无 `reasoning_tokens` | `stop`、`[DONE]`，15/28 |
| D | `false / true` | 582 个所选 choice 均缺失该字段 | 独立 SSE 块；无 `reasoning_tokens` | `stop`、`[DONE]`，15/28 |

四组末尾均为 `matched_stop=154827`、`stop_reason=null`；未见 `reasoning` / `reasoning_text` 别名。OFF 正文有推导，不是原生轨迹。服务端这四次未提供独立 Token 计数，与文档示例填 0 不同，不用 0 代填。仅验显式开关，未测默认模式。

- **GLM 正式路径离线核对：**历史 `outputs/xmodel/glm-5.2_s0_20261214_093249/launch.log` 确认装了 stream、thinking-off 和 force-stream 补丁；`scripts/xmodel_evolver_glm_launch.py:82` 先装流式再装 `enable_thinking=False` 的外层注入。证明配置意图和代码顺序，不把它冒充正式请求的原始抓包。
- **Pro：**现有项目配置的 `deepseek-v4-pro` 使用 `llm-openai-api` 共享网关、请求模型 `deepseek-v4-pro`；不是手册的 `aimp-deepseek-v4-pro/v1` + `deepseek_v4`。没有找到专属路由的授权配置，0 新增，不跨路由使用 Key。嵌套 `thinking=true/false` 仍为 DOC，不是实测。

### 10.3.1 单模型反馈模板

每个模型提交一次以下紧凑反馈，继续下一个模型，无须等待审批：

```text
模型/实际部署：
实际 URL / 请求 model / 返回 model：
证据日期、代码版本和原件目录：
复用请求数 / 新增 HTTP 尝试数（含失败）：
经核实的 ON 参数：
经核实的 OFF 参数（若仅 DEFAULT，明确写 DEFAULT）：
非流式原生推理字段：
流式原生推理字段：
usage 与 reasoning_tokens 可靠性：
模式验收：PASS / PARTIAL / UNVERIFIED / FAIL / BLOCKED
原生推理保存是否完整：
任务与传输完成情况：
历史正式运行的配置核查结论及证据缺口：
已确认的客户端问题 / 必要下一步：
```

附四组实际记录，不填预期结果冒充实测：

| Group | 真实出站参数与 stream | HTTP | 原始推理字段状态 | usage / reasoning_tokens | 结束原因 / matched_stop / DONE | 最终答案 | 证据路径 / 验收 |
| ----- | --------------------- | ---- | ---------------- | ------------------------ | ------------------------------ | -------- | --------------- |
| A     | 待填写                | —    | —                | —                        | —                              | —        | —               |
| B     | 待填写                | —    | —                | —                        | —                              | —        | —               |
| C     | 待填写                | —    | —                | —                        | —                              | —        | —               |
| D     | 待填写                | —    | —                | —                        | —                              | —        | —               |

如果只是完成一部分组合，用“复用”“未执行”“失败”“DEFAULT参照”分别标注，不为了完整表格补造数字。最好提供 ON/OFF 的脱敏原始响应样例或确切路径，让用户可直接核实实际字段，不要仅汇报推理长度、总 Token 或正确率。

### 10.4 最终交付

在本文件中更新第1节、各模型验收状态和第10节总表。最终汇报经过验证的每个模型开关、响应字段与客户端解析差异，累计 API 尝试数量、未解决问题、证据路径及生产路径需要的最小适配。仅新增必要的证据文件和日志，不拆成四份指令手册。

## 11. 资料来源、未验证事项与版本变更

本版来源：

- v1.0《DeepSeek Flash 原生 Thinking 调用与验收手册》及用户提供的公司 Flash API 文档内容。
- 用户转述的2026-12-15 Flash 四组真实 HTTP 验收、客户端修复及 V3.2 阶段诊断报告。
- 用户提供的 GLM-5.2 公司 API 文档（开关、请求/响应示例）。
- 用户提供的 DeepSeek-V4-Pro 公司 API 文档（请求参数、SDK 示例、响应码与 JSON/SSE 示例）。
- 用户提供的 V3.2 相关公司 API 文档（`d-edp-deepseek-c` 路由、`/model/DeepSeek` 示例、请求及响应定义）。

v2.0 将三份待验收接口资料与统一执行指令合并进原手册；保留 Flash 四请求的实测数据，修正跨模型不可直接共享的计数、结束状态和模型标签判据。V3.2 的候选开关来自历史观察，并非所提供文档定义。诊断顺序、8192预算、采样值、12次初始新增请求上限以及参考代码是本版提出的节约成本方案，不是公司文档的硬性要求。

本版作者未直接访问公司服务器，未独立打开服务器上的原始验收文件，未发送任何新增模型 API 请求。Flash 验收数字来自用户提供的实测汇报；GLM、Pro 和 V3.2 新验证结果尚待回填。实际后端权重、服务侧参数映射、长推理超时与各正式生产路径仍按证据分别判定。红区及旧网关不自动适用本验收结论。

**结束原则：四个模型统一组织、逐个验收、逐个反馈、同一文档更新；已验证的不重复验证，文档未声明的不猜作事实。**
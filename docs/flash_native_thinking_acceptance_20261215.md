# 公司 Flash 专属接口：原生 Thinking 最小验收（2026-12-15）

## 结论

在 `https://aimpapi.midea.com/t-aigc/aimp-deepseek-v4-flash/v1/chat/completions`，请求及回显模型均为 `deepseek_v4`。**顶层 `reasoning_effort: "high"` 与 `"none"` 的原生 Thinking 对照通过，流式和非流式均通过。** 四次即停，不追加诊断，不从长度或耗时推断模式。

固定同一道抽球题，无 system/Skill、不要求展示推理；`temperature=top_p=1.0`，`max_tokens=8192`，没有其他 Thinking 参数；原生 HTTP POST，无 SDK、无项目封装、无重试。来源：`scripts/diag_flash_native_thinking.py`。

| 组 | 出站 | 原始 `reasoning_content` | `usage.reasoning_tokens` | 传输 | 最终任务 |
|---|---|---|---:|---|---|
| A | `high`, 非流式 | `message` 非空 | 65 | HTTP 200，JSON | `stop`，答案 15/28 |
| B | `none`, 非流式 | `message` 为 `null` | 0 | HTTP 200，JSON | `stop`，答案 15/28 |
| C | `high`, 流式 | `delta` 13 个非空、22 个 `null` | 48 | HTTP 200，SSE、`[DONE]` | `stop`，答案 15/28 |
| D | `none`, 流式 | `delta` 86 个 `null` | 0 | HTTP 200，SSE、`[DONE]` | `stop`，答案 15/28 |

C/D 均有空 `choices` 的 usage 数据，可独立读取；本次 usage ID 恰与生成 ID 相同，回归另覆盖不同 ID。四组均未见 `reasoning` / `reasoning_text`。B/D 的正文**仍有完整推导**，它不是原生轨迹。A/B 无 SSE 结束符是正常格式差异。最慢不足 5 秒，本轮没有测到 300 秒限制，也不能据此证明流式能避开该限制。没有验证省略参数的默认行为、嵌套整数、其他 effort 档位或红区。Flash 专属路由结果不覆盖 `llm-openai-api` 或 `aimp-glm` 的 Flash 部署；请求别名也不足以验证后端具体权重版本。

### 可直接复核的脱敏样例

- ON（真实 JSON）：`outputs/flash_protocol_20261215/A/response.json`；OFF（真实 JSON）：`outputs/flash_protocol_20261215/B/response.json`。
- ON/OFF 原始 SSE：`outputs/flash_protocol_20261215/{C,D}/response.sse`。
- 每组 `request.json`（请求头已脱敏）、`metadata.json`、`reasoning.txt`、`answer.txt`；OFF 的 `reasoning.txt` 为空，原始字段仍可查为 `null`。归档在本地忽略目录，不随 git 发布。

## 已确认的调用链差异

- Flash 专属接口与旧共享网关是两个路由。当前跨模型 SkillOpt launcher 的 Flash 映射仍是共享网关，不可拿上表直接为它验收。GLM launcher 可显式注入 `chat_template_kwargs.enable_thinking=false`，这只能证明代码构造的配置，不证明 GLM 部署上的 ON/OFF 生效。V3.2 现有生产记录保留 `reasoning_effort=high` 和独立响应推理，但本轮没有为 V3.2 或 GLM 重跑 HTTP 对照。
- `scripts/xmodel_skillopt_patch_stream.py` 旧补丁在正文为空时将推理填回正文、丢弃独立全文、且会合成结束原因；只改这一路解析。新的聚合保留独立字段、服务端结束原因、usage、响应 ID 与 `[DONE]` 状态。离线 5 项回归通过，另将本轮 C/D 真实 SSE 离线喂给该补丁，推理、答案、usage、ID 和结束状态与独立解析一致。**离线重放不是生产调用。** 补丁仅由后续显式启用的进程加载，当前运行不改。
- APPS-Plus 的独立 rewriter helper 实际走 `chat_target`，并有 4096 请求上限的调用点；不能只用配置中的 Optimizer cap 或角色名推断出站。仓库镜像 backend 与 SkillOpt launcher 实际加载的外部 backend 也不等价（镜像 `del reasoning_effort`，外部 backend 有注入 helper）。不改其他入口，不将局部发现外推为所有路径或调整已有实验预算。

## 生产验收状态

下表记录本轮 Flash 验收时的既有证据，无正式新增调用。后续模型身份取证见 [SkillOpt 冒烟：模型名来源与传输证据](skillopt_smoke_model_identity_20261215.md)；旧 `Qwen/Qwen3.5-4B` 是请求侧字段，不是网关回显或推理权重证明。`requests.jsonl` 的 `reason` 是从 adapter 响应扩展字段得到；该记录器在 transport 外层，未存最终完整 HTTP 体或原始 SSE，故不能验证最终 `stream`/cap，更不能代替 2×2 原始响应。

| 模型 / 角色 | 已留存配置 | 独立推理保存 | 最终任务 | 验收 |
|---|---|---|---|---|
| V3.2 S₀ Solver | 记录器见 `high` | 有，`outputs/overnight_thinking_20261215/s0/requests.jsonl` | 有 `stop` + 正文，也有 `length` | 部分证据，继续运行 |
| V3.2 Evolver Solver | 记录器见 `high` | 有，`outputs/overnight_thinking_20261215/evolver_smoke2/requests.jsonl` | 配对候选与对照阶段均有 `stop` 正文，也有 `length` | 冒烟，不证明统一实际 cap |
| V3.2 Evolver Optimizer | 未见可归属的独立优化角色传输证据 | 未验 | 不能用 Solver 记录替代 | 未通过 |
| V3.2 SkillOpt Solver | 现有两次冒烟请求模型为 `Qwen/Qwen3.5-4B` | 有其他模型证据 | 不能计作 V3.2 | 未通过 |
| V3.2 SkillOpt Optimizer | 有 `Qwen/Qwen3.5-4B` 的优化器记录，非 V3.2 | 有其他模型证据 | 不能计作 V3.2 同模 Skill 编辑 | 未通过 |
| Flash 专属路由 / 正式五角色 | 本轮只有直接 HTTP 诊断 | 接口归档通过；生产未验证 | 普通题作答通过，正式编辑未验 | 未通过 |

GLM 正式进程（108514）和 V3.2 Thinking S₀（117623）在核查时仍运行。未重启、未修改协议、未重做正式评估，也未启动新三臂。现有证据不能支撑一个合格的同模三臂：优先补齐 V3.2 的真实优化器与正确模型的 SkillOpt 生产路径，或给 Flash 专属路由冻结一套同模角色配置。启动前须取得最终出站证据和独立轨迹，核对初始 Skill/题集/评分/预算，不把候选生成与正式答题混计。

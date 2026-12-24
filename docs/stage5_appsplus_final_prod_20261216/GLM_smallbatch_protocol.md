# Stage 5 真实 GLM 小批协议验证方案（待授权，0 API 当前未执行）

**状态：方案 + 费用提交，未调用任何 API。** 本方案只做协议验证（wire/格式），不产生 A0/A1 主实验数据，不读 Test，不读历史 Val 完整 337。

## 1. 目标与边界

- 目标：在付费开跑前，用最小真实 GLM 调用核对 ① 实际出站字段与回显 ② Thinking 字段是否生效 ③ finish_reason/usage 落盘 ④ A1 JSON/Patch 格式遵循率 ⑤ 网关 route/模型身份。
- 边界：仅用 Train 题（2 道）与 S0；不含任何 Val/Test 题面；结果不进入 gate、不进入未来主实验的自适应选择（只用于协议验收与工具校准，后续若引用须标注）。
- 不重训、不改 A0/A1 设计、不改冻结配置（`frozen_config.json` 的模板与 SHA 保持不变）。

## 2. 最小调用规模

| 角色 | 调用数 | 说明 |
|---|---:|---|
| `parent`（S0 求解，2 道 Train 题） | 2 | 核对 solver wire（stream on / thinking off / cap 16384 / temp 0） |
| `rewrite`（2 题 × 4 slot） | 8 | 核对 rewrite 温度 0.7/0.8/0.9/0.7 与 cap 4096 |
| `train` solver（2 题 × 4 变体） | 8 | 核对候选执行与 usage |
| `distill`（A1，2 题） | 2 | 核对 A1 JSON 列表输出与解析遵循率 |
| `merge`（A1，1 次，2 条 evidence） | 1 | 核对 disposition 枚举与 lineage 字段 |
| `compose`（A1，1 次） | 1 | 核对 JSON Patch 结构、输出新条款、before_hashes |
| **合计** | **22** | 若一次框架 `merge` 需更多 evidence 重试，上限 +1（总 23） |

- 不含 gate/audit/ablation，不含 A0 旧链（A0 模板由同一网关控制，格式由 `compose` 结果外推；如需 A0 一并验证再 +1 compose 调用）。
- 允许每个 Solver 逻辑调用 1 次 infra 重试：额外最多 2×（parent+train 10 个 solver 调用 → 10 attempts）。

## 3. 请求预算（费用提交）

- 逻辑调用：22 次；attempts 上限（含一次 solver 重试）：22 + 10 = 32。
- 输出 token 上界（按 cap）：parent 2×16384 + rewrite 8×4096 + train 8×16384 + distill 2×1500 + merge 2000 + compose 4096 = 32,768 + 32,768 + 131,072 + 3,000 + 2,000 + 4,096 = **205,704**。
- 输入 token 估计（代理 tokenizer）：parent/rewrite/distill/merge/compose ≈ 每调用 1,000–2,500，总约 **30k–50k**（估）；实际以网关 usage 为准。
- 金额：需单价（仓库无 GLM-5.2 单价）；按输出上界 205,704 与示例价每百万 1/2/5/10 元：**0.21 / 0.41 / 1.03 / 2.06 元**（仅输出上界，不含输入）。实际费用远小于上界（历史 S0 completion 均值 442 token）。
- 硬上限建议：`max_attempts=32`、`max_reserved_tokens=2,000,000`、墙钟 30 分钟；任何字节超限即停。

## 4. 实际出站字段（每请求必须记录）

从 `stage5_run.request()` 落盘的 `calls.request` 取值（脱敏，无 API key）：

| 字段 | 期望值 / 核对方式 |
|---|---|
| `route` | 真实 GLM 路由（非 `fixture://glm`；`stage5_run` 当前只接受 fixture，需授权后单独加 live 绑定，不混入离线 manifest） |
| `role` / `round` / `qid` / `slot` | 与调用表一致 |
| `parent_sha256` / `prompt_skill_sha256` | 与 S0 / committed 父本哈希一致 |
| `body.model` | `glm-5.2` |
| `body.stream` | `true` |
| `body.chat_template_kwargs.enable_thinking` | `false`（核对服务端不返回 reasoning_content） |
| `body.temperature` | rewrite 按 slot 0.7/0.8/0.9/0.7；其余见 `ROLE` 表 |
| `body.max_tokens` | 按 `ROLE` 表（16384/4096/1500/2000） |
| `attempt` | `1`（重试时新 key 或 `#r2`） |

## 5. 响应核对（模型回显 / Thinking / finish_reason / usage）

- **模型回显**：响应 `model` 必须是 `response_models` 之一（真实部署应为 `glm-5.2` 或其网关回显名）；不一致 → 协议失败，终止小批。
- **Thinking**：`reasoning_content` 必须为 null/空（`enable_thinking=false`）；若出现非空 reasoning 字段，记录并要求网关确认，不得当作通过。
- **finish_reason**：记录每条 `stop`/`length`；`length` 比例超 10%（历史 S0 为 5/1179=0.4%）需停查。
- **usage**：每条必须含 `prompt_tokens`、`completion_tokens`（缺失则报协议失败）；与历史 S0 均值（prompt≈1250, completion≈442）对照量级。
- **延迟/错误**：记录 latency、HTTP 状态、重试次数；出现 5xx/超时按 `manual_recovery` 原则记录，不自动重放。

## 6. A1 JSON / Patch 格式遵循指标

对每个 A1 角色调用计算：

| 指标 | 定义 | 通过门槛（预注册） |
|---|---|---|
| distill JSON 合法率 | `json.loads` 成功且为 list、len≤3 | ≥ 8/10? （2 次调用太少，记为观察值；若需统计意义需 30+ 调用，另列可选扩展） |
| distill 字段合法率 | 每记录键集 == {slot,trigger,scope,recipe} 且 slot ∈ allowed_slots | 同上 |
| merge disposition 合法率 | JSON list，decision 键集合法，`check_decisions` 通过，去重有 representative | 同上（1 次观察） |
| compose patch 合法率 | 文档键 `{parent_sha256, operations}`；操作键集合法；`apply_patches` 通过；未触碰保护段；≤2 触达 | 同上（1 次观察） |
| 失败分类 | 解析失败 / 结构非法 / 语义退回（applied_patch 空） | 记错误类型与原文 SHA |
| 血缘保留 | applied 时 `clause_id ← evidence_id` 可回查 | 须 100% |

- 最小批次只有 2–3 次 A1 合成调用，**只能当冒烟/协议检查，不能当格式遵循率的统计估计**。若需要可信比例，建议扩展至 30 次蒸馏（+30 调用，约 +45×1500 输出上界 ≈ 67.5k → 总额外约 0.07–0.68 元/low），在方案批准中单独勾选。
- 解析失败按 Stage 5 现有规则计为 `patch_error`/`unknown`，不重写、不追加调用。

## 7. 执行顺序与停止规则

1. 授权后，先把 live 路由绑定加进独立 manifest（不回改 `fixture://glm`），并先做 1 次 `parent` 单题试探。
2. 逐角色执行：parent×2 → rewrite×8 → train×8 → distill×2 → merge×1 → compose×1；任一角色出现回显不符/thinking 非空/usage 缺失 → 立即停止，剩余不跑。
3. 全部完成后写 `smallbatch_receipt.json`：每条请求的 request/response 字段摘要、SHA、usage 汇总、格式指标；与 `frozen_config.json` 的模板 SHA 对照。
4. 若通过，再提交 Stage 5 主实验（A0/A1 两轮）启动申请；小批产物不得用于挑选知识或调参。

## 8. 本方案不包含

- 不调用真实 API（当前）；不改 Test；不重跑历史 S₀；不改 A0/A1 设计；不扩大数据集；不做 Val 选门。

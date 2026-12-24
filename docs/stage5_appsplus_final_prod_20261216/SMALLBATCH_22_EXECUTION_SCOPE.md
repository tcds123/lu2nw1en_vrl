# 22 次 GLM 小批验证：执行范围、预算上限、成功判据、失败停止条件

> 状态：**未授权，未执行（0 API）**。细节与 `GLM_smallbatch_protocol.md` 一致；本文件为执行前签署用一页纸。

## 1. 执行范围
- **材料**：冻结 manifest 内 2 道 Train 题（`round_qids` 中的题）+ 冻结 S0；不使用 Val 337、不使用 Test、不引入新数据。
- **角色与调用数**（总 **22** 逻辑调用）：

| 角色 | 次数 | 参数（冻结） |
|---|---:|---|
| parent（S0 求解 2 题） | 2 | temp 0.0 / cap 16384 |
| rewrite（2 题 × 4 slot） | 8 | temp 0.7/0.8/0.9/0.7 / cap 4096 |
| train solver（2 题 × 4 变体） | 8 | temp 0.0 / cap 16384 |
| distill（A1，2 题） | 2 | temp 0.3 / cap 1500 |
| merge（A1，1 次） | 1 | temp 0.3 / cap 2000 |
| compose（A1，1 次） | 1 | temp 0.3 / cap 4096 |
- **不包含**：gate、audit、ablation、A0 旧链 compose、SkillOpt。
- **顺序**：parent×2 → rewrite×8 → train×8 → distill×2 → merge×1 → compose×1；逐 stage 检查，不通过即停。

## 2. 预算上限
- attempts ≤ **32**（22 + solver 类 parent/train 共 10 次最多 1 次重试；rewrite/distill/merge/compose 不重试）。
- 输出 token cap 上界 **205,704**（parent 2×16384 + rewrite 8×4096 + train 8×16384 + distill 2×1500 + merge 2000 + compose 4096）。
- `max_reserved_tokens`（保守）= 输入字节 envelope + framing_reserve + 上述 cap；执行前写入 live manifest 并冻结。
- 金额：按授权方单价；示例（输出上界 × 1/2/5/10 元每百万）= 0.21 / 0.41 / 1.03 / 2.06 元（不含输入）。
- 墙钟 ≤ 30 分钟；任何超限立即停止。

## 3. 成功判据（全部满足）
1. 22/22 请求都有完整落盘：request（route/role/qid/round/slot/parent_sha256/prompt_skill_sha256/attempt/body）、response（model/finish_reason/usage/reasoning_content）、字节 SHA；无缺失。
2. 模型回显 ∈ `response_models`（真实部署应为 glm-5.2）。
3. `enable_thinking=false` 生效：所有响应 `reasoning_content` 为 null/空。
4. 每条 usage 含 `prompt_tokens` 与 `completion_tokens`；与历史 S0 量级（prompt≈1250，completion≈442）对照并记录偏差。
5. finish_reason 均记录；`length` ≤ 10%（≤2 次，按 22 次计）。
6. A1 JSON/Patch 解析：distill/merge/compose 解析规则通过（结构、字段、保护段、≤2 触达），失败显式记 `patch_error`/`unknown`，不重写不追加；产物 `smallbatch_receipt.json` 与 `frozen_config.json` 模板 SHA 对照一致。
7. 无任何 Test/Val 题面进入小批请求。

## 4. 失败停止条件（任一触发立即停止，剩余不跑）
- 响应 `model` 不符或缺失。
- `reasoning_content` 非空（thinking 未按预期关闭）。
- usage 字段缺失 / 无法计费确认。
- `finish_reason=length` 比例 > 10%。
- 出现 5xx/超时且无法确认是否已计费（按 manual_recovery 记录，不自动重放）。
- `attempts > 32` / 输出 token > 205,704 / `max_reserved_tokens` 超限 / 墙钟 > 30 分钟。
- 任何请求/响应落盘失败或 SHA 不一致。

## 5. 明确禁止
- 未授权前不调用任何 API；不得改 `fixture://glm` / `paid_authorized` 绕过检查；不得把 22 次小批数据用于调参、选门、候选挑选；不得读取或修改 Test。

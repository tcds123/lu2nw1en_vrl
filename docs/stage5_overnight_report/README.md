# Stage 5 夜间自主推进报告（2026-12-16 夜间，0 → 15 次新 API 调用）

**一句话结论：A1 知识闭环在“真实失败 → 非空知识 → 去重血缘”这一段已经打通，但最后一步停在 Compose → 局部补丁提交之前：GLM 产出的 `add` 操作带违规 operand（非空 sources/before_hashes、after_id 自指），被生产校验正确拒绝。因此本轮没有形成 `committed` Skill，也就没有修复前后的行为对照。这不满足正式 A0/A1 启动条件。**

---

## 1. 本轮实际完成事项

### 0 API（先做）
1. **生产版本核对**：
   - 冻结 v1（`stage5_run.py`，SHA `3a0b859e…2759`）未改，全部哈希校验通过。
   - 发现围栏修复此前**只在 live 验证路径**，正式 A0/A1 会走的 `stage5_run.run` 仍用严格 `json.loads`。
   - 新建 **生产 v2** `scripts/stage5_prod_v2.py`：`from stage5_run import *` 继承全部 v1 实现（`_run`/`Journal`/`solve`/`request` 均为 v1 对象），只替换 `a1_distill`、`a1_merge`、`accepted_patch` 三处为“单层 ```json 围栏容忍”；导入时断言 v1 哈希不变。**5 个关键测试全过**（纯 JSON/围栏、非法 disposition 仍拒绝、父本哈希不一致拒绝、保护段拒绝、v1 未改）。
   - parent_sha256 校验、操作权限、字节保真、原子提交仍在 v1 `apply_patches` 中，v2 未触碰。
   - 完整 Skill 注入：`solve()` 对 parent/train 注入父本；`rewrite` 用 `make_rewriter_user(父本, …)`；v1 代码已正确，审计未见缺口。
   - 续跑读取真实 committed parent：v1 `_run` 中 `stored` 轮次重新载入并校验 `committed_sha256`，v2 继承同一实现。
2. **evaluator 分歧定向核查**（见 §3）。
3. **启动前检查**：凭据（本地 yaml，运行时读入内存）、沙箱/jail/seccomp、输出目录独立、journal 可由 sqlite 恢复——均通过。

### 真实调用
- 用生产 v2 解析器跑了 **2 道**真实 Train S₀-fail 题（2591 在 parent 阶段判定 infra 后立即停止；1758 完成 12 次调用链路）。

---

## 2. API 逻辑调用数、attempts、真实 Token

| 题 | 调用 | 回执 | 无回执(reserved) | prompt | completion | 结果 |
|---|---:|---:|---:|---:|---:|---|
| 2591 | 3 | 2 | 1 | 2,224 | 1,699 | parent 评测 **infra（timeout）** → 立即停止（未计为失败，未继续消耗） |
| 1758 | 12 | 12 | 0 | 20,818 | 11,399 | 链路走到 compose，补丁被拒（见 §5） |
| **合计** | **15** | 14 | 1 | **23,042** | **13,098** | 36,140 tokens |

- 授权额度约 12 次；2591 的 3 次为选错题消耗（parent 已 infra 即停止）。剩余未用。
- attempts = 逻辑调用数（无自动重试）；1 条 reserved 无回执按规则标记 ambiguous、未自动重放。
- 累计（含此前 A 项 22 次、前两轮 24 次）：**61 次调用 / 125,742 tokens**，无 Test/Val 访问。

---

## 3. evaluator 分歧最终解释

对 QID 4367（上一轮出现“历史 S₀-fail、沙箱通过”的题）做了完全同源的对照——使用历史的 GLM 原始 response（`outputs/rq3/p0_xmodel_glm_5_2/run_train_20261202_172348/responses/4367.json`，含完整 response/code）：

| evaluator | hard | pass_rate |
|---|---:|---:|
| skillopt 生产 evaluator | 1 | 1.0 |
| Stage 5 沙箱 evaluator | 1 | 1.0 |
| 历史 harness 复现 | 1 | 1.0 |
| 历史 S₀ 缓存（12-06 run）标签 | **0** | 0.0 |

**结论：不是评测器分歧。** 同一 response 三个评测器一致判 1.0。差异来源是**历史响应本身不同**：12-06 run 的 4367 响应未被落盘，只留下 fail_reason（got `2 1 0`，want `3 1 0`）；而 12-02 落盘的 response 恰好做出了能修正该错答案的三角形检测版本。GLM 在同题上跨 run 不稳定。**未全量重算训练池，未修改失败池。**

另：新选的 2591 在沙箱下是 **timeout（infra）**，与历史 `stdout mismatch` 也不一致——同类问题：历史 cache 里缺 infra 标记的题不能直接当“真实失败”。

---

## 4. A1 非空知识提取结果（QID 1758，真实）

- Parent（S₀）诊断：**真实失败** hard=0、pass_rate 0.667、`stdout mismatch got 2 want 1`，非 infra ✅
- 4 个候选变体：slot 0 失败、**slot 1 hard=1**、**slot 2 hard=1**、slot 3 失败 → 真实救回候选 2 个 ✅
- Distill：**2 条非空可追溯知识**，slot 1/2，含具体 trigger/scope/recipe，例如“1D 扫雷 DP 末端格子只能与左邻格 n-2 校验” ✅

## 5. Merge / Compose / Patch 结果

| 步骤 | 结果 |
|---|---|
| Merge | ✅ 1 retained（`knw:1d-minesweeper-terminal-validation`）+ 1 deduplicated，dedup 正确指向代表、血缘保留 |
| Compose | 产出 JSON 合法、语义合理的 `add` 补丁（新条款“Boundary-State Validation in DP”，≤1600B、单节、带 evidence_ids） |
| **补丁合法性** | ❌ **被正确拒绝**：`add` 操作却携带非空 `sources` 与 `before_hashes`（add 应为空），且 `after_id` 指向自身新 clause；`clause_id` 用 `s0/6` 与现有编号风格冲突 |
| 提交 | **未提交**（零 patch_ops），committed Skill = S₀，无 new SHA |

**0-API 诊断**：仅把该 add 操作规范化为 `sources=[]`、`before_hashes=[]`、`after_id=null`、`clause_id=new/…` 后，同一 clauses/evidence 下 `accepted_patch` **成功应用**（新 SHA `a8128f39…`，条款数为 6+1）。即失败是 **operand 格式**问题，不是语义问题，也不是 parser 问题。

---

## 6. 最终提交 Skill 的 SHA

**无** —— 本轮未有任何补丁被提交。候选 Skill（仅诊断用途，未提交、未评测）若规范化后为 `a8128f398480…`。

## 7. 修复前后逐题 hard / pass_rate

**未产生。** 仅有 parent（修复前）逐题评测：1758 parent hard=0、pass_rate 0.667、非 infra。修复后需在补丁提交后重新求解才能得到；因补丁未提交，未花费该调用。按指令未伪造。

## 8. 知识血缘及保留率（1758）

```
exp:88f68d25…c2f9a (slot1) ─┐
                            ├─ retained  knw:1d-minesweeper-terminal-validation ─▶ (compose 产出新条款, 未提交)
exp:ad4e5f5d…0dbd (slot2) ─┘   deduplicated → 代表 exp:88f68d25…c2f9a
```
- Distill → Merge retained：2/2 occurrence 可审，1 retained + 1 dedup（保留率 100% 按 occurrence 计）。
- Merge → Compose → Commit：retained 1 → 补丁被拒 → **commit 0**。

## 9. 失败、infra 和未解决问题

1. **Compose operand 错误**（本轮阻断点）：GLM 对 `add`/`modify`/`merge` 的 operand 规则遵从差。最小修法（需授权，新版本）：在 compose system/user 提示中显式列出各 action 的字段约束（add: sources=[]、before_hashes=[]、after_id 可选锚点；modify/merge: 保留首个 source id；输出 clause_id 用 `new/…`）。
2. **2591 timeout**：沙箱 6s/用例超时 → infra；历史 cache 未标 infra。如需该题需提高超时或排除。
3. **历史 cache 标签不可靠**（见 §3），正式实验的失败池应改用当前生产 evaluator 重算（0 API），但这改变题分布，需裁决。
4. 1 条 reserved 无回执（2591 rewrite/1），按规则保留 ambiguous，未重放。

## 10. A0/A1 正式实验启动条件检查表

| 条件 | 状态 |
|---|---|
| A1 围栏兼容进生产路径 | ✅ `stage5_prod_v2.py`（v1 未改，5 测试通过） |
| 父本继承（第二轮读 committed） | ✅ v1 `_run` 校验通过（离线测试 `test_stage5_run` 8/8 内含） |
| 两臂仅知识机制不同 | ✅ 审计：仅 3 处 arm 分支（pool 格式、distill/merge/compose 路径）；ROLE/TEMP/题序/门控同 |
| 真实知识闭环至少一次 | ❌ 卡在 compose operand |
| 失败池口径 | ⚠️ 历史 cache 有错标/缺 infra，建议重算 |
| 预算与单价 | ⚠️ B 项单价仍未提供 |
| Test 隔离 | ✅ 全程未访问 |
| 启动授权 | ❌ 未授权 |

## 11. 是否具备正式实验启动条件

**否。** 差两项：① 一次完整的“真实失败 → 知识 → 合法补丁 → 提交 → 行为改善”闭环（本轮已证明前 5 步可行，只差 compose operand 约束）；② 失败池口径与单价签核。

---

## 附：产物

- `1758/journal.sqlite`（12 条回执，含完整 request/response/usage）、`1758/validation_result.json`
- `2591/journal.sqlite`（3 条，含 1 条 reserved）
- `smallbatch_receipt_ref.json`（A 项 22 次回执）
- SHA：`1758/validation_result.json` = `bd3196dd…c121`；`1758/journal.sqlite` = `cf112bdb…7de0`
- 代码：`scripts/stage5_prod_v2.py`、`scripts/test_stage5_prod_v2.py`、`scripts/stage5_knowledge_validate.py`；冻结 v1 未动。

## 附：研究问题回答

> Evolver 是否真的能从真实失败中提取有效知识、可靠保留、并改善解题行为？

**前半是肯定的**：真实 S₀ 失败 → 2 个真实救回候选 → 2 条非空知识 → 去重血缘正确。
**后半尚未验证**：知识止步于 compose，因为模型不遵守操作数 schema。**链路断点在“知识 → 合法补丁”这一步，是格式/指令遵从问题，不是知识质量问题。**

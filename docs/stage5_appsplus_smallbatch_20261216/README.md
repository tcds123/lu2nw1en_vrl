# Stage 5 真实 GLM 小批协议验证回执（2026-12-16，22 次调用，已执行）

授权：A 项（GLM-5.2 真实网关 live binding 及 22 次小批协议验证），经用户明确批准。**范围仅限 22 次小批**；未启动 A0/A1 正式实验；未访问 Val / Test；冻结 v1 的 64 文件未改。

## 1. 执行摘要

| 项 | 值 |
|---|---|
| 状态 | **completed**（22/22 逻辑调用返回回执） |
| 墙钟 | 709.6 s（≈11.8 min，≤ 30 min 上限） |
| 逻辑调用 / 回执 | 22 / 22（parent 2, rewrite 8, train 8, distill 2, merge 1, compose 1） |
| attempts | 22 条 journal 记录（≤32 上限）；无自动重试，无 manual recovery 介入 |
| 输出 cap 上界 / 实耗 | cap 205,704 / **实际 completion 15,692** |
| 实际输入 / 总计 | prompt 25,008 / 合计 **40,700 tokens** |
| reserved_tokens（保守账） | 339,243（≤ 2,000,000 上限） |
| 模型回显 | 全部 `glm-5.2` ✅ |
| thinking | 全部响应无 `reasoning_content`（`enable_thinking:false` 生效）✅ |
| finish_reason | 22/22 `stop`，`length` 0% ≤10% ✅ |
| usage | 22/22 含 `prompt_tokens` 与 `completion_tokens` ✅ |

原始回执：`outputs/stage5_smallbatch_20261216/smallbatch_receipt.json`（逐请求 body/response/usage/SHA），journal：`outputs/stage5_smallbatch_20261216/journal.sqlite`，manifest：`live_manifest.json`，intake：`intake/`（2 道 Train 题 + 冻结 S0）。

## 2. 成功判据逐条核对（SMALLBATCH_22_EXECUTION_SCOPE.md §3）

| # | 判据 | 结果 |
|---|---|---|
| 1 | 22/22 完整落盘（request/response/SHA） | ✅ 22 条 journal，request 含 route/role/qid/round/slot/parent_sha256/prompt_skill_sha256/attempt/body；response 含 model/finish_reason/usage；content SHA 已算 |
| 2 | 模型回显 ∈ response_models（glm-5.2） | ✅ 全部 `glm-5.2` |
| 3 | thinking 关闭（reasoning_content 空） | ✅ 22/22 为空 |
| 4 | usage 含 prompt_tokens / completion_tokens | ✅ 22/22；均值 prompt 1,136.7 / completion 713.3（历史 S0 均值 prompt 1250.8 / completion 442.5；量级一致，completion 因 rewrite/train 长输出抬升） |
| 5 | finish_reason 记录，length ≤10% | ✅ 22/22 `stop`，0% |
| 6 | A1 JSON/Patch 解析 | ⚠️ **部分通过——发现格式遵循问题**（见 §4） |
| 7 | 无 Test/Val 题面进入请求 | ✅ intake 仅 2 道 Train 题 + S0；gate.json 为占位且 0 次调用 |

**失败停止条件**：未触发任何一项（无模型回显不符、无 thinking 非空、无 usage 缺失、无 length>10%、无 5xx/超时、无字节/墙钟超限）。

## 3. 逐请求回执（每行对应 1 次真实调用）

| 顺序 | call_id | model 回显 | finish | prompt/comp tokens | 延迟 s |
|---:|---|---|---|---|---:|
| 1 | A1/1/parent/1/- | glm-5.2 | stop | 745 / 801 | 38.28 |
| 2 | A1/1/parent/10/- | glm-5.2 | stop | 1130 / 543 | 21.59 |
| 3–6 | A1/1/rewrite/{1}/{0..3} | glm-5.2 | stop | 893 / 1244, 828, 889, 954 | 60.1, 37.4, 50.1, 45.6 |
| 7–10 | A1/1/rewrite/{10}/{0..3} | glm-5.2 | stop | 1278 / 1309, 1105, 888, 1503 | 58.3, 50.7, 46.1, 65.8 |
| 11–14 | A1/1/train/{1}/{0..3} | glm-5.2 | stop | 1554/157, 1138/510, 1199/778, 1264/441 | 8.3, 24.3, 40.0, 20.2 |
| 15–18 | A1/1/train/{10}/{0..3} | glm-5.2 | stop | 2004/799, 1800/781, 1583/550, 2198/1540 | 37.8, 33.4, 25.4, 70.0 |
| 19–20 | A1/1/distill/{1,10}/- | glm-5.2 | stop | 264 / 2 each | 4.9, 1.7 |
| 21 | A1/1/merge/-/- | glm-5.2 | stop | 133 / 6 | 2.5 |
| 22 | A1/1/compose/-/- | glm-5.2 | stop | 1048 / 62 | 3.8 |

完整逐请求 JSON（含 body 参数、usage、content SHA）：`receipt_compact.json` 与 `outputs/stage5_smallbatch_20261216/smallbatch_receipt.json`。

## 4. A1 JSON / Patch 格式遵循率（关键发现）

| 角色 | 调用 | 原始输出 | 解析结果（按 Stage 5 解析器） |
|---|---:|---|---|
| distill | 2 | `[]`、`[]`（纯 JSON，无围栏） | ✅ JSONDecodeError 无；合法 list，len=0（因 small batch 中 parent 未被评分 → `allowed_slots=[]`，返回空列表符合提示词） |
| merge | 1 | ```` ```json\n[]\n``` ```` | ❌ `JSONDecodeError`——**GLM 把 JSON 包在 ```json 代码围栏里**，Stage 5 解析器直接 `json.loads(text)` 不接受围栏 |
| compose | 1 | ```` ```json\n{\n "parent_sha256": "6076…7e7",\n "operations": []\n}\n``` ```` | ❌ `JSONDecodeError`（同样被围栏包裹）；结构本身字段齐全、`parent_sha256` 与冻结 S0 一致、operations=[] 合法 |

**判读**：
- 解析遵循率（严格按现有解析器）：distill 2/2、merge 0/1、compose 0/1 → **2/4 (50%)**。
- 失败原因单一且可定位：**```json 代码围栏**，不是字段结构错误；compose 内容在去掉围栏后是合法 patch 文档（parent_sha256 正确、operations 空合法）。
- small batch 中 parent 未被评分（范围内不跑 Val/Test 评测），`allowed_slots=[]`、`retained=[]`，所以 distill/merge 只能输出空列表——**这只验证了 JSON 外壳格式，没有验证非空知识抽取/去重/补丁内容的质量**。
- 该发现属于 **A1 生产模板格式约定的真实风险**：若不修改解析器（去掉围栏），线上 merge/compose 将 100% 走 `unknown`/`patch_error` 路径，A1 知识无法提交。修复选项（需授权、属新版本，不改冻结 v1）：
  1. 解析器容忍 ```json 围栏（最小改动，推荐在下一版本审查时决定）；
  2. 模板提示词明确“不要使用 Markdown 代码围栏”；
  3. 两者都做（解析层宽容 + 提示层约束）。
- **本小批不据此修改任何代码**（未授权改冻结 v1，也不允许据此调参）。

## 5. 成本报告

- 实际 usage 合计：**prompt 25,008 + completion 15,692 = 40,700 tokens**（明细见 `receipt_compact.json`）。
- 按角色：parent 1,875/1,344；rewrite 8,684/8,720；train 12,740/5,556；distill 528/4；merge 133/6；compose 1,048/62。
- 对照预算：输出 cap 上界 205,704（实耗 15,692 = 7.6%）；reserved 339,243 ≤ 2,000,000；attempts 22 ≤ 32。
- 单价：仓库无 GLM-5.2 单价（B 项仍待批），按 `cost = in × p_in + out × p_out` 公式与实际 token 报账即可；按示例价每百万 1/2/5/10 元仅计算输出部分：0.016 / 0.031 / 0.078 / 0.157 元（不含输入，输入需单价）；**不编造总金额**。

## 6. 新版本与冻结说明

- 冻结 v1（`docs/stage5_appsplus_final_prod_20261216/FREEZE_MANIFEST_20261216.json`，64 文件 SHA）**保持不变，已校验 0 改动**。
- live 接入是**新版本文件**：`scripts/stage5_live.py`、`scripts/stage5_live_run.py`、`scripts/stage5_live_exec.py`、`scripts/test_stage5_live.py`；新 manifest 见 `../stage5_appsplus_final_prod_20261216/FREEZE_MANIFEST_LIVE_V2_20261216.json`（含全部 v1 条目 + live 新文件 + 本次回执证据）。
- API key 未写入任何代码/日志/回执（从 `configs/models_aimp.local.yaml` 运行时读入内存）。

## 7. 未做 / 未授权

- 未启动 A0/A1 正式实验（两轮 70×2、gate 337）。
- 未读取或修改 Val 337 / Test；未重跑历史 S₀。
- 未依据小批结果调参、选门或修改模板/解析器。
- 小批发现的“```json 围栏”问题需要单独授权决定修复方案（属新版本变更）。

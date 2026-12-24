# Stage 5 APPS-Plus：GLM 经验积累的离线准备（2026-12-16）

- 范围：历史 GLM 原 Net 三轮、生产参数与验证身份核查；0 API，仅隔离工具与合成 Mock，不动 S₀、Test、旧正式结论。
- 架构决策：Stage 5.1 同用实际 committed 父本与 Generic/g4/Net；A0 保留旧经验链、对当前父本全段合成；A1 为证据锚定 + 锚定局部操作。A0 因共用父本接线改变而不宣称逐字复现旧 A0。
- 验收：`python -m unittest discover -s scripts -p 'test_stage5_knowledge_mock.py' -v`，8/8（含配对统计边界）；是契约验收，不是线上接线或实际性能。
- 裁决：离线 GO，付费 NO-GO；需要合法独立 Audit 与同协议 S₀、生产路径 wire/ledger/续跑验证、预算签核。5.2/5.3/5.4 条件未解锁。
- 详情：`docs/stage5_appsplus_preregistration_20261216.md`、`docs/stage5_appsplus_historical_audit_20261216.md`。

## 启动前复核（同日，第二批 0 API）

- P0 旧 production 路径未接 A0/A1，`--skip_test 1` 仍读 Test split；未执行入口。需专用路径及真实入口断网、故障恢复验收。见 `docs/stage5_appsplus_prelaunch_acceptance_20261216.md`。
- P1 三个旧 APPS Val 变体均复用同批题，唯一额外 qid 3011 已排除；独立 Audit 0、无配套 S₀。见 `docs/stage5_appsplus_audit_inventory_20261216.md`。
- P2 历史候选配对不一致率 18.99–21.66%；按 21.66% 检测 +3pp 需 n=1950/2590（80%/90%，仅 McNemar）。真实值恰在 +3pp 观测阈值时联合过线约半；不移动阈值。预算按共同有效率重算。见 `docs/stage5_appsplus_power_revision_20261216.md`。
- P3 定向单条/组合四 cell，冲突与协同须依赖可逆条款和共用 qid；新增 3 测试，合计 11/11。付费仍 NO-GO。见 `docs/stage5_appsplus_interactions_20261216.md`。

## 范围修订（同日，用户决定，0 API）

- 暂缓独立 Audit 新题集建设，不扩数据集、不引入额外基准；研究聚焦 APPS-Plus。
- 数据角色：Train 做知识积累；Bolton Val 337 可计分题做**受限机制比较 + Net 门控**，必须标注"历史使用、无独立 Audit、功效不足"；Test 严格隔离（不可调参/门控/候选选择）。
- 优先次序：生产路径 A0/A1 接线+离线验收 → 知识保留率 → 独特救回（bundle 消融）→ Val 净收益 → 最小必要消融。定向单条/四 cell 交互实验暂停。
- 付费 NO-GO 维持；接线、数据契约、预算、协议全部过验收后单独申请。
- 详情：`docs/stage5_appsplus_scope_revision_20261216.md`。原 Audit 建设门槛条款由该文件取代。

## 生产路径接线 + 离线验收（2026-12-16，fake transport，0 API，0 Test）

- 新增 `scripts/stage5_appsplus_prod.py`（冻结 manifest 读取/SHA、历史 Val 337 可计分集、`access_guard`、`run_offline_guarded`、父本链/回执、A1 生产提示模板）；`scripts/stage5_run.py` 补 round 时间戳、续跑快照哈希校验、强制 Generic hint、A1 system 模板注入。
- 验收报告：`docs/stage5_appsplus_acceptance_report_20261216/README.md`（逐项 PASS、日志、崩溃注入、父本哈希链、Test 拦截、剩余风险）。
- 测试：run 8/8、knowledge 8/8、interaction 3/3、prod 5/5 全过。崩溃注入：before_reserve 续跑完成；after_transport 被判 ambiguous 拒绝自动重放（fail closed）；during_commit 无半写、无重复计费。
- 仍为付费 NO-GO：无真实网关 wire 原件、无真实 evaluator、无真实预算、Test 拦截仅 Python 打开层、A1 提示模板未冻结。

## Stage 5.2 补充（2026-12-16，离线，0 API，0 Test）

- 交付目录 `docs/stage5_appsplus_stage52_20261216/`：README + evaluator_parity / isolation_test / frozen_config / budget_recalc JSON。
- 新增：`scripts/stage5_os_sandbox.py`（chroot jail + nobody 的最小 python3 沙箱；`evaluate_isolated` 真评测契约；`evaluate_historical_runtime` 离线对照用）；`scripts/stage5_manual_recovery.py`（reserved 无回执人工决议：replay/accept_infra/abort，append-only，spent 排除 voided）；`scripts/stage5_52_*.py` 四个证据生成脚本；测试 `test_stage5_manual_recovery.py`(8) / `test_stage5_manual_recovery_e2e.py`(2)。
- 结果：99 条历史 S0 响应逐题对照 真评测器 vs 存储 / 隔离评测器 vs 真评测器 / 历史 harness 复现 vs 真评测器 全 0 差异（无 infra 样例覆盖）；隔离电池 14 项全阻断；冻结配置含 A0/A1 模板与源码 SHA；预算 4,156 主调用 / +674 消融 / 1 重试上界 8,252 attempts，输出 cap 上界 61.10M，输入代理 6.26M，无单价不编造金额。
- 仍付费 NO-GO；剩余风险 R1–R10 见 README。手动恢复：`stage5_run.Journal.call` 对 reserved 行先查人工决定，无决定仍 StopRun。

## 最终生产准备（2026-12-16，离线，0 API，0 Test）

- 交付目录 `docs/stage5_appsplus_final_prod_20261216/`：GO_NOGO_DECISION（**NO-GO**）、RISK_LIST_FINAL（R1–R16，P0 三项）、network_isolation_acceptance、GLM_smallbatch_protocol、BUDGET_FINAL、unittest_all.log。
- 网络隔离：`scripts/stage5_nonet.c` 编译为 seccomp LD_PRELOAD shim（AF_INET/INET6/UNIX/NETLINK/raw 全 EPERM，子进程继承，无 shim 则 SandboxUnavailable）；`test_stage5_os_isolation.py` 7/7。
- Evaluator：`evaluate_isolated` 分类对齐真实 evaluator（infra 仅当 pass_rate<0：EmptyCode/NoTests/Timeout；per-case crash/timeout 是 PartialFailure 非 infra）；99 历史样例 0 差异 + 9 扩展样例全匹配；337 题实测 77.4s（0.23s/题）。
- 预算：主计划 4,156；含消融 4,830；3,422 重试 = train 1120 + parent 280 + gate 1348 + ablation 674；输出 cap 上界 72.14M（含重试 128.21M）；输入代理 6.26M；无单价不编造金额。
- 解锁条件：授权小批 GLM 22 调用（输出上界 205,704 tokens）、提供单价表、live 绑定（当前只接受 fixture://glm + paid_authorized=False）、主机侧网络白名单。

## 离线收口与冻结（2026-12-16）

- Stage 5 离线生产准备正式收口，冻结清单 `docs/stage5_appsplus_final_prod_20261216/FREEZE_MANIFEST_20261216.json`（64 文件 SHA-256，manifest SHA `f8d7f0a2…dc0`）；`frozen_config.json` 已按当前 `stage5_os_sandbox.py` 刷新。不再做非必要修改；若需改须新版本 + 重签。
- 三项 P0 独立授权清单：`AUTHORIZATION_CHECKLIST.md`（A: GLM live binding + 22 次小批；B: GLM-5.2 单价及完整预算；C: 主机侧网络隔离策略确认）。22 次小批细则（范围/预算 32 attempts、输出上界 205,704 tokens / 成功判据 / 失败停止条件）见 `SMALLBATCH_22_EXECUTION_SCOPE.md`。
- 状态：`STAGE5_STATUS_20261216.md`；未授权付费、未启动 A0/A1、不补跑 Pro、不扩训练池、不读改 Test。
- 研究方向不变：验证 A1 的知识积累与保留机制能否改善最终 Skill 的真实解题表现（而非单纯提高保留率）。

## A 项授权执行：GLM 真实小批 22 次（2026-12-16，已执行，唯一获授权的 API 调用）

- 授权范围仅 22 次小批；未启动 A0/A1、未访问 Val/Test、冻结 v1 64 文件不变（已校验）；新文件：`scripts/stage5_live.py` / `stage5_live_run.py` / `stage5_live_exec.py` / `test_stage5_live.py`；v2 冻结 `docs/stage5_appsplus_final_prod_20261216/FREEZE_MANIFEST_LIVE_V2_20261216.json`。
- 结果 completed：22/22 回执，墙钟 709.6s，attempts 22（≤32），输出 cap 205,704（实耗 completion 15,692），实际 tokens 25,008+15,692=40,700，reserved 339,243（≤2,000,000）。模型回显全 glm-5.2；thinking 全空；finish 全 stop（length 0%）；usage 全齐。
- **关键发现（A1 格式）**：GLM 对 merge/compose 的 JSON 输出包 ```` ```json ```` 代码围栏 → 现有 Stage 5 解析器 `json.loads` 失败（distill 2/2 纯 JSON 通过；merge 0/1、compose 0/1 失败）= 2/4。去掉围栏后 compose 内容合法（parent_sha256 正确、operations=[]）。small batch 中 parent 未评分故 allowed_slots=[]，只验证了 JSON 外壳未验证非空知识质量。
- 待授权决定：解析器容忍围栏 or 模板去围栏（新版本，不改 v1）；未据此改任何代码或调参。
- 回执：`docs/stage5_appsplus_smallbatch_20261216/README.md`、`receipt_compact.json`、`smallbatch_receipt.json`；原件 `outputs/stage5_smallbatch_20261216/`。
- 过程注记：首次执行时 receipt 形状未扁平化导致 call 1（parent/1）返回后即停（1 次已计费，raw choices 形状，已归一并复用不重发）；修正后可续跑，无重复计费。B（单价）、C（主机网络策略）仍待批。

## 方向调整后：最小修复 + 真实知识验证（2026-12-16，API 单独记账）

- 用户调整方向：尽快进核心实验；本阶段仅做 A1 JSON 最小修复 + 最小真实知识验证。
- **修复**：`stage5_live.strip_json_fence` / `parse_json_lenient` 兼容纯 JSON 与单个 ```json 围栏；`stage5_live_run` distill/merge/compose 改用宽松解析，合法性检查（parent_sha256/操作权限/保护段/≤2 触达/before_hashes）全部保留。4 条真实回执离线重放通过（distill×2、merge、compose；compose parent_sha256==S0），0 新 API。
- **真实知识验证脚本** `scripts/stage5_knowledge_validate.py`（训练题 1 道、parent+rewrite×4+train×4 用沙箱 evaluator 评分 + distill/merge/compose，caps attempts≤14 / out≤120k / 墙钟≤15min）。
- **run1（QID 4367）**：distill prompt 缺 skill 文本 → GLM 返回 `[]`（验证脚本设计问题，非模型结论）；12 调用 21,282 tokens。
- **run2（QID 4367，prompt 对齐生产）**：GLM **产出 3 条非空知识**（trigger/scope/recipe 实质内容）；但该题沙箱 evaluator 下 S0 hard=1（历史缓存记 hard=0，两评测器分歧），生产 A1 仅 parent 失败才锚定 → evidence=0、无 patch；12 调用 27,620 tokens。
- **累计 API**：A 项 22 + run1 12 + run2 12 = 46 调用，89,602 tokens。均受 journal 限额，无 Test/Val，无重试风暴。
- **待用户决定**：(a) 用 262/5554 等真 S0-fail 题再做一轮最小验证（约 +12 调用）；(b) 训练失败池改用沙箱 evaluator 重算（0 API，改变题分布）；(c) 围栏修复是否固化进生产。正式 A0/A1 两轮未启动。

## 夜间自主推进（2026-12-16 夜，新 API 15 次）

- 报告：`docs/stage5_overnight_report/README.md`。产物：`docs/stage5_overnight_report/1758/`、`2591/`。
- 生产 v2：`scripts/stage5_prod_v2.py`（继承冻结 v1，仅 a1_distill/a1_merge/accepted_patch 容忍单层 ```json 围栏；导入断言 v1 SHA `3a0b859e…`；5 测试通过）。冻结 v1 未改。
- evaluator 分歧结论：**非评测器分歧**。用 12-02 落盘的 4367 原 response 三评测器一致 hard=1；历史 S₀ 缓存(12-06) 的 hard=0 来自另一次 response（未落盘）。GLM 同题跨 run 不稳定。失败池未改。
- QID 2591：沙箱 parent timeout → infra，立即停止（3 调用）。
- QID 1758：真实 S₀ 失败(hard=0,0.667) → 4 变体 2 救回 → distill 2 条非空知识 → merge 1 retained + 1 dedup（血缘正确）→ **compose 补丁被拒**（add 带非空 sources/before_hashes、after_id 自指）→ 未提交。0-API 诊断：仅规范化 operand 后同内容补丁可成功 apply。链路断点 = “知识→合法补丁”格式遵从。
- 累计 API 61 次 / 125,742 tokens；无 Test/Val。正式 A0/A1 未启动；不具备启动条件（差一次完整闭环 + 失败池口径 + 单价）。
- 下一步建议（需授权）：compose 提示词显式列出各 action 的 operand 约束，再跑 1 题（约 12 调用）完成闭环。

## Compose 简化 + 启动条件（2026-12-17，0 API）

- 新 `scripts/stage5_patch_builder.py`：模型只给「条款正文 + 意图(add/modify/delete/merge) + 目标条款/锚点 + evidence + reason」；clause_id、before_hashes、sources、after_id、parent_sha256 全部程序确定性构造；拒绝非法意图（不静默修复）。生产 v2 接入 `compose_from_intents` + 意图版提示。
- 离线复用 1758 真实 distill+merge 产物提交成功：新条款 `new/1d-minesweeper-terminal--boundary-state-validation-in-dp`，提交后 Skill SHA `122c9d2976b186ebaf8b100ab2effb6ec8f39852b0c62e43075281124806ee71`，0 API。
- 失败分类 `classify_parent`：仅 current_fail 可锚定；current_pass/infra/historical_fail 均不锚定。未全量重算失败池。
- 昨晚 15 次调用核对：2591 共 3（2 回执 + 1 无回执 `rewrite/2591/1`，未重放），1758 共 12 全回执；输入 23,042 / 输出 13,098。
- 两轮预算：两臂 4,156 调用，预计 ≈9.79M tokens（输入 6.26M/输出 3.54M），理论上限 50.06M 输出（预计约 7.1%），attempts 4,156 / 含一次重试 8,024。
- 剩余：授权 2 次调用（意图版 compose + 补丁后 solver）确认真实模型闭环；单价签核。文件 `docs/stage5_core_start_readiness_20261217/`，冻结 v4。

## 2026-12-22 v3 正式两轮实验完成
- 旧版 `outputs/stage5_formal_20261217/` 发现 A0 legacy llm 调用键碰撞（rnd 固定 0）与 A1 merge cap 2000 截断，保留原记录；修复版 `scripts/stage5_formal_run_v3.py` 在 `outputs/stage5_formal_20261219/` 重跑两臂。
- A1：R1 accepted net=+16 (45/29) 提交 ccbf651f；R2 compose 超 1600 字节被拒，恢复 compose 后候选 ad100aa1 net=+9 < best 16 → 保持 ccbf651f。
- A0：R1 rejected net=−1；R2 accepted net=+21 (50/29) 提交 399d041c。
- 最终配对（337 历史 Val）：A1-only 25 / A0-only 30，diff −5，McNemar p=0.59 不显著；S0-pass 保留均 178/207，S0-fail 救回 A1 45 / A0 50。
- 冻结：`outputs/stage5_formal_20261219/FINAL_FREEZE/`（A1_final_ccbf651f.md、A0_final_399d041c.md、S0.md、FREEZE_MANIFEST.json）；报告 `outputs/stage5_formal_20261219/README.md` + `analysis_v3.json`。
- 未访问 Test；最小消融与正式 Test 方案在 README §7，待批准。

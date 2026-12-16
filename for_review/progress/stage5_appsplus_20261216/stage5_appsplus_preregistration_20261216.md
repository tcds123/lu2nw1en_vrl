# APPS-Plus Stage 5.1：GLM 有效知识积累协议（2026-12-16，离线预注册草案）

> **2026-12-16 范围修订**：本文中"必须先建独立 Audit / 新题集"等条款已被 [stage5_appsplus_scope_revision_20261216.md](stage5_appsplus_scope_revision_20261216.md) 取代。历史 Val 仅作受限机制比较（历史使用）；Test 仍严格隔离；付费 NO-GO 不变。本文其余内容保留为证据记录。

**不授权启动。** 本文件冻结比较、统计口径和停止条件；实际部署绑定、可用 Audit IDs 和数值预算上限在满足门槛后写入唯一 run manifest，签核后方能投放。此处不读 Test 结果，不重刷 S₀，不重训。历史审计与 manifest 见同日配套产物。

**启动前修订**：功效与缺失规划以 [逐题功效修订](stage5_appsplus_power_revision_20261216.md) 为准（保留原成功阈值，不将 337 题视为正式 Audit）；[审计候选清单](stage5_appsplus_audit_inventory_20261216.md) 当前 0 个已认证独立题；[生产验收](stage5_appsplus_prelaunch_acceptance_20261216.md) 未通过。可选 [交互消融](stage5_appsplus_interactions_20261216.md) 不进入主判据或主预算。

## 1. 实验对象与归因边界

| 冻结项 | A0 / A1 共同 | A0 | A1 |
|---|---|---|---|
| 模型、初始条件 | 同一路由/部署的 GLM-5.2，各角色同配置；初始 S₀ 字节哈希相同；同合法 Train、Gate 和 Audit 题 ID；同 judge、契约、用例截断 | — | — |
| Forward | 同顺序覆盖式轮换、seed 42、每轮 70 题、`g=4`、两轮、Generic Hint；相同 slot 温度、各角色 cap、Thinking、重试与并发策略；相同候选、蒸馏、合并、合成调用配额 | 原模板 | 候选生成与 A0 相同，不加桶 |
| 经验及合成 | 每轮一候选，所有阶段写血缘；两个臂的第二轮都读取第一轮**实际 committed** skill 快照。首轮未收时当前父本自然仍等于 S₀，不能记录成候选被提交 | 原蒸馏/合并；对实际父本做全段重写 | 证据锚定蒸馏、按 trigger/scope/recipe 去重；对实际父本应用带 precondition 的局部补丁 |
| 选择 | 同 **Net** 晋升：对共同冻结 S₀，在完整 Gate 测 `rescue−regress`，严格更优晋升，同分取更短；保留历史保守 infra 门控口径，另单列真回归、infra、matched net | 不测试切门 | 不测试切门 |
| 对照 | 冻结真正 GLM SkillOpt 字节哈希；独立重评同 Audit/协议，或仅复用完全同身份的记录；不进 Train/Gate、蒸馏或候选 | — | — |

**A0 历史忠实性冲突：** 旧代码的每轮改写/合成输入从初始 `s0_train` 读取，晋升仅保留 `best_S`；完全复刻它与“两臂第二轮继承已提交 skill”不可能同时成立。主要 A0 因此是 **parent-fed A0**：只共用父本接线修正，仍走旧全段合成和 merge。历史 A0 仅做描述性锚点，不混入新 A/B。`--evolver_v2` 既不保证 Forward 父本接线一致，也仍让模型返回完整 skill 文本，不满足本协议的真增量要求，不能直接拿此开关开跑。A1 是组合干预；两臂设计**不能**独立识别证据锚定、去重策略、局部编辑三者各自的作用。

**生产接线先决条件：** 当前实现是隔离 Mock 的执行/验收契约，不是在线 runner。接线时两臂共用父本解析、Generic Hint（显式固定，不吃 P2 当前默认值）、训练题序列、记录、配额制动。必须实测或以同部署真实原件核对各角色最终出站 model、route、Thinking 字段、stream 和 cap；客户端启动声明不能证明网关实际生效。若历史 wire 未落盘，预注册为一个共同的新协议，不冒称历史逐字复制；既有 S₀ 缓存只有身份全匹配方可使用。禁止同一个进程同时改变其他实验设置。

## 2. 血缘与局部编辑

追加式事件流：`request/rollout → failure_observation → raw_distill → exp_occurrence → adjudication → knowledge_cluster → merge_decision → patch_op → proposed_skill → committed_skill → behavior`。以 `run_id/arm/round/qid/slot/stage/attempt` 构建调用 ID；保存脱敏 wire 配置，原始 response（本地受控路径、SHA-256，禁止凭据）、judge 状态、原始失败锚点、父本及配对 `hard`、触发条件、适用范围、修法、反例、裁决人/版本、原始内容哈希。题 ID 和调用 ID 必须能回连；找不到原件标 `unknown`，不填 0、不给因果标签。

- **身份分层**：`exp_id` 是来源固定的出现事件；`knowledge_id` 是人工/规则复核的语义簇 ID，不等于文本哈希；`clause_id` 是稳定条款地址，另有前后字节 SHA、skill 字节 SHA 与结构 SHA。去重/拆分保留有向映射，不重写历史 ID。
- **有效新增知识**：同题同协议相对当轮父本硬 `0→1` 且真实失败证据可核对；修法具体，触发与 scope 可反驳；不是 S₀/已提交知识中的等价行为。单变体硬翻转只是支持信号，不能证明候选文本中的每一条都是原因；在训练证据不足时记 `unconfirmed`。独立 Audit 的消融用于判断迁移，不反向定义 Train 分母。按来源、scope、修法双人盲标；分歧无法解决则记 unknown，并报告未裁决数。
- **语义处置**：同 trigger、相容 scope 且行为等价才 `deduplicated`，必须指向可追踪的保留代表；部分重叠但互补时合并来源并保存约束；范围冲突隔离为 `conflict`；显式负证据 `rejected`；已确认新且有效、没有语义代表或被错误替换才记 `dropped`；无法辨别则 `unknown`。追踪候选提议和最终提交两个层级。
- **局部应用**：A1 合成输出结构化 `add/modify/delete/merge`，引用证据 ID、父本 SHA、条款 ID 和 before SHA；程序原子应用，保证未触及区段的字节与顺序不变，保护接口/输出契约。每轮至多触碰两条（增删及 merge 源均计），不得替换整个父本。非法、冲突或 stale patch → 记录为失败，不提交、不额外抽样重试；A0 也在同配额内处理无效合成。另验证实际 prompt 渲染边界与有效区段解析，不能只保留表面标题。
- **当轮父本诊断**：每个 Train qid 额外计一次父本答题（两臂相同），仅供血缘标注，不输入 A0 候选或改变 Net；不复用值不明的历史 response 充当证据。同一父本的结果不可跨不同模型协议混用。

| 量 | 统计口径（每臂每轮，含数量、分母、未知） |
|---|---|
| New Experience Discovery | 至少有一项经核实有效且父本未覆盖的独立知识簇的 Train 题数 / 有父本及候选有效证据的 Train 题数；另列去重后的簇数 |
| Distillation Success | 经核实有效发现中，蒸馏输出含可定位且保真 trigger/scope/recipe 的知识簇 / 蒸馏前可核实有效簇；格式合法率另报 |
| Semantic Deduplication | 经独立复核、能回到保真代表的等价 occurrence / 可审 occurrence；误合并、冲突、拒绝、丢弃、unknown 各自列账 |
| Experience Retention | 以**有效新增知识簇**为分母，分列蒸馏后、合并后、跨轮已提交层保留率；等价代表算保留，不按文本条数；分母为 0 时报 NA |
| Skill Integration | 经证据映射定位到候选/已提交条款且语义保真的知识簇 / 可判定有效新增簇；列 clause ID、行号和前后 SHA |
| Unique Rescue Contribution | 共同有效题中 `S₀=0, ablated=0, full=1` 数；另报 `ablated=1, full=0`，以及在历史 S₀-pass 中的 Regression Contribution（`S₀=1, ablated=1, full=0`） |

**反事实**：在 Audit 解盲前，冻结 A1 最终已提交 skill、一个仅逆转全部已采纳新增知识相关操作的版本；按逆序机械重放，恢复修改/合并/删除的原字节，不能再向模型请求重写。若操作有依赖，冻结为一个 bundle，不宣称单条贡献；若需要单条消融，必须另签预算并预先冻结分组，探索性结果不参与晋升。A1 无有效已提交条款时消融记 NA，不为 no-op 花调用。

## 3. 数据与统计

- 源材料按原始文件 SHA-256、排序 ID 列表 SHA-256、内容契约版本登记；按 difficulty、stdin/fn-call、S₀ hard/infra 分层做相交检查，同时检查规范化题面重复。训练只从审定的 Train 失败池抽取；`Val-Gate` 可受历史调参与筛选影响，**不因此成为独立 Audit**。优先用新合法、不与既有 Train/Gate 重叠且有同配置合法 S₀ 的外部题池作 Audit；如果没有，禁止靠从已用整批 Val 随机切片冒充独立证据。Test 只在 Stage 5 正式冻结且另获授权后用，本轮完全排除。
- 主要比较是 Audit 上最终 **A1 vs A0** 的逐题硬通过率差；一个 qid 一个二元单位、按 qid 与预先冻结的 ID 一一配对，记 `b=(0,1)`, `c=(1,0)`。冻结同一主分析共同有效题集（A0/A1/S₀/真 SkillOpt 都有效，无效数和原因逐臂公布）；同时报告成对最大交集作为敏感性。消融单列三方共同有效（full/minus/S₀）。 infra 不计真实回归；报告每臂覆盖率、各 S₀ 层缺失及将缺失极端赋值为输赢的净差上下界。若任一正式臂有效覆盖低于 95%，或缺失极端界可翻转主要净差，不能宣布 GO。
- 20,000 次 qid 成对非参数 bootstrap（有放回按题重抽，种子 `20261216`，percentile 95% CI，参照分母随重抽变化）；双侧 exact McNemar（α=0.05；b+c=0 ⇒ p=1）。固定验收次序：① A1−A0 点差至少 +3 pp，95% CI 下界 >0 且 McNemar p<.05；② 在同共同有效集相对真 SkillOpt 的差距收窄，若要宣称已超越，必须独立给出 A1−SkillOpt CI 下界 >0 且 exact p<.05；③ bundle 消融的独特救回 >0 且点净贡献正，同时报告 CI 和 McNemar；④ 在 S₀-pass 上 A1 真回归率不比 A0 恶化超过 **3 pp**（配对 bootstrap 单侧 95% 上界 ≤+3 pp）。阶段成功须看全部信号；消融 CI 跨零时只记机制线索，不宣称已证实知识带来独立收益。逐条及分层分析探索性、不用来宣布主要显著性。门槛不得根据结果修改。
- 两臂每轮、截至第 2 轮都报告发现与保留。如果两臂未发现经核实的有效新知识 → **发现阶段无信号**；若 A1 保留率改善但机制/性能未改善 → 查 scope 错配、合并语义与模型遵循；若有效配对数不足或置信区间宽 → 证据不足，不解释为无效。单轨两轮的区间只反映题间波动，不证明跨训练随机种子稳定。所有 Audit 分数在两臂 skill、消融、参数和脚本都哈希冻结后一次解盲。

## 4. 预算与批准边界

`G` = 可判定 Gate 题数；`H` = 有身份匹配合法 S₀ 的 Audit qid 数；预算以逻辑调用定义，网关 attempts 与 tokens 分开记。按两臂两轮、每轮 70 题：

| 阶段 | 每臂两轮 | 两臂或独立阶段 |
|---|---:|---:|
| Rewriter | 560 | 1,120 |
| Train Solver（4 变体） | 560 | 1,120 |
| Train 父本配对诊断 | 140 | 280 |
| Distill | 140 | 280 |
| Merge + compose | 4 | 8 |
| Gate（每轮一次，完整含 S₀-pass） | `2G` | `4G` |
| Audit（A0/A1/真 SkillOpt/A1 bundle 消融，合法 S₀ 已有） | — | `4H`；已有协议完全一致的参考可扣减；无消融为 `3H` |
| **合计** | **`1,404 + 2G`** | **`2,808 + 4G + 4H`** |

如 `G=337`，不含 Audit 是 **4,156**；如未来合法 `H=337`，四组 Audit 后 **5,504**（只是场景，不是已存在的 Audit）。允许每个 Solver 逻辑调用最多一次 infra 重试时，上界为 `4,208 + 8G + 8H`（如 G=H=337，**9,600 attempts**；仅允许 Solver 重试），并要求 transport 内部重试计入同一 attempts 限额、每阶段硬止损；若生产路径不能保证该上界则不得启跑。阶段输出上界为 `1120*4096 + 280*1500 + 4*2000 + 4*4096 + (1400+4G+4H)*solver_cap` token，再加受控重试输出和最大输入 token；请求 cap ≠ 实耗。分别从历史已落盘同角色 usage 估计实耗，未留存角色不给伪精确数字。新协议下无同身份 S₀ 时暂停，不擅自把重刷 S₀ 加进预算。金额只按批准后的实际单价/账单计算。场景 `G=H=337`：使用历史 Train/Val S₀ 均值的 **Solver 部分**基础估计约 **7.08M 输入+输出 token**，不含改写/蒸馏/合成、长 prompt 变化与重试；16384 Solver cap 下全角色基础请求**输出上限约 72.14M**，允许一次 Solver 重试则约 **139.25M**（均不是预估实耗，不含输入）。若独立 `H=882`，仍按 `G=337` 计，则 **7,684** 逻辑调用或最多 **13,960** attempts；这些只用于预算议价，不构成授权。上线前按各阶段 tokenizer 量测实际输入上限并固定 total-token/attempt/墙钟硬上限；当前不能给出可信总 token 点估或金额。

## 5. 启动条件与后续条件解锁

1. **离线 GO**：Mock 契约、历史审计、分区/身份核验可进行；**付费 NO-GO**，直到独立有效 Audit、历史配置/新线协议验收、生产接线与 dry trace、预算审批、统计冻结签核全部齐备。
2. 开跑前锁定原始 S₀、真 SkillOpt、训练 ID 序列、合法 Gate/Audit ID 与各 SHA；设计功效/最小可检测差；没有足够 Audit 则继续离线，不以 Gate 作为独立机制证据。验收 append-only ledger、崩溃逐题续跑、跳过 Test、失效 patch 失败退出，确保不会静默回退默认模型或烧完整预算。
3. Stage 5.2：只有 5.1 证实保留改善且仍有候选级有效重复，才比较 Generic / Fixed / Evidence-conditioned，同 `g=4` 和预算；记录独特救回、交集、语义相似度、失败机制及真回归，不能将 oracle union 当部署性能。
4. Stage 5.3：只有出现可检验的候选选择分歧，才在冻结候选离线比较 Net/Routed/Resguard/Soft-net，使用完整 S₀-pass 审计和独立层评估；不得用门控分数替代实际行为。
5. Stage 5.4：只有 GLM 机制结论可信，才单独申请 Pro 的迁移实验和 Flash 的非劣验证；各模型各自冻结合法 S₀、模型身份与验证协议。Pro P2 B 不在本轮预算。

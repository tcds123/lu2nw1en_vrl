# APPS-Plus Stage 5 范围修订（2026-12-16，决定记录；0 API）

**本文件取代 2026-12-16 上午 Stage 5 配套文档中与之冲突的范围条款**（`stage5_appsplus_preregistration_20261216.md`、`stage5_appsplus_audit_inventory_20261216.md`、`stage5_appsplus_power_revision_20261216.md`、`stage5_appsplus_interactions_20261216.md`、`stage5_appsplus_prelaunch_acceptance_20261216.md`、`stage5_appsplus_historical_audit_20261216.md`）。这些文件作为历史证据与离线审计保留原样，不删除、不改写其中已验证的事实。

## 决定

1. **暂缓独立 Audit 新题集建设**：不扩大数据集、不引入额外基准（不把 LCB / APPS 全量 / 其他外部来源做成 Stage 5 Audit）。`stage5_appsplus_audit_inventory_20261216.md` 的"0 个已认证 qid"保持为事实；原"必须有独立 Audit 才能付费"的门槛改为下面的历史 Validation 受限机制比较口径。
2. **研究聚焦 APPS-Plus**，解决当前 Evolver 在现有任务上的知识积累与性能提升问题；不建设更大的评测体系。

## 数据角色（修订后）

| 角色 | 用途 | 约束 |
|---|---|---|
| Train（Bolton Train 785，S₀-fail 池 326） | 经验/知识积累、轮间蒸馏与父本更新 | 只从此池抽训练题；不把 Train 分数当泛化证据 |
| 历史 Validation（Bolton Val 394；历史 GLM 可计分 337 = 207 S₀-pass + 130 S₀-fail） | 受限机制比较 + Net 门控 | **必须标注"历史使用"**：已参与原三轮 Gate 选择与真 SkillOpt 99 qid 选择，**无独立 Audit**。结论只能表述为"在已用 Val 上的机制对照/受限比较"，不能表述为独立泛化或正式超越。不以随机切分 168/169 冒充独立样本。57 个 fn-call infra 单列，不进主分母。 |
| Test | **严格隔离** | 不允许用于调参、门控、候选选择、消融挑选或任何中间决策；Stage 5 生产入口继续不构造 Test 路径（沿用无 Test 白名单入口要求）。 |

- 预注册中凡写"Audit"处，在修订口径下读作"历史 Val 受限比较（标注历史使用）"；"独立 Audit / 同协议新 S₀"相关启动条件**暂停适用**，待需要正式外部验证时另行重建。
- 原功效表（337 题在 +3 pp 下功效仅约 18.6%）仍有效：Val 337 题**不足以**支撑 +3 pp 的正式裁决，只能作机制与方向判断；不因修订而放宽或移动 +3 pp / CI / McNemar 等验收阈值，而是把结论定位降为机制证据，直到有合法独立样本。

## 优先次序

1. **P0 生产路径接线 + 离线验收**：无 Test 白名单入口、A0/A1 两臂显式配置绑定（Generic、父本接线）、字节保真局部补丁、三类稳定 ID 血缘、原子提交/崩溃续跑、全角色 wire ledger 与尝试/token 上限。以 `stage5_run.py` 离线假传输 runner 为基础做真实入口断网/故障注入演练（生产 GPU/API 实接需单独确认范围）。`--skip_test 1` 旧路径仍禁止作为 dry-run。
2. **知识是否真正保留**：以 Train 上可核实的有效新增知识簇为分母，报告蒸馏后 / 合并后 / 已提交层保留率，及去重、冲突、拒绝、丢弃、unknown 各自计数。重点回答原三轮"0 条新增条款提交"的根因。
3. **是否产生独特救回**：在历史 Val（S₀-fail 130 题）用冻结 A1 最终 skill 与其机械逆操作版本做 bundle 消融，数 `S₀=0, ablated=0, full=1`；并报回归贡献。
4. **是否改善 Val 上净收益**：A1 vs A0 在历史 Val 上的净收益与真回归变化（标注历史使用与低功效）。
5. **最小必要消融**：只做 P0/2/3/4 所需的最小消融（bundle 逆操作 + A1 vs A0 对比）。**暂停**定向单条/组合四 cell 交互实验（`stage5_appsplus_interactions_20261216.md` 的设计与 mock 保留，不作为本轮执行项）。
6. **付费 NO-GO 维持**：生产接线、数据契约（Train/历史 Val 白名单、Test 隔离守卫）、预算上界与实验协议全部通过验收后，单独提交启动申请；批准前 0 API 正式调用。

## 未改动

既有离线产物、旧正式结论、S₀ 缓存、Test 均未改动。

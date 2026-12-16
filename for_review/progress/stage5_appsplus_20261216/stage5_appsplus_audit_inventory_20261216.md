# Stage 5.1 独立 Audit 本地数据清单（2026-12-16；0 API）

> **2026-12-16 范围修订**：本文中"必须先建独立 Audit / 新题集"等条款已被 [stage5_appsplus_scope_revision_20261216.md](stage5_appsplus_scope_revision_20261216.md) 取代。历史 Val 仅作受限机制比较（历史使用）；Test 仍严格隔离；付费 NO-GO 不变。本文其余内容保留为证据记录。

**合格且可配对 Audit：0 个已认证 qid。** 这是在已知可用本地来源和权限下的结论，不是断言没有可以新建的外部数据。只打开既有明确 `train`/`val` 路径及元数据；**未打开正式 Test、旧 Test 结果、APPS 全量混合文件或其他基准 Test**，不通过对原始全集做补集找题。

| 来源（打开范围） | 到底有多少未暴露题 | 同协议 GLM S₀ / 结论 |
|---|---|---|
| `data/appsplus_seed42_boltonsplit/{train,val}/items.json` | Train 785 全部不可作为独立候选；Val394 已全部进入原 GLM 候选门控，真 SkillOpt 历史选集的 99 个 qid 也全在其中。337 个可计分为 stdin（130 fail/207 pass）；57 个 fn-call 历史 infra，不能改叫 Audit。 | 有历史 GLM 基线元数据（`outputs/rq3/glm-5.2-s0-thinkingoff_20261206/calls_val_s0.jsonl`），但不独立。Val SHA `556675327782f80027bfb161f65e9c701eb4ca176aa06b4b2bac7ab57039d54c`。 |
| `/data/zhuldz/skillopt/data/appsplus_capped_seed42/val/items.json` | 395，其中 394 个 ID 和规范化题面与 Bolton Val 重合；唯一额外的 `3011` 是协议已剔除的坏题，且与 Train `3953` 近重复，历史亦参与过选择。 | 0 新合法 qid。文件 SHA `36726ede28c9f256a535fa659511e958576371385794e577effd541f049e14ca`。排除证据 `docs/xmodel_unified_protocol_20261202.md:16`、`:23`；`docs/xmodel_skillopt_fair_protocol_20261202.md:25`。 |
| `/data/zhuldz/skillopt/data/appsplus_capped_seed42_valfix/val/items.json` | 394/394 同一批 ID 与归一题面，不是独立来源。 | 0；文件 SHA `13788c570d15d8131e058a53f4cf4b4dcab44d8469442fe33bf34ddadd4464e6`。 |
| `/data/zhuldz/skillopt/data/appsplus_t785_seed42/val/items.json` | 394/394 重合。 | 0；文件与 Bolton Val 同 SHA。 |
| `data/LCB`（目录名清点）、`data/ClassEval/README.md`、`data/CodeEval-Pro/README.md`、HumanEval/MBPP 目录 | 未确认有允许用于本研究的独立 stdin interview 子集。LCB 已知本地文件名是 Test；类/函数基准不能代替 APPS-Plus stdin 分布。 | 没有经审定的 GLM-5.2 同协议 S₀/对齐判分，不能入池；没有读取题面/样例结果来筛。 |
| `data/apps/README.md`、目录 `data/apps`、`data/OpenCodeInstruct`、`data/offline` | APPS Train 或后续独立来源只是候选；未验与 APPS-Plus 的题源复用、历史训练/选择曝光、近重复、数据权利和题型。`data/offline` 是旧诊断产物，不是新数据。 | 无本研究可配对的同协议 S₀；不把训练/混合数据改名为 Audit。 |

## 冻结前需要什么

- 用**独立来源凭据**证明不属于旧 Train/Gate/SkillOpt 选择资产及正式 Test（不打开 Test 来做匹配；要求数据提供方能证明来源/隔离，拿不到就不认证）。保留原始题源、授权、版本号、稳定 qid、题面规范化哈希、近重复簇、来源时间与去重理由。已看到的 exact-ID/规范化题面一致性不说明其他来源无语义重复。
- 当前主研究范围是可评分 **stdin/interview**。上游若提供 fn-call，只可作预先独立分层/扩展，需先修契约及同协议 S₀，不能掺进主要口径补样本数。按同一 evaluator、截断和验收规则确认合法题，数据 ID 顺序、合法性排除和角色协议一起哈希冻结。
- 只有取得合法新样本、同部署同配置的 S₀、A0/A1/真 SkillOpt/消融才能配对。冻结后不任意删题/补题。现有 `docs/stage5_appsplus_manifest_20261216.json` 的 `independent_audit_ids=null` 继续保持；不能伪造 Audit 哈希。
- 规划规模：若要求检测 +3 pp，80%/90% 的 McNemar 规划需要 1,950/2,590 共同有效题；按 5% 每组独立缺失需 **2,395/3,180 道全新题，以及等量首次 S₀ 逻辑请求**，仅 S₀ attempts 上限为 4,790/6,360（至多重试一次）。若以真 +4 pp、80% 部分联合验收为规划点，需 1,490 共同有效、1,830 新题和 1,830 次 S₀ 初评。缺失、鉴权、采样与预算详见 `stage5_appsplus_power_revision_20261216.md`。新题初评须独立批准；**不重刷已存在的 S₀**。

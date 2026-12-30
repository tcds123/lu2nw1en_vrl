# APPS-Plus 最终科研收尾汇总（APPSPLUS_FINAL_RESEARCH_SUMMARY）

> 生成 2026-12-30 · 0 新 API（全部读自冻结回执/产物） · Flash C0 正式实验 2026-12-30T06:35:51Z `FINAL_READY`
> 口径：Flash 与 GLM 均按 **C0** 对照（stdin 2474 用官方 stage5 评测器；291 非 stdin 题用 `harness_v2`）；
> GLM 的原始协议分数原样保留，不改。F（Flash）= P；GLM 冻结 winner = AR1。
> 配套文件：`APPSPLUS_EXPERIMENT_MATRIX_UPDATED.csv`（原始 Q01/Q02/Q03/Q13/Q14 + 扩展 E01–E12）、`CROSS_MODEL_KNOWLEDGE_RETENTION.md`、
> `EXPERIENCE_POOL_LINEAGE.md`、`APPS_POOL_ABLATION_PREFLIGHT.md`、`A0FIX_ALGORITHM_SPEC.md`、`stats_*.json`、`*.py`。

---

## 0. 一页结论

**Flash C0（DeepSeek-V4-Flash，Thinking OFF，C0 协议，Test2765，hard pass@1）**

| 臂 | 定义 | Test2765 | 通过率 | 备注 |
|---|---|---:|---:|---|
| S | 历史 Flash S₀（初始 skill） | 2085/2765 | **0.7541** | 固定参照 |
| K | 历史 Flash SkillOpt 技能 | 2137/2765 | **0.7729** | 固定强基线 |
| **P = F** | 本轮 A0fix 两轮晋升父本（R1 接受 net+36；R2 拒 net+17） | **2266/2765** | **0.8195** | **锁定 F = P** |
| R | 由 P + 自身训练证据的 AR1 候选 | 2238/2765 | 0.8094 | 预定修订对照（Gate 晋升，Mini559 471 ≤ P 474 → 未选） |

配对（共同有效 2765 题，paired bootstrap 10000 seed 42 + 精确双侧 McNemar）：
- **P − S = +181 题（+6.546pp），95% CI [+4.919, +8.137]，p = 1.1e-15** ← 主结果
- **P − K = +129 题（+4.665pp），CI [+3.146, +6.184]，p = 2.7e-9** ← 主结果（F 超过冻结 SkillOpt 强基线）
- K − S = +52（+1.881pp），CI [+0.398, +3.327]，p = 0.013
- R − S = +153（+5.534pp），p = 1.5e-11；**P − R = +28（+1.013pp），CI [−0.36, +2.35]，p = 0.16（n.s.）** ← AR 相对父本无显著增量
- 0 missing / 0 infra（四臂全 2765 valid）

**跨模型（GLM C0，参考 offline_20261228 复核）**：S0 1626 / P 1723 / AR1 1768 / SkillOpt 1891（n=2764）。
AR1−S0 +142（p=3.6e-9）、**AR1−P +45（p=0.060，n.s.）**、AR1−SkillOpt −124（p=2.1e-7）。
→ 两个模型一致：**A0fix（P）相对 S₀ 显著提升；AR1 相对父本 P 的边际收益不显著**；SkillOpt 在 GLM 上仍最强，但
**Flash 上 A0fix（P）显著超过 SkillOpt 强基线（+4.67pp，p=2.7e-9）**，GLM 上则落后 SkillOpt（−4.49pp，p=2.1e-7）。

---

## 1. 原始实验矩阵编号（2026-12-30 医正）与本轮扩展问题（E01–E12）

**原始 Q 编号（总控 2026-12-30 给定，原件《12-28 实验现状》仍不在磁盘 → 仅这五项可核；其余 Q0x 无法核验）**：

| 原始 Q | 原始定义（总控给定） | 本收尾的对应材料 | 状态 |
|---|---|---|---|
| Q01 | Flash C0 完整演化及冻结映射 | `freeze/FREEZE.json`（F=P，S/K/P/R 身份）；`evolve/rounds.json`（R1 接受 +36 → P；R2 拒 +17）；`freeze/final_skill.md` = P | ✅ closed |
| Q02 | Flash C0 完整评价面板 | `eval/scores_{S,K,P,R}.json`；`stats_flash_c0.json`（full 2765 / stdin 2474 / class 260 / fn 31 / excl13 2752 / no_fn 2734；四臂 2085/2137/2266/2238） | ✅ closed |
| Q03 | GLM C0 旧回答重判 | `glm52_appsplus_per_item_2765.csv`（c0_* 列）；`results_c0_final.json`（1626/1723/1768/1891；AR1−P +45 p=.060） | ✅ closed |
| Q13 | 统计复现、实际成本及有效题分析 | `stats_*.json`（bootstrap/McNemar 复现）；quota 15,727 req / 80.98M tok；GLM coverage_cost；known-13 审计（四臂均 4/13）；有效题 2765（0 infra） | ✅ closed |
| Q14 | 历史开发暴露与近重复审计 | Mini559 ⊂ Test2765（选版集）；Train785 ∩ Test2765 = ∅；近重复沿用 12-24 审计（21 对，影响≈1 题，未重跑） | ✅ closed |

**原 Q04–Q12、Q15–Q19**：原件缺失，本轮无法核验其编号与内容 → 记为 `unverifiable_original`（`APPSPLUS_EXPERIMENT_MATRIX_UPDATED.csv`
中 `qid_scheme=original_Q01..Q14` 的行只保留上述 5 项；其余原始编号**不覆写**）。**原 Q09 属数学线 AIME T-G，与代码线无关**（上一轮
误将其重命名为代码线「行为收益 vs 真实知识获取」，已在 `EVIDENCE_INDEX.md` 更正）。

**本轮扩展研究问题（独立编号 E01–E12，不覆盖原始 Q01–Q19）** — 对应矩阵行 `qid_scheme=E##`：

| E | 内容 | 状态 | 主要结论 |
|---|---|---|---|
| E01 | Flash 四臂身份与 P 身份核验（file sha vs clause digest） | ✅ | S 40c8886c / K a4f8518c / P 979b1229（clause sha；file sha 3fd67b5d）/ R c8c7bf6d；F=P；正式求解注入 = P 文本（2765/2765 精确） |
| E02 | Flash 四臂完整评价面板 + 分层 + 敏感性 | ✅ | 全 2765 / stdin 2474 / class 260 / fn 31 / excl13 2752 / no_fn 2734；结论见 §2 |
| E03 | GLM C0 精确计数与配对（原协议 vs C0） | ✅ | 1626/1723/1768/1891（n=2764）；AR1−P +45 p=.060；见 §4 |
| E04 | 排除 13 题敏感性 / 有效题分析 | ✅ | Flash 与 GLM 结论不变；13 题四臂均 4/13 |
| E05 | 历史开发暴露与近重复（复用 12-24 审计） | ✅ | Mini559⊂Test2765；Train∩Test=∅；21 近重复对 |
| E06 | 实际请求 / Token / 耗时成本 | ✅ | Flash 15727 req / 80.98M tok；R1 5.48M + R2 8.25M；GLM 明细（§6） |
| E07 | 跨模型 S0→P / P→R / S0→F 八态与能力保持 | ✅ | 八态计数 + 分层（`states8_contributions.csv`、`CROSS_MODEL_KNOWLEDGE_RETENTION.md`） |
| E08 | AR1 净增 23 题中 17 题来自回退减少 — 在 Flash / GLM C0 下是否成立 | ✅ | GLM orig 17/23 成立；GLM C0 18/45；**Flash C0 R−P −28（P 优于 R）→ 未复现** |
| E09 | 行为收益 vs 真实知识获取 | 🟡 open_analysis | 仅行为口径可观测（stdin 为主）；因果未证 |
| E10 | 经验池 / 知识演化谱系与证据链 | ✅ | Flash 25→25（22 条编辑）；GLM 12→13（+3/−2/9 改）（`EXPERIENCE_POOL_LINEAGE.md`） |
| E11 | 晋升 / 被拒 / 池继承状态 | ✅ | Flash R1 accept→P；R2 reject 但池仍更新；GLM P=R1；pool 与 Skill 独立更新 |
| E12 | Pool 消融离线预检（+ 核心消融预检） | ✅ 预检 | 需授权；**修正后** No-Pool-R2 = 969 次 / ~5M tok / ~1.7–2.5 h（`CORE_ABLATION_PREFLIGHT.md`、`APPS_POOL_ABLATION_PREFLIGHT.md`） |

**2026-12-30 新增交付物**（本轮第二次任务）：`APPSPLUS_ALGORITHM_LINEAGE_AUDIT.md`、`ALGORITHM_MODULE_MATRIX.csv`、
`HISTORICAL_VS_A0FIX_DIFF.md`、`CORE_ABLATION_PREFLIGHT.md`、`PAPER_MAIN_EXPERIMENT_MATRIX.csv`、`PAPER_ABLATION_MATRIX.csv`、
`A0FIX_ALGORITHM_SPEC.md`（修订 v1.1）、`states8_contributions.{csv,json}`。

---

## 2. Flash C0 正式结果（第一手）

### 2.1 技能身份

| 臂 | 冻结 sha256（前 16） | 类型 | chars |
|---|---|---|---:|
| S | `40c8886cc6889c00` | 文件字节 sha | 1797 |
| K | `a4f8518ca49e6d0d` | 文件字节 sha | 2986 |
| P (=F) | `979b1229e4424cfa` | **parse_skill clause sha**（=A0fix committed_sha256）；file sha `3fd67b5d…` | 7981 |
| R | `c8c7bf6d16787268` | 文件字节 sha | 15827 |

⚠️ 说明：`fc_analyze.py` 的 identity_check 对 P 报 MISMATCH，是因为该脚本用**文件字节 sha** 去比冻结 sha，而 P 的冻结 sha
是与 A0fix `committed_sha256` 一致的 **clause 结构 sha**；**P 正文 = round_1 候选原文（逐字节一致，7981 chars），身份无误**。
这是分析脚本的显示口径问题，未改冻结结果，未改脚本。

### 2.2 主结果（Test2765，C0）

| 臂 | n_valid | hard_pass | pass rate | missing/infra |
|---|---:|---:|---:|---:|
| S | 2765 | 2085 | 0.7541 | 0 |
| K | 2765 | 2137 | 0.7729 | 0 |
| **P (F)** | 2765 | **2266** | **0.8195** | 0 |
| R | 2765 | 2238 | 0.8094 | 0 |

### 2.3 关键配对（4 格 / CI / McNemar）

| 对照 | n | A pass | B pass | A only | B only | net | Δpp | 95% CI (pp) | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| P−S | 2765 | 2266 | 2085 | 348 | 167 | **+181** | +6.546 | [+4.919, +8.137] | 1.1e-15 |
| P−K | 2765 | 2266 | 2137 | 299 | 170 | **+129** | +4.665 | [+3.146, +6.184] | 2.7e-9 |
| K−S | 2765 | 2137 | 2085 | 239 | 187 | +52 | +1.881 | [+0.398, +3.327] | 0.013 |
| R−S | 2765 | 2238 | 2085 | 334 | 181 | +153 | +5.534 | [+3.906, +7.089] | 1.5e-11 |
| P−R | 2765 | 2266 | 2238 | 202 | 174 | +28 | +1.013 | [−0.362, +2.351] | 0.164 |

### 2.4 面板（子集一致）

| 面板 | n | P−S net / pp | P−K net / pp | 结论 |
|---|---:|---|---|---|
| full_2765 | 2765 | +181 / +6.55 | +129 / +4.67 | 同主结果 |
| stdin_2474 | 2474 | +182 / +7.36 (p 3.1e-16) | +130 / +5.25 | 增益几乎全在 stdin |
| excluding known-13 | 2752 | +181 / +6.58 | +129 / +4.69 | 结论不变 |
| no_fn_2734 | 2734 | +179 / +6.55 (p 1.8e-15) | +127 / +4.65 | 结论不变（去掉 31 道 fn 题，n 少 31） |

### 2.5 分层（接口形态）

| 臂 | stdin 2474 | class_solution 260 | fn_style 31 |
|---|---:|---:|---:|
| S | 1825 (0.7377) | 236 (0.9077) | 24 (0.7742) |
| K | 1877 (0.7587) | 236 (0.9077) | 24 (0.7742) |
| P (F) | 2007 (0.8112) | 233 (0.8962) | 26 (0.8387) |
| R | 1982 (0.8011) | 228 (0.8769) | 28 (0.9032) |

**P 相对 S 的 +181 = stdin +182 − class 3 − fn 2**。class-Solution 在 Flash C0 下 P 反而 −3（harness_v2 语义下 236→233）；
`K` 与 `S` 的 class/fn 完全相同（236/24），说明 P 的增益是纯 stdin 上新增救回（348 救回 vs 167 回退，回退率 167/2085=8.0%）。
（注意：与 GLM 的 class-Solution 分数不可直接比：GLM 的 class 260 题长期接近 0 是官方 stdin 判题器对该题型失效所致。）

### 2.6 排除 13 题敏感性（扩展 E04）

- 13 道参考解失败题（与 GLM 同一名单）：四臂都恰好 4/13 通过 —— 对净差无影响。
- excl_known13（n=2752）：P−S +181（p 1.1e-15）、K−S +52（p 0.0134）、R−S +153（p 1.5e-11）→ 不变。
- excl_class260（n=2505）：P−S +184（+7.35pp, p 1.9e-16）、K−S +52（p 0.0129）、R−S +161（p 5.0e-13）→ 不变。

---

## 3. 决策链（锁定规则，逐步）

| 阶段 | 内容 | 结果 |
|---|---|---|
| S0 训练参照 | Train785 | 591/785 = 0.7529 |
| S0 gate 参照 | Gate337 | 240/337 = 0.7122 |
| A0fix R1 | 70 题 → 4 变体/题 → 蒸馏 → merge → compose → Gate337 | **接受** net +36（救 55 / 退 19）；committed P（979b1229） |
| A0fix R2 | 同上，父本=P | 拒绝 net +17（救 38 / 退 21）；best 保持 36，committed 仍 P |
| AR 证据 | P 自身训练记录选 24 题（hard 6 / protect 6 / rescue 12） | 选中 24（可用 70） |
| AR 诊断/修订 | 1 diagnose + 1 revise | R = c8c7bf6d（15827 chars） |
| Gate_r | R on Gate337 | 277/337 hard；救 53 / 退 16 → net 37 > P 36 → **promoted** |
| Mini559 | P 474 vs R 471 | **R ≤ P → F = P**（R 保留为对照） |
| Freeze | 四臂 S/K/P/R，final_skill.md = P | 冻结 11:04:50Z |
| Formal eval | 4 臂 × 2765 | 全 0 missing/infra |

---

## 4. GLM C0 精确计数与配对（对照，均来自 12-28 复核结果）

### 4.1 总表

| Arm | 原协议硬通过 | **C0** | Δ(C0−原) |
|---|---:|---:|---:|
| S0 | 1607/2765 (0.5812) | **1626/2765 (0.5877)** | +19 |
| A0 | 1657 (0.5993) | **1670 (0.6036)** | +13 |
| A1 | 1591 (0.5754) | **1611 (0.5823)** | +20 |
| P (A0fix) | 1705 (0.6166) | **1723 (0.6231)** | +18 |
| AR1 | 1728 (0.6250) | **1768 (0.6394)** | +40 |
| SkillOpt | 1888/2764 (0.6831) | **1891/2764 (0.6842)** | +3 |

### 4.2 C0 配对

| 对照 | n | net | Δpp | 95% CI | McNemar p |
|---|---:|---:|---:|---|---:|
| AR1−S0 | 2765 | +142 | +5.14 | [+3.44, +6.80] | 3.6e-9 |
| AR1−P | 2765 | +45 | +1.63 | [−0.04, +3.29] | 0.060 |
| AR1−A0 | 2765 | +98 | +3.54 | [+1.84, +5.24] | 5.1e-5 |
| AR1−SkillOpt | 2764 | −124 | −4.49 | [−6.15, −2.82] | 2.1e-7 |

原协议对照（不变）：AR1−S0 +121（p 2.2e-7）、AR1−A0 +71（p 0.0026）、AR1−P +23（p 0.33 n.s.）、AR1−SkillOpt −161（p 2.0e-12）。
C0 把 AR1−P 从 +23 抬到 +45，全部来自 class-Solution（+24，27 vs 3）+ fn −1，stdin 不变（+22，p 0.35）。
（与上文已有离线研究一致，本文件只复述作并列，不重复分析。）

### 4.3 GLM 排除 13 题敏感性（C0）

n=2752：AR1−S0 +141（+5.12pp，p 4.2e-9）、AR1−P +43（+1.56pp，p 0.072）、AR1−SkillOpt −126（p 1.3e-7）。
排除 13 题或 3 题缺库后结论都不变。

---

## 5. 跨模型知识获取与能力保持（摘要；全文见 `CROSS_MODEL_KNOWLEDGE_RETENTION.md`）

| 模型（C0） | S0→P net | P→R net | S0→F net | 说明 |
|---|---:|---:|---:|---|
| GLM-5.2 | +97（化简为 P−S0 = +97） | +45（R−P） | +142 | AR1 显著优于 S0，对 P 不显著 |
| Flash | +181 | **−28**（P 优于 R +28） | +181（F=P） | P 显著优于 S0 与 SkillOpt；R 不如 P |

- **AR1 的 +23 由 17 题“减少原有能力回退”构成**（GLM 原协议：新救回 +6，回退减少 +17）——在 GLM C0 下仍是
  “回退减少 18 题”为最大单项（+45 = 新救回 27 + 回退减少 18）；**在 Flash 上该现象方向相反**：
  Flash 的 R 比 P 新救回 −14、回退 +14 → R 净 −28。
- 八态逐题计数与能力保持贡献（S0-pass kept / lost）见详文 §2–§4；按 stdin / class / fn 分层。

---

## 6. 成本（扩展 E06，实测）

**Flash C0**（quota.json，46.06h，t0 2026-12-28T08:32:07Z）：
- 总计 **15,727 outbound requests / 80,978,573 tokens**（cap 18000 / 150M）。
- 按角色：solve 13,645 req（67.06M）；gate 674（3.57M）；rewrite 560（4.35M）；train 560（3.89M）；
  parent 140（0.98M）；distill 140（0.79M）；merge 2（0.14M）；compose 2（0.022M）；diagnose 2；revise 2。
- 按阶段（EVO ledger）：训练/演化 2,078 逻辑调用（R1+R2），AR 2，Gate_r 337，Mini P+R 1,118，formal eval 11,060。

**GLM-5.2**（review package coverage_cost.json，离线重读）：
- A0fix(P) 训练：2,078 calls，6.77M tok（4.69M prompt + 2.08M completion）
- TEST_EVAL 4 臂：S0 4.61M + A0 6.49M + A1 5.84M + SkillOpt 16.69M ≈ 33.6M tok（各 2765 条）
- SkillOpt 训练：3,055 calls，19.95M tok
- AR1 weekend：gate 337 0.96M + diagnose/revise 0.11M + Mini559 1.47M + Test1965 5.36M + …

---

## 7. 剩余矩阵缺口与建议（等待进一步授权）

1. **E12 Pool 消融**：离线预检可行（`APPS_POOL_ABLATION_PREFLIGHT.md`、`CORE_ABLATION_PREFLIGHT.md`）。**修正成本**（2026-12-30）：
   No-Pool-R2（复用 70 parent）= **969 次 / ~5.0M tok / ~1.7–2.5h**（1,039 含 parent 重算）；merge+compose+gate 探针 = **339 次 / ~1.83M tok**；
   四项核心消融最小组合 ≈ 1,645 次 / ~8.5M tok / ~3.5–4h。**未启动，待授权**。旧版 1,938/676/12.76M 作废。
2. **E09 行为收益 vs 真实知识获取**（扩展编号 E09；注意不是原始 Q09）：现有证据只能把 "knowledge acquisition" 操作化为"在 stdin 题上新增救回"，无法从
   行为层直接区分"学到新规则"与"更好的输出纪律/提示遵从"。已在 `CROSS_MODEL_KNOWLEDGE_RETENTION.md` §5 标明为**开放问题**（矩阵中 E09 唯一 open_analysis 行）。
3. **GLM 与 Flash 的 class-Solution 不可直接比**：GLM 官方协议对该题型失效（0/260）；C0 下 GLM AR1 27/260、Flash P 233/260。
   跨模型比较只允许 C0 同口径；主表仍以各自冻结口径为准（GLM 原协议、Flash C0）。
4. **AR1-P 在 Flash 的 P−R n.s.**（+28，p 0.16）——不要写成"R 更差"，只能说"无显著证据"。
5. 冻结口径没有被本次收尾改动；文件身份、题单哈希、判题器 sha（harness_v2 `2527e2e4…`）不变。

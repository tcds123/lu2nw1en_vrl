# paper_results/ — 旧版研究证据总表（已合并，保留为历史）

> ⚠️ **本文件为 2026-12-14 旧快照，其中若干行已被更正。当前权威总表是 `for_review/README.md` §3.3 与 `docs/weekly_report_20261215.md` §4。**
> 保留原因：记录更正前后差异 + §III 要求"不删除原始历史证据"。冲突处以 README.md 为准。

## 已更正项（2026-12-16 复核）

| 旧表述（本文件） | 更正后 | 依据 |
|---|---|---|
| §3 Flash Thinking 6 题全截断 = 模型自身推理长度 | **部分撤销**：根因是字段写法 bug（`thinking.type` vs `enable_thinking`）+ 非流式；修复后 Flash Thinking S₀ k5 可评分 0.2366 | MANIFEST retraction #2、README §3.3.6 |
| §5 GLM LiveMath S₀ 0.1878，v2-full 进化进行中 | 该 run 已放弃（`running-glm-nb-v2full` = abandoned）；GLM 结论只以 APPS-Plus test2765 为准 | MANIFEST 状态、README §7 |
| §4 GLM routed vs S₀ +4.12 [+2.7,+5.6]，routed vs soft +4.09 strong | 真臂复核：真 SkillOpt vs S₀ +8.83（n2752）、Routed vs S₀ +4.67（n2761, p=4.6e-8）、Routed vs 真 SkillOpt −4.22（p=1.7e-6）、Soft vs S₀ −0.25（n.s.）。旧"routed > SkillOpt 显著"**已撤销**（Soft 曾被误标 SkillOpt）。数值差异源于题集口径（test2761 vs 真臂 n） | `glm_all_pairs.json`、README §3.3.2 |
| §4 口径 test 2761 | 真 SkillOpt 臂 n2752、Routed n2761、S₀ 2765、Soft 2765——各臂有效对 n 不同，逐个报告 | `glm_all_pairs.json arm_sizes` |

## 仍成立（未改动）

- §1 LiveMath test106 各 v2 skill（G₁/G₃/LEAF1/LEAF2/G₄）Δ 见下方保留表 → 与 README §3.3.1 一致（LEAF2 +8.18 为 test106 历史补评，非 Run F 重测）。
- §2 Run F select71 择优 0.3192，12/12 KEEP-PARENT。
- §6 口径铁律 1–4 仍有效：test106 ≠ select71 ≠ APPS-Plus test2765；LEAF2 不同测集数字不可混用；模型 V3.2 ≠ GLM-5.2 ≠ Flash。

---

## 保留：§1 LiveMath × DeepSeek-V3.2 (k=3, test106)
| Skill | Δ vs S₀ | CI 下界 | verdict |
|---|---|---|---|
| G₁ 987b015dfc | +3.14pp | −2.52 | medium |
| G₃ d60bba73bf | +5.66pp | +0.63 | strong |
| LEAF1 89c7e17765 | +5.66pp | +0.31 | strong |
| **LEAF2 0c05cbd8a8** | **+8.18pp** | **+3.46** | strong (历史补评) |
| G₄ cbab480ae4 | +0.94pp | −4.40 | medium |

## 保留：§2 Run F
- 12 候选全 KEEP-PARENT, Best=Last Global=LEAF2 (select71 mean_pass **0.3192**), test106_used=false.

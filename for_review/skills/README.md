# skills/ — Skill 全文 + 进化血缘

## 论文级精选 skill（`paper_results/livemath_skill_evolution/skills/`）
命名 `<身份>_<hash前10位>.md`，含完整 skill 文本：
- `S0_68571cb2a6.md` — 原始基线 S₀（固定参照）
- `G1_987b015dfc.md` — Iter1 OC 全局晋升（test106 +3.14）
- `G3_d60bba73bf.md` — Iter1 HY 全局晋升（test106 +5.66, 显著）
- `G4_cbab480ae4.md` — Iter2 OC 全局终点（test106 +0.94, 退化）
- `LEAF1_89c7e17765.md` — Iter1 TP 叶晋升（test106 +5.66, 显著, 回顾测）
- `LEAF2_0c05cbd8a8.md` — Iter2 TP 叶晋升（test106 +8.18, CI+3.46, 显著, 回顾择优）— Run F fork 起点

## 进化树 blobs（`evolution_tree_blobs/`，38 个）
按 skill md5 去重的全文。覆盖 Run E v2 + Run F 全部候选节点。对应血缘见 `results/runF_evolution_tree/nodes/*.json` 的 `parent_id` / `extra_parent_ids`。

## Run F 正式 run best_skill（`formal_leaf2/run_20261209_153855/`）
- `best_skill_iter1.md` / `best_skill_iter2.md` — Run F 两轮的 keeper（均 = LEAF2，12/12 KEEP-PARENT）。

## 血缘要点
```
S₀ 68571cb2a6 (n00001)
 ├─ n00003 987b (G₁, Iter1 OC 全局)
 │   └─ n00020 cbab (G₄, Iter2 OC 全局终点, +0.94)
 ├─ n00013 d60b (G₃, Iter1 HY 全局, +5.66)
 ├─ n00008 89c7 (LEAF1, Iter1 TP 叶, +5.66)
 └─ n00009 ff33 (Iter1 TP 模板, 未晋升)
      └─ n00021 0c05 (LEAF2, Iter2 TP 叶, +8.18)  ← Run F fork 起点
           └─ n00033…n00044  (Run F 12 候选, 全 KEEP)
```
详见 `results/runF_evolution_tree/evolution_tree.mmd`。

## 代码线 SkillOpt P0-D skill 全文（`skillopt_p0d_785ad8170f2a.md`）
- 来源：`/data/zhuldz/skillopt/outputs/p0d_native_rerun_20261130/best_skill.md`（md5 `785ad8170f2a5bbd8be9202bf162b1c0`, 7333 bytes），即 LiveMath test106 SkillOpt +7.23 的 skill 全文。本包已复制为 `skillopt_p0d_785ad8170f2a.md` 以便离线复读。
- **hash 口径说明**：ledger `memory/livemath-skill-evolution-ledger.md` 记的 `94031ea359d`（"7329 chars"）是当时 JSON `cand_md5`，**非本文件内容哈希，不可逐字节再现**（见 `docs/weekly_report_20261215.md` §85）。论文引用统一用 `best_skill.md` 的文件 md5 `785ad8170f2a`；`94031ea359d` 标注为不可复现的历史 cand_md5，不代替文件哈希。

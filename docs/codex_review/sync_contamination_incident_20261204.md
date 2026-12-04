# 事故记录: 全项目同步将已否决的未提交开发代码推入正式远端分支 (2026-12-04)

## 1. 事实

- 远端 `origin/e-corrected` 的 `ed9b2e4`（作者 root，2026-12-04 10:11，父 `857b3b5`）以
  “chore: 全项目同步”名义提交，包含 `rl/train/verl1/skill_evolution/skill_evolver_math.py`
  (+27/−10) 与 `skill_evolver_math_e.py` (+125/−43) 的改动。
- 用逐行比对核实: `ed9b2e4` 对 `skill_evolver_math.py` 的 27 行新增，与
  `docs/codex_review/archived_uncommitted_20261201/main_tree_e64aabd_uncommitted.diff`
  （2026-12-01 归档的“已否决 B7–B11 尝试”）中同文件的 27 行新增**完全一致** (sync ⊆ archived,
  0 行差异)；`scripts/rq3_b_train_arm1.py` 同样 39/39 行一致。
- 该实现即设计冻结文档 `docs/b7_b11_design_freeze_20261201.md` §4 判定的错误方案
  (`_has_G_evidence = _inherit_active or _leaf_is_G` → L≠G 分支永久失去全局竞争资格；
  `_leaf_beat = val_delta > 0` 在 inherit 下用 vs-G 证据做叶替换)。

## 2. 同步机制 (推定为对 2026-12-01 现场核查的印证)

2026-12-01 Step 0 核查时, 主树 `/data/zhuldz/lunwen` 的 `skill_evolver_math.py` /
`skill_evolver_math_e.py` / `scripts/rq3_b_train_arm1.py` 正处于**未提交修改**状态, 内容与
`b7_b11_paused_attempt_20261201.patch` 逐行相同。用户当时裁定: 主树保持原样, 不 reset、
不带入正式修复；正式修复在独立工作树 `b11-impl-v2` (基于 `e64aabd`) 中进行。

“全项目同步”类提交 (如 `ed9b2e4`, 以及更早的 `53a9945`/`1e10ce3` 同系列 “同步工作区”)
显然是在主树做了 `git add -A` 式全量提交, 于是把主树中滞留的**已否决未提交改动**一并
提交并推送。提交者并非有意采纳该方案——message 中完全未提及 B7/B8/B9。

## 3. 影响范围

| 文件 | 归档新增行 | ed9b2e4 新增行 | 同步内容 ⊆ 归档 |
|------|-----------:|---------------:|:---:|
| `rl/train/verl1/skill_evolution/skill_evolver_math.py` | 27 | 27 | ✅ 逐行一致 |
| `rl/train/verl1/skill_evolution/skill_evolver_math_e.py` | 125 | 125 | ✅ |
| `scripts/rq3_b_train_arm1.py` | 39 | 39 | ✅ |
| `memory/d1p-attribution-20261130.md` | 74 | 74 | ✅ |
| `memory/glm-s0-infra-refill-20261130.md` | 28 | 28 | ✅ |
| `memory/mathline-weekend-execution-20261128.md` | 43 | 43 | ✅ |
| `memory/pro-research-line-20261130.md` | 4 | 4 | ✅ |
| `CLAUDE.md` | 7 | 9 | ❌ (9 行中含 2 行其他会话改动, 归档 7 行应包含在内) |
| `docs/phase2_issues_202611.md` | 85 | 684 | ❌ (684 行, 含归档 85 行 + 其他会话大量新增) |

结论: 2026-12-01 归档的全部 9 个文件的未提交改动, 均经 `ed9b2e4` 进入正式远端分支;
其中 evolver 两份源码与 rq3 脚本影响功能正确性, 其余为文档/记忆类。

影响面: **e-corrected 分支的 evolver 代码线**。远端 `origin/e-corrected` = `3479449`
(→ `870fc17` 本地) 均继承此状态。正式修复分支 `b11-impl-v2` (基于 `e64aabd`, 不继承) **不受污染**。

与正式修复的关系: 两者对同一函数区域给出**互斥**实现 (`_has_G_evidence` vs `_op_compete`),
将来合入 e-corrected 时这几处必然冲突, 且必须采用 `b11-impl-v2` 版本。`afb16d8` 中
`_op_compete` 8 处、`_interactive_report` 4 处, `_has_G_evidence`/`_leaf_beat` 均为 0。

## 4. 防污染措施 (本轮仅记录, 未修改任何其他项目任务)

1. 正式修复只在独立工作树/独立分支进行; 主树不承载未验收代码。
2. 同步类提交前应 `git status` 检查未跟踪/未提交项, 禁止对含实验性改动的路径做全量
   `git add -A`; 对被否决的路径应显式 `git checkout --` 或移入归档目录。
3. 合入 e-corrected 时, 对 `skill_evolver_math.py` / `skill_evolver_math_e.py` /
   `scripts/rq3_b_train_arm1.py` 必须以 `b11-impl-v2` 为准逐项裁决 (见第 3 节)。
4. 归档目录 `docs/codex_review/archived_uncommitted_20261201/` 现已被 `ed9b2e4` 提交进
   正式分支 (仅文档, 无害); 可作为比对基线。

## 5. 未执行事项

- 未回滚/改写远端历史, 未对其他人/其他项目的运行中任务做任何干预。
- 未合并 e-corrected, 未触碰主树。

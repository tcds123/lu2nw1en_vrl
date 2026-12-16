# ALGORITHM — 数学研究线 (LiveMath / AIME) 实际算法机制

> 本文件基于 `code/runf_lib/`、`code/math/`、`code/aime/` 的**真实源码**抽取，标注 `file:line`。
> 区分四层状态：**(a) 设计设想 / (b) 已实现 / (c) 运行时启用 / (d) 已验证有效**。
> 代码版本：Run F = `runf_lib/skill_evolver_math_f.py`（commit cabf910 派生）；Original = `code/math/skill_evolver_math_original.py`（非 E 版）；E 版 = `code/math/skill_evolver_math_e.py`。

---

## 0. 一句话

数学线有两套算法形态：**Original**（单链 K-patch 累积，test106 +6.92pp）和 **Redesign**（facet 树多轴并行 + L/G 双路竞争 + 持久化进化树，Run F 12 候选 0 晋升）。两者的**门控主判据几乎相同**（delta>best 且 ci>0），真正不同的是**fitness 语义与候选生成方式**：Original 在当前 G 上做整段局部 patch（步进累积），Redesign 按 facet 轴切分生成、各轴独立参赛、靠 global_inherit 缝合。证据指向：**单链累积 > 多参考并行**（当前 n=71/k=3 下），但尚未受控对照验证。

---

## 1. Facet Tree 结构

### 1.1 Facet 轴（搜索方向）

`runf_lib/skill_evolver_math_f.py:2979` — `axes = args.facet_axes.split(",")`，默认 4 轴：
- **Option Comparison (OC)** — 选项对比决策
- **Theorem-Level Precision (TP)** — 定理精度（区分定理 vs 弱化 vs 过强）
- **Hypotheses (HY)** — 假设检验/域验证
- **Final Answer (freeze)** — 冻结轴，不参与变异（`freeze = args.freeze_facet`，L2980）

冻结轴 `freeze` 在 `branch_axes = [a for a in axes if a != freeze]`（L2982）中排除 → **3 个活跃分支**。

### 1.2 Skill 分解为 slots

`facet_decompose(init_skill)`（L2983）→ `title, root_slots`：把 S₀ 的 markdown 按二级标题（`##`）切成命名 slot。每个 slot 是一个可独立编辑的段落。facet_edit 算子只改目标轴对应的 slot，非目标轴靠 **Global Inherit**（§4）从 best_node 拉回。

### 1.3 Emergent Facet Library (EFL)

`runf_lib/facet_library.py` — 两级涌现分类法（设计 b，实现 b）：
- **Level 1**（`FacetLibrary.classify`，L317）：语义 LLM 分类器读失败 trace → ASSIGN 到已有 facet 或 EMERGE 新 facet。
- **Level 2**：actionable facet 喂 facet_tree expand target。
- 状态机（L35-37）：`candidate → stable → actionable`（L456 `promote_candidates`：failure_count≥k_min AND problems_seen≥p_min）。
- **运行时状态 (c)**：`--emergent_facets` 默认 OFF（facet_library.py:21）；Run F 未启用 EFL，用固定 4 轴。
- **验证状态 (d)**：EFL self-test PASS（facet_library.py:479），但**从未在真实进化 Run 中验证涌现出新 facet 并被采纳**。

---

## 2. 候选生成 — 逐算子状态

| 算子 | (a)设计 | (b)实现 | (c)运行时启用 | (d)验证有效 | 代码位置 | 0-采纳的结构原因 |
|---|---|---|---|---|---|---|
| **facet_edit** | ✅ | ✅ | ✅ Run F 唯一启用 | ❌ Run F 0 晋升 | `_run_facet_tree` L3171-3457 | 唯一被评估的算子；CI>0 在 n=71 下极难满足 |
| **expand** | ✅ 新增模块 | ✅ `find_uncovered_type_for_expand` L815 | ✅ v2_full；❌ Run F 精简模式 OFF | ❌ 本周期 0 采纳 | L4083 | delta≈−0.009~−0.03, ci≤−0.028；expand 显式跳过 Meta |
| **overlay** | ✅ 段拼接 | ✅ L3796 | ❌ Run F `--no-overlay` | ❌ 两次均 INVALID_NOOP(cand==comparator) | L3796 | 当 parent==comparator 时 no-op |
| **crossover** | ✅ 多父嫁接 | ✅ L3469 | ❌ Run F `--no-crossover` | ❌ 0 次（两版本都 0） | L3469 | **donor 需 val_ci>0**（L2581 注释）；n=71 下真效应~0.05 时 ~95% 候选 ci≤0 → archive 无合法 donor → 结构性封死 |
| **strengthen** | ✅ 加固段 | ✅ `_run_strengthen` L2821 | ❌ flag-gated `--strengthen` 默认 OFF | ❌ 从未在真实 Run 启用 | L2821 | expand 抢先（type_best_delta 饱和判定 L3044-3051） |
| **prune** | ✅ 模块删除 | ✅ **仅 E 版** `skill_evolver_math_e.py:3803` | ❌ Run F 基底（非 E）无此函数 | ❌ | E 版 L3803 | Run F 用 `code/math/skill_evolver_math_original.py`（非 E），无 prune |
| **merge_prune** | ✅ 段合并 | ✅ E 版 L3803 | ✅ v2_full (`--merge_prune`) | ❌ gen≥3 且 slots≥5 才试 | E 版 L3803 | 需历史信号（gen≥3） |
| **facet_emergence** | ✅ 涌现新轴 | ✅ L3092 | ✅ v2_full (`--facet_adaptive`) | ❌ | L3092 | 高频未覆盖类型→新 leaf，但新 leaf 仍需过 CI>0 |

**关键结论**：本周期**只有 facet_edit 产生被评估的候选**；expand/overlay/crossover 在 LiveMath 一次都没被采纳。crossover 被 donor `val_ci>0` 约束**结构性封死**（n=71 下 archive 几乎不可能出现 val_ci>0 节点，**两版本都如此**——这意味着 +6.92pp 的 Original 也不是靠 crossover）。

---

## 3. L/G 双路竞争 + 晋升门控

### 3.1 叶更新（局部，vs parent）

`_run_facet_tree` L3410-3422：
```python
leaf_ok = [(c, lr) for c, _, _, lr in survivors
           if lr["evaluation_status"] == COMPLETE
           and lr["delta"] > 0 and lr["ci_lower"] > 0      # ← 严门
           and lr["coverage"] >= 1.0]
if leaf_ok:
    promoted_node = max(leaf_ok, key=lambda p: p[1]["delta"])
    promoted = "PROMOTE"
else:
    promoted = f"KEEP-PARENT[{reasons}]"   # ← Run F 12/12 全落此分支
```

**门控**：叶晋升需 `delta > 0 AND ci_lower > 0 AND coverage >= 1.0`。`ci_lower` = `bootstrap_ci_lower`（tf_global_v2_math.py:806）——每题均值后 bootstrap 1000 次，取 2.5th percentile（95% 双侧 CI 下界）。

### 3.2 全局竞争（vs 锁定 G）

L3431-3457：
```python
_incumbent_locked_hash = md5(best_skill)   # 本轮开头锁定的 G
_cand_g = [c for c in survivors if _report_passes(greport) and greport["coverage"] >= 1.0]
if _cand_g:
    _gw, _gr = max(_cand_g, key=lambda p: p[1]["delta"])
    best_skill = _gw.skill   # TREE-BEST 单赢家
```

**TREE-BEST**：批内唯一全局提交，需 `_report_passes(greport)`（vs 锁定 G 的 delta>0 + ci>0）+ coverage≥1.0。

### 3.3 paired_rescore 语义切换

L3032-3036：`--paired_rescore` 开时，`best_val_delta` 重置为 0.0（paired 零假设 = cand≤parent，delta≤0），3 个晋升点改用 `eval_paired` 同批配对（L593），强制 bootstrap CI。**Run F 启用 paired_rescore**（run_f.py:197）。

### 3.4 为什么 12/12 全 KEEP-PARENT

n=71 / k=3 / 真效应~0.05 时，bootstrap CI 下界 ci>0 的通过率极低（统计分辨率不足）。Run F 从 LEAF2 出发，候选边际效应量 < 统计分辨率 → 全部 ci≤0 → 全 KEEP-PARENT。**这不是 bug**——是门控在正确执行，问题在样本分辨率和候选效应量。

---

## 4. Global Inherit

`_run_facet_tree` L3189-3190（注释）+ 实际逻辑在 facet_edit 候选组装处：
- **作用**：非目标轴 slots 从全局 `best_node` 继承，解 Run A 发现的叶隔离累积障碍（iter2 Hypotheses 改动被 iter6 OC 候选丢弃）。
- **为什么需要**：facet_edit 只改目标轴 slot，若无 inherit，非目标轴会退回 S₀（叶隔离）→ 已晋升的累积改动丢失。
- **paired parent**：inherit ON 时 paired parent = best_node（全局最佳）；OFF 时 = leaf（本轴叶）。L3377 `paired_parent_hash` 记录实际比较基准。
- **运行时**：Run F 启用（`--global_inherit`，run_f.py:197）。
- **验证 (d)**：**无独立消融证据**；启用后 Run F 仍 0 全局累积。不产生新内容，只防止轴隔离导致回退——**是缝合，不是增长**。

---

## 5. 持久化 Evolution Tree

`code/evolution_tree.py`（= `runf_lib/evolution_tree.py`）— 旁路记录器，**零侵入搜索逻辑**。

### 5.1 节点 schema（L91-126）
```python
node = {
  "node_id": "n00021_0c05cbd8a8",
  "skill_hash": md5(skill_text)[:10],   # L35
  "parent_id": <实际生成父本>,            # 主树关系
  "extra_parent_ids": [<Global Inherit / 多父>],
  "iteration": 2, "facet": "TP", "operator": "facet_edit",
  "evidence": {"delta_global":..., "delta_local":..., "val_ci":..., "ref_hash":...},
  "events": ["GENERATED", "EVALUATED", ...],  # L26
  "cumulative_calls": 10662,
}
```
- 文本按 `skill_hash` 去重存 `blobs/<hash>.md`，但**节点独立**（同文本不同血缘不丢历史）。
- 事件 append-only 到 `evolution_tree.jsonl`（L85-88）。原子写 `tmp+os.replace`（L42-46）。

### 5.2 运行模式（run_f.py CLI）
| 模式 | CLI | 实现 | 验证 |
|---|---|---|---|
| Fresh | `--fresh` | L90-100，自举 S₀ 根节点 | ✅ V1 |
| Fork | `--fork-from NODE_ID` | L81-89，用节点全文为起点，新 branch | ✅ V2（S₀ 不变） |
| Resume | `--resume-run RUN_ID` | 设计 (a)；run_f.py 无独立实现，降级为 Fork | ⚠️ **部分**（不恢复叶状态/Archive/随机状态） |
| Rollback | `--rollback-to NODE_ID` | evolution_tree.py:182，开新分支不覆盖历史 | ✅ V4/V5 |
| Unified Select | `run_f_select.py` | select71 重评 ≤6 候选，按平均 pass 选 best | ✅ V6（不用 test106） |

**验收**：V1–V7（`test_runF_acceptance.py`）mock 全 PASS（工程层）。**算法层无验收测试**。

### 5.3 Run F 实际树
44 节点（S₀ 根 + G 链 G₁/G₃/G₄ + LEAF1/LEAF2 + Run F 12 候选 n00033-n00044）。Run F 12 候选全 KEEP-PARENT，Best=Last Global=LEAF2（select71 mean_pass 0.3192）。

---

## 6. Original vs Redesign — 核心对比

### 6.1 机制差异（依据 `code/math/skill_evolver_math_original.py` vs `runf_lib/`）

| 维度 | Original (`skill_evolver_math.py`) | Redesign (`runf_lib/skill_evolver_math_f.py`) |
|---|---|---|
| **候选单元** | 整段 skill 的局部 patch（PATCH_TEMPLATE，锚定当前 skill 失败题，add/replace 小改）| 按 facet 轴 slot edit + expand + overlay + crossover |
| **参考基准** | **当前已提交 G**（步进 stepping-stone），每轮与 current 自身比 | **本轮开头锁定 G**（`_round_g`，L3069）+ leaf + S₀ 三参考 |
| **累积方式** | **单链**：新 G 取代旧 G，每次改动叠加 → 可读路径 G→G′→G″ | 每轴活跃叶 + archive，跨轮靠 global_inherit 缝合 → 周期间同步 |
| **晋升判据** | delta>best 且 ci>0（与 current G 比） | delta>0 且 ci>0（vs leaf / vs 锁定 G），coverage≥1.0 |
| **慢更新/重组** | ✅ 有（slow-update consolidate，在累积 G 上全局重组） | ❌ 无对等正例通道；merge_prune 仅 E 版 |
| **crossover** | 0 次（donor val_ci>0 封死） | 0 次（同因） |
| **结果** | Run E **+6.92pp**（test106，36 轮 ~25k calls）| G₄ **+0.94pp**；Run F 0 晋升 |

### 6.2 为什么 Original +6.92 而 Redesign G₄ +0.94

**核心假设 H（`process_evidence/issues/livemath_original_vs_redesign_20261209.md` §5）**：
> 单链逐步累积（当前 G 为参考、整段局部 patch）比 facet 轴并行 + 多参考(leaf/G/S₀) L/G 竞争 + global_inherit 缝合更可能产生正收益；后者在 n=71 下因多参考相互抵消而难以剪枝。

**机制解释**（证据：描述性，非因果）：
1. Original 每轮与**当前 G** 比，小步推进 → 累积多次"局部大于当前" → 36 轮内推到 +6.9pp。
2. Redesign 每候选同时与 leaf、锁定 G、S₀ 三方比 → n=71/k=3 下任一路过 ci>0 极难 → 49 候选 22 个 Δ>0 但 0 个 ci≥0 → "有正向点估计但每候选都不过它的锁定参考"。
3. Original **也没过 ci>0**（同样难），但它**每轮与当前 G 比**使小步累积成立；Redesign 的多参考并行让"局部大于当前"无法累积。

**状态**：(a) 假设 + (b) 描述性证据支持 + **(d) 未受控验证**（Arm-Orig-lite 对照从未运行，weekly_report §3）。

---

## 7. SkillOpt (数学基线, +7.23pp)

`code/math/tf_skill_optimizer_math.py` — 与 Evolver **同构但更简单**：

### 7.1 算法（L16-22 伪代码 → 真实代码）
```
S ← S₀
for iter t = 1..T:
  for each q in train: 采样 G 个 skill 变体 → B 生成答案 → em → delta = em - s0_em[q]
  组内好坏对比 → GROUP_ADVANTAGE_TEMPLATE 蒸馏经验 (L60, experience/templates.py)
  跨题合并 → 更新 experience_pool (L345, merge_experiences L219)
  S_new ← Rewriter(S_0, experience_pool) 合成全局 skill (L346, compose_global_skill)
  门控: val 上 delta(S_new) >= delta(S) 才接受 (L348: accepted = new_delta >= best_val_delta)
```

### 7.2 与 Evolver 的关键差异
| 维度 | SkillOpt | Evolver (Redesign) |
|---|---|---|
| 候选生成 | **整段 skill 直接重写**（Rewriter 读 S₀ + experience_pool） | facet 轴 slot edit |
| 接受门控 | `new_delta >= best_val_delta`（**贪心净提升，无 CI 要求**，L348）| `delta>0 AND ci_lower>0 AND coverage≥1.0`（严门） |
| 累积 | 全局重写，保留已接受 | 分轴叶 + inherit 缝合 |
| 经验 | 跨题群组蒸馏 + 合并（experience_pool）| facet 分类失败 + per-axis 诊断 |
| 成本 | ~1,481–1,725 calls / ~1.5h† | Run F 10,662 calls / 6.68h |

†SkillOpt 成本口径（2026-12-16）：可核对下限 1,481 = 训练 845（skillopt `summary.json` `token_summary._total.calls`）+ L2 eval 636（包内 `skillopt_L2_L3_test_results.json` `budget_final`）；1,725 为旧估计（ledger "~1,089 training" 不可核）。

**SkillOpt 更容易接受候选**（无 CI>0 要求）→ 在 n=71 下比 Evolver 的严门更容易积累改进 → 这可能是 SkillOpt +7.23 > Evolver +6.92 的直接原因之一。

---

## 8. 计算预算与成本

### 8.1 单候选成本
- 每候选 `71 题 × k=3 = 213 calls`（eval_paired 两批 = 2×213=426）。
- Run F v3：40,250 calls / 47 候选 ≈ **856 calls/候选**（4 轴×3 轮×K=4 + 诊断/参考/expand 无效开销）。
- SkillOpt：~1,481–1,725 calls / 20 步 ≈ **74–86 calls/步**（整段重写，无分轴开销；含 636 L2 eval，故训练部分 845 ≈ 42 calls/步）。

### 8.2 为什么 Redesign 更贵
多轴×多候选×多参考 = 每轴 213 calls，4 轴 = 852/轮，外加诊断（24 题）+ paired 参考重算 + expand/overlay 的无效开销。**大量预算花在 0 采纳的 expand/overlay/diag 上**——这是"算法成本远高于 SkillOpt、但性能无优势"的直接算术来源（`livemath_original_vs_redesign` §1.6）。

### 8.3 budget_guard
`runf_lib/budget_guard.py` — HTTP 请求计数 + 墙钟监控，`is_exhausted()` 在每轮前检查（L3072），达上限安全停止并标 `stop_reason="budget_exhausted"`，不伪装正常完成。

---

## 9. 已知缺陷（代码层）

| 缺陷 | 位置 | 影响 | 状态 |
|---|---|---|---|
| `select_exclude_train` 在 `--facet_tree` 下 | L4675 设置 `probe_items=val_items`，确实传入 `_run_facet_tree`（L4783）| **代码层面 flag 生效**；但周报称"被忽略"——实指 Run F 实际运行**未传该 flag**（run_f.py argv 无 `--select_exclude_train`），故 select 集始终 = train+val 71 题（含 18 训练题）| ⚠️ flag 可用但 Run F 未启用 |
| `probe_split` 同上 | L4658 | 同：flag 可用，Run F 未传 | ⚠️ |
| B7–B11 晋升语义 | helper 回归（test），**主循环 `_run_facet_tree` 未独立回归测试** | 晋升证据绑定参考可能错 | open/冻结 |
| Prune 缺失 | Run F 基底（非 E）无 `_run_merge_prune` | 无能力删除冗余/有害模块 | 🔴 设计 gap |
| 无算法层验收测试 | V1–V7 仅工程层 | 无法证明 L/G 竞争在极端场景正确 | 🟠 |

---

## 10. AIME 线（对照）

`code/aime/skill_evolver_aime_v2.py`（390KB，独立实现）+ `code/aime/tf_global_v2_aime.py`（39KB）— AIME 整数答案（0-999）专用，与 LiveMath 版**算法同构**，差异在：
- 评分：AIME 用整数 exact-match；LiveMath 用 MCQ `<answer>` 标签验证。
- AIME 是 facet_tree 的**移植源**（许多函数如 `eval_paired` 从 AIME 移植，tf_global_v2_math.py:595 注释）。
- AIME 历史：+0.100 (AIME24, CI>0 显著), AIME25 held-out +0.019, AIME26 held-out +0.026（per-seed CI 不跨零）。

---

## 附录：状态标注总表

| 机制 | (a)设计 | (b)实现 | (c)启用 | (d)验证有效 | 备注 |
|---|---|---|---|---|---|
| Facet Tree (facet_edit) | ✅ | ✅ | ✅ | ✅ Run B/E 显著 | 唯一产出可晋升候选 |
| L/G 双路竞争 | ✅ | ✅ | ✅ | ✅ 叶 vs 全局区分 | Run F 下全 KEEP |
| paired_rescore | ✅ | ✅ | ✅ Run F | ✅ 对消采样噪声 | |
| Global Inherit | ✅ | ✅ | ✅ Run F | ❌ 无消融 | 缝合非增长 |
| CI>0 门控 | ✅ | ✅ | ✅ | ✅ 正确执行 | n=71 下过严 → 0 晋升 |
| Evolution Tree | ✅ | ✅ | ✅ | ✅ V1-V7 工程层 | 算法层无验收 |
| Fork/Resume/Rollback | ✅ | ✅ Fork/Rollback | ✅ | ✅ Fork/Rollback；⚠️ Resume 部分 | |
| Unified Select | ✅ | ✅ | ✅ Run F | ✅ 1 次 | select71 |
| expand | ✅ | ✅ | v2_full | ❌ 0 采纳 | delta<0 |
| overlay | ✅ | ✅ | v2_full | ❌ 0 (noop) | cand==comparator |
| crossover | ✅ | ✅ | v2_full | ❌ 0 (donor封死) | val_ci>0 结构性不可能 |
| strengthen | ✅ | ✅ | ❌ OFF | ❌ 从未启用 | expand 抢先 |
| prune | ✅ | ✅ 仅 E版 | ❌ Run F 无 | ❌ | 设计 gap |
| facet_emergence | ✅ | ✅ | v2_full | ❌ | 需过 CI>0 |
| EFL (emergent facets) | ✅ | ✅ | ❌ OFF | ❌ self-test only | |
| select_exclude_train | ✅ | ✅ | ❌ Run F 未传 | ⚠️ | 防训练泄漏未启用 |

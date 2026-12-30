# EXPERIENCE_POOL_LINEAGE — 经验池与知识演化谱系（GLM-5.2 vs DeepSeek-V4-Flash，A0fix 两轮）

> 生成 2026-12-30 · 0 新 API · 数据源：`lineage_flash.json` / `lineage_glm.json`（`extract_lineage.py`）
> Flash：`outputs/flash_appsplus_c0_20261227/evolve/rounds.json` + `state/ledger_EVO.sqlite`（distill/merge/compose artifacts，kv round_1/round_2）
> GLM：`for_review/review_glm52_appsplus_complete_20261229/raw/evolver/stage5_a2_main_v1/A0fix/{rounds.json,journal.sqlite}`

---

## 1. 逐轮总表（两模型，A0fix 主运行）

### Flash（DeepSeek-V4-Flash，C0）

| 轮 | 父本 sha | 候选 sha | committed | accept | net (best) | 救回/回退 | 池条目 | skill chars | 训练题 | 蒸馏 ops (distinct) | gate 题 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | S0 `607686d2` | `979b1229` | `979b1229` | ✅ True | +36 (36) | 55 / 19 | 25 | 7981 | 70（父本失败 49） | 70 (53) | 337 |
| R2 | P `979b1229` | `63d00157` | `979b1229`（不变） | ❌ False | +17 (36) | 38 / 21 | 25 | 7981 | 70（父本失败 30） | 70 (64) | 337 |

- **R1 晋升 → P = 979b1229（7981 chars，14 节）**；**R2 拒绝** → committed 仍是 P。
- pooled entries：R1 25 条、R2 25 条（同名 25 条；**22 条正文被 merge 改写**，3 条原样）。
- R1 训练题 70（父本失败 49 题、有救回 38 题）；R2 训练题 70（父本失败 30 题、有救回 51 题）。
- Flash 的池条目命名 `[G0]..[G24]`（标题即 R1 蒸馏出来的 14 节 skill 标题来源）。

### GLM-5.2（A0fix 主运行，stage5_a2_main_v1）

| 轮 | 父本 sha | 候选 sha | committed | accept | net (best) | 救回/回退 | 池条目 | skill chars | 训练题 | 蒸馏 ops (distinct) | gate 题 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 | S0 `607686d2` | `dafd3d69` | `dafd3d69` | ✅ True | +16 (16) | 46 / 30 | 12 | 3555 | 70 | 70 (69) | 337 |
| R2 | P `dafd3d69` | `bec08f68` | `dafd3d69`（不变） | ❌ False | +5 (16) | 39 / 34 | 13 | 3555 | 70 | 70 (70) | 337 |

- R1 晋升 → P = dafd3d69 (= A0fix_final.md, 3555 B, 7 clauses)；R2 拒绝（候选 4522 chars）。
- **池变化（R2 相对 R1）：+3 条新增、−2 条删除、10 条保留（其中 9 条正文改写）**。
  - 新增：`Explicit Execution Interface and I/O Contract`、`Explicit Graph and Spatial Model Verification`、`Multi-Objective and State-Space Expansion Constraints`
  - 删除：`Explicit Byte-Level I/O Handling for Fast Parsing`、`Explicit Execution Interface Specification (Class vs. stdin/stdout)`
- 池容量 `pool_max`：Flash 24 → 实际 25（含 G0..G24）；GLM 24 → 实际 12→13。
- 额外扩展轮（GLM，同目录 stage5_a2_ext_v1）：R3 net +23 接受、R4 net +19 拒绝；Mini559 344 < P 347，未进正式。
- GLM AR1（周末，父本 P）：Gate337 236/337 net +29（救 54 / 退 25）晋升；Mini559 361 vs P 347 → AR1 **winner**，Test 1728（orig）/ 1768（C0）。

---

## 2. 池变化的逐条证据（Flash R1→R2 的 25 条）

- R1 池（25 条）：`Require a Complete, Runnable Program as the Deliverable`（G0）、`Mandate a Hand-Trace of Samples Before Coding`、
  `Specify the Exact Output Contract Verbatim`、`Derive and State the Invariant/Predicate Before Coding`、`Enforce a Complexity Budget Derived From Constraints`、
  `Enumerate Boundary, Degenerate, and Adversarial Cases`、`Warn Against Specific Tempting Wrong Formulas`、`Specify Robust Token-Stream Input Parsing`、
  `Separate Algorithmic Correctness From I/O Representation`、`Decompose the Validity Predicate Into Explicit Conjuncts`、`Enforce Integer-Only Arithmetic With Ceiling/Overflow Discipline`、
  `Distinguish "At Least" From "Exactly" and Other Quantifiers`、`Decompose Objective Into Baseline Plus Per-Item Delta`、`Disambiguate Coordinate Spaces and Index Domains`、
  `Specify Indexing and Bounds-Check Discipline for Nested Structures`、`Anchor the Contract With a Verbatim Signature and Return Type`、`Separate Feasibility Check From Construction Path`、
  `Verify Constructed Output Against Input Before Printing`、`Require a Correctness Argument, Not Plausibility`、`Enforce Output-Format Discipline With a Single Print`、
  `Cap Prose Reasoning and Prioritize Code Output`、`State Constraint Magnitudes to Force Closed-Form Solutions`、`Prefer Backward Reconstruction Over Forward Search`、
  `Explicitly Exclude the Trivial/Degenerate Solution`、`Resolve Ambiguities Explicitly Rather Than Deferring to the Sample`。
- R2 池：**同 25 个标题，0 增 0 删，22 条正文改写**（merge 在 R2 又编辑了一遍）。
- 蒸馏 ops：R1 70（distinct titles 53，重复标题如 `Require Hand-Tracing Samples Before Coding` ×7），R2 70（distinct 64）。
  → 蒸馏输出高度重复（70 题 → 53/64 个不同标题），说明单轮的"经验池新增"实际上是去重后的 25 条。

---

## 3. 代表性证据链（训练轨迹 → 蒸馏经验 → 经验池变化 → Skill 条款 → 最终解题行为）

### 3.1 Flash（P，R1）

1. **训练轨迹**（EVO ledger `EVO/1/{parent,rewrite,train,distill}`）：70 题（来自 S0 失败池 49 题），每题 1 parent + 4 rewrite ∈[t 0.7/0.8/0.9/0.7] + 4 train，
   38 题有"变体救回"（candidate_rescues）。例：qid 6881（parent_hard 0，软分 0.333，4 个变体全军救回 [0,1,2,3]）。
2. **蒸馏经验**（`1/distill/<qid>` artifact，70 ops）：格式 `[G#]. <Title>` + When to apply / What to do / Example / Why it works。
   最常见标题：`Require Hand-Tracing Samples Before Coding`（7）、`Require Complete, Runnable Code Output`（4）、`Mandatory Hand-Trace Before Coding`（3）。
3. **经验池变化**（`EVO/1/merge/-/-` 请求的 current_pool 为空 → 输出 25 条池，36579 chars）→ `rounds[0].pool_ops[0].legacy_text`。
4. **Skill 条款**（`EVO/1/compose/-/-`，parent.render() + pool → 14 节 7981 chars）：R1 池的 25 条标题中约 9 条在 P 的 14 个 section 标题找得到同义对应
   （如 `Require a Complete, Runnable Program as the Deliverable` → `Deliverable: One Complete, Runnable Program`；
   `Specify the Exact Output Contract Verbatim` → `Output Contract: Verbatim, Single Print` 等，见 `ablation_preflight.json` 的 `r1_pool_titles_with_section_in_P`）。
5. **最终解题行为**（Test2765 C0）：P 2266/2765 通过；stdin 2007/2474，class 233/260，fn 26/31；P−S0 +181。

### 3.2 GLM（P，R1 → AR1）

1. **训练轨迹**（journal `A0fix/1/{parent,rewrite,train,distill}`）：70 题，70 个 distill op（distinct 69）。
2. **池**：R1 pool 12 条（16319 chars）→ R2 pool 13 条（19097）→ R2 加入/删除 3/2 条 → 说明池是**动态**的（被拒轮也更新）。
3. **Skill**：P 3555 chars（7 clauses），AR1 5563 chars。AR1 的证据 24 题来自 P 的 R2 训练记录（hard 6/protect 6/rescue 12），
   与 Flash 同样的证据选择器（seed 42）。
4. **行为**：GLM C0 P 1723/2765（0.6231），AR1 1768（0.6394）；AR1 在 class-solution 上（harness_v2）27/260 vs P 3/260。

---

## 4. 晋升 / 被拒 / 池继承状态（Q12）

| 对象 | 状态 | 证据 |
|---|---|---|
| Flash R1 候选 979b1229 | **接受**（net 36 > best 0；committed = P） | `evolve/rounds.json[0].accepted = true` |
| Flash R2 候选 63d00157 | **拒绝**（net 17 ≤ best 36；committed 保持 P） | `rounds.json[1].accepted = false` |
| Flash R 候选 c8c7bf6d | Gate337 **晋升**（net 37 > P 36），**但 Mini559 471 ≤ P 474 → F=P**，R 为对照 | `freeze/FREEZE.json` decision |
| Flash 池在 R2 被拒后 | **仍更新**（25 条里 22 条改写），因为 `pool = stored['pool']` 与 accepted 无关 | `fc_engine.py:493` + lineage diff |
| GLM A0fix R1/R2 | R1 接受（net 16）、R2 拒绝（net 5）；池仍更新（+3/−2） | GLM rounds.json |
| GLM AR1 | Gate337 236/337 net 29（P net 16）→ 晋升；Mini559 361 > 347 → winner | `evolver_ar1_timeline.md` |
| GLM SkillOpt | 21 skill 版本，best = step 15 (ec52b415)；step 20 被拒 | `skillopt_timeline.md` |

**池继承规则（已核实代码）**：`fc_engine.py` 的 A0fix 轮末：`pool = stored['pool']`；`stage5_a2_run.py` 的 `_run_arm`：
`pool, best = row['pool'], row['best']`（不论 accepted）。→ **被拒候选不会成为父本 Skill，但它本轮合并的池会被下一轮继承。**

---

## 5. 池与父本 Skill 的关系（消融含义，详见 `APPS_POOL_ABLATION_PREFLIGHT.md`）

- P 由 `compose(parent=S0, pool=R1 pool)` 产生：**P 的正文里已包含 R1 池的知识**（约 9/25 的 R1 池标题能在 P 的 14 个 section 标题中找到同义匹配；同源同义，非逐字）。
  所以"历史经验池"在 R2 的父本 P 里以"技能条文"形式隐式存在。
- R2 的 rewrite 变体提示（280/280 条）都带有 R1 池 25 条；R2 的 merge 请求的 `## Current Experience Pool` 段有 25 条；R1 的为空。
- → 若要做"No-Pool"，R2 的 rewrite 不能复用（prompt 不同），但 parent-solve 可复用（prompt 不含池）。

# A0FIX_ALGORITHM_SPEC — A0fix 统一算法规范（面向数学线 B 的只读交付）

> **v1.1（2026-12-30 修订）**：依据真实实现审计补充「版本身份 / 历史版本差异 / 池作用位置 / 状态更新细则 / 13 项 B 交付清单（§10）」；
> 核心机制结论不变（A0fix = 同一算法家族 A0fix 的… 见 `ALGORITHM_MODULE_MATRIX.csv`、`HISTORICAL_VS_A0FIX_DIFF.md`）。
> **B 可直接使用 v1.1；无需等待消融完成。v1.1 中尚未验证的机制不包装为已证实创新。**
>
> 生成日期: 2026-12-30 ｜ 依据: Flash APPS-Plus C0 实际运行代码 (`outputs/flash_appsplus_c0_20261227/code/`) 与 GLM-5.2 周末 A0fix 运行 (`for_review/review_glm52_appsplus_complete_20261229/raw/evolver/stage5_a2_main_v1/A0fix/`)。
> 本文档**只读规范**，不启动任何请求。所有哈希为 2026-12-30 实测 sha256。数学线 B 若需复用，必须按 §7 的「核心机制（不可变）」与「任务接口（可适配）」重新接入，**不得重新实现同名但机制不同的算法**。

---

## 0. 一句话定义

**A0fix = 两轮「父本全量解答 → 4 变体改写 → 蒸馏经验 → Merge 经验池 → Compose 全局 Skill → Gate337 门控晋升」的上下文空间进化**：每轮用当前 committed Skill（父本）在 70 道 Train 失败池题上尝试改进，把改进蒸馏成经验条目、合并进经验池、再把「父本 + 经验池」重写成**完整 Skill 候选**，用 337 道 Gate 题相对 S0 的净胜负决定是否晋升（`net > best`，或 `net == best` 且更短）。

关键结论（供 B 直接引用）：
- **候选被拒绝后，经验池仍更新**（`pool = stored['pool']`，每轮末尾无条件执行；被拒轮次的 pool 会带入下一轮）。
- **下一轮训练读取的是「上轮 committed Skill 作为父本」+「无条件更新后的经验池」**；下一轮 Rewrite 的 prompt 里也带入该经验池。
- 经验池只在 **Merge / Compose / 次轮 Rewrite** 中被消费；**R1 的 parent / rewrite / train 完全没有经验池输入**（池为空），因此 R1 天然是一个「无经验池」轮。

---

## 1. 代码入口与调用链

| 层 | 文件（相对 `/data/zhuldz/lunwen`） | sha256 | 作用 |
|---|---|---|---|
| 驱动（调度/状态机） | `outputs/flash_appsplus_c0_20261227/code/fc_controller.py` | 见附录 | controller 推进 phase：s0 → evolve → ar → gate/mini → eval |
| Phase 入口 | `outputs/flash_appsplus_c0_20261227/code/fc_runner.py::phase_evolve` | 见附录 | 计算 round_qids（`training_order(fail_pool, 2, 70)`），调 `E.run_a0fix` |
| 进化引擎 | `outputs/flash_appsplus_c0_20261227/code/fc_engine.py::run_a0fix` | `9be31380…` | 两轮循环、ledger 幂等、并行 submit、gate 判定 |
| 引擎子函数 | 同文件 `distill_call` / `edit_call` / `gate_solve` / `Skill` / `legacy_env` / `_load_a0fix_module` | 同上 | 角色调用、截断重试、skill 哈希 |
| Prompt 模板（A0fix 版 distill） | `outputs/flash_appsplus_c0_20261227/code/stage5_a2_run.py`（`_a0fix_distill_user` / `A0FIX_DISTILL_TEMPLATE`） | `04a9cc9e…` | 蒸馏 user prompt 构造（供 `legacy_text` 模式） |
| Legacy 函数环境 | `scripts/stage5_run.py::legacy_functions`（**AST 抽取，不 import 原模块**） | `3a0b859e…` | 从 `tf_skill_optimizer_appsplus.py` 抽 `make_rewriter_user` / `REWRITER_SYSTEM` / `compose_global_skill` / `clean_skill_text` |
| 原始 legacy 源 | `rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py` | `25721084…` | `REWRITER_SYSTEM` (L248)、`make_rewriter_user` (L254)、`compose_global_skill` (L983, v2=False 分支)、`clean_skill_text` (L279) |
| 合并模板 | `experience/templates.py` | `c92e1ba3…` | `CROSS_PROBLEM_MERGE_TEMPLATE` (L122) |
| Skill 解析/哈希 | `scripts/stage5_knowledge_mock.py::Skill` / `stage5_run.py::parse_skill` | `552ae62f…` | `sha256 = sha256(json([(clause_id, text)...]))`；`parse_skill` 按 `^## ` 切分 |
| 求解/改写的 prompt 契约 | `outputs/flash_appsplus_c0_20261227/code/fc_contract.py` | `2fd6b3bb…` | `SOLVER_SYSTEM_TEMPLATE` / `SOLVER_USER_TEMPLATE` / `solver_system` / `solver_user` |
| 判题 | `outputs/flash_appsplus_c0_20261227/code/fc_contract.py::judge_c0` | 同上 | stdin 走 `stage5_os_sandbox.evaluate_isolated`；非 stdin 走 `harness_v2` |
| ledger（幂等） | `fc_engine.py::Engine.call` → `fc_ledger.py::Ledger` | — | 逻辑调用 key 唯一；`reserved`/`done` 行，回执可复用 |

调用链（R1→R2）：

```
fc_runner.phase_evolve
  └─ E.run_a0fix(eng, {1:70 qids, 2:70 qids}, gate_items(337, 带 s0_hard), train_items(785), s0_text)
       for rnd in 1..2:
         process(qid) [ThreadPoolExecutor, workers=8]:
           parent   : solve(parent.render(), item) -> judge_c0 -> hard/soft/reason/code
           for slot in 0..3:
             rewrite : make_rewriter_user(parent.render(), question, 'stdin/stdout', pool_text, hint) -> LLM -> clean_skill_text
             train   : solve(variant_skill, item) -> judge_c0
           distill  : distill_call(question, parent(full), variants[4], parent_sha) -> ops=[{'legacy_text': body}]
         merge      : CROSS_PROBLEM_MERGE_TEMPLATE.format(num_problems=#blocks, candidate_experiences=blocks, current_pool=pool, max_experiences=24)
         compose    : env2['compose_global_skill'](parent.render(), pool_text, v2=False)  -> Skill(txt) = candidate
         gate       : candidate.sha != parent.sha ? 337 题 solve(candidate) -> 相对 s0_hard 的 rescue/regress/net
         decision   : accepted = (net > best) or (net == best and len(candidate) < len(parent))
         committed  : accepted ? candidate : parent
         pool       : = stored['pool']   (无论 accepted 与否，均为本轮 merge 产物)
```

---

## 2. 数据流（每轮）

| 步骤 | 输入 | 输出 | 写到哪 |
|---|---|---|---|
| 题单 | `s0_train785/scores.json` 中 hard==0 的 785 池；`training_order(pool, 2, 70)` | `round_qids.json` `{fail_pool, round1[70], round2[70]}` | `evolve/round_qids.json` |
| parent | `parent.render()` + `question` | hard/soft/reason/code | ledger `EVO/<rnd>/parent/<qid>/-` |
| rewrite ×4 | parent.render + question + pool_to_prompt_text(pool) + hint | variant skill text | ledger `EVO/<rnd>/rewrite/<qid>/<slot>`（T=0.7/0.8/0.9/0.7, cap 4096） |
| train ×4 | variant skill + question | hard/pass/delta | ledger `EVO/<rnd>/train/<qid>/<slot>`（T=0, cap 16384） |
| distill | question[0:2500], parent summary, 4 rollout 摘要（按 delta 排序） | ops `[{'legacy_text': body}]` | ledger `EVO/<rnd>/distill/<qid>/-`（T=0.3, cap 2500，截断自动重试 cap×2 ≤8192，key 后缀 `#c2`）；artifact `EVO/<rnd>/distill/<qid>` |
| merge | 70 条 `legacy_text`（`\n\n---\n\n` 连接）+ `current_pool=pool` + max 24 | pool body（`<Experiences>` 内或全文 strip） | ledger `EVO/<rnd>/merge/-/-`（T=0.3, cap 8192，同截断重试）；artifact `EVO/<rnd>/merge` |
| compose | `parent.render()` + `pool_text`（merge body 拼接） | candidate 文本 → `Skill` | ledger `EVO/<rnd>/compose/-/-`（T=0.3, cap **4096**，注意 Flash 契约 `EDIT_CAPS['compose']=4096`；GLM 运行 `COMPOSE_CAP=8192`） |
| gate | candidate Skill × 337 题（每轮独立） | `gate: {qid: 0/1}` | ledger `EVO/<rnd>/gate/<qid>/-` |
| 决策 | `net = rescue - regress - uncertain`（相对 `gate_items[q]['s0_hard']`） | `accepted, best, committed, pool` | `ledger.kv_set('round_N', row)`、`evolve/round_N_{candidate,committed}.md`、`evolve/rounds.json` |

**状态推进（每轮末尾，关键）**：

```python
parent = Skill(stored['skill'])          # 上一轮 committed（未晋升则=父本）
pool   = stored['pool']                  # 上一轮 merge 产物（无论 accepted 与否）
pool_ops = stored['pool_ops']
best   = stored['best']                  # accepted 时 = net，否则保持
```
→ **被拒候选不晋升 Skill、不更新 `best`，但其经验池产物 `pool` 会被下一轮无条件继承**（Flash R2 的 pool 即 R2 的 merge 产物，R2 被拒后实验结束，故池停留在 R2 版本）。

---

## 3. 实际 Prompt 模板

全部模板文本以代码为准，下列为定位与关键字段（不复制长为数 KB 的全文以保持文档可读；B 直接读文件即可）：

| 角色 | system | user 构造 | 位置 |
|---|---|---|---|
| **solver**（parent/train/gate/mini/eval 通用） | `SOLVER_SYSTEM_TEMPLATE`：`"You are an expert Python programmer solving competitive-programming problems.\n\n{skill_section}## Task Format\n ... stdin/stdout ... class Solution / function signature ..."` | `SOLVER_USER_TEMPLATE`：`## Problem\n{question}\n\n## Instruction ... single ```python``` code block` | `fc_contract.py:76-108` |
| **rewrite** | `REWRITER_SYSTEM`（"You are an expert System Prompt Engineer optimizing a code-generation AI ..."） | `make_rewriter_user(s0, question, 'stdin/stdout', experiences, hint)`：`## DISTILLED EXPERIENCE (apply these where relevant)\n{pool}\n\n## INITIAL SYSTEM PROMPT (S_0)\n{s0}\n\n## TARGET TASK ... ## YOUR OUTPUT` | `tf_skill_optimizer_appsplus.py:248-276` |
| **distill** | `'You are an expert in prompt engineering for code generation.'` | `A0FIX_DISTILL_TEMPLATE.format(num_rollouts=4, problem=question[:2500], parent_summary='hard=.. pass=..; reason=..[:300]', rollout_summaries='### Rollout k (delta=.., pass=.., hard=..)\nfail_reason=..[:300]\n<program>..[:1200]</program>\n<system_prompt>..[:2200]</system_prompt>', num_experiences=3)` | `stage5_a2_run.py:466-560`（`_a0fix_distill_user`）；`fc_engine.py:516`（`distill_call`） |
| **merge** | `'You are managing a pool of prompt engineering best practices for code generation.'` | `CROSS_PROBLEM_MERGE_TEMPLATE.format(num_problems=70, candidate_experiences='\n\n---\n\n'.join(legacy_text), current_pool=pool, max_experiences=24)`；输出 `<Experiences>...</Experiences>` 块或全文 | `experience/templates.py:122`；`fc_engine.py:456-466` |
| **compose** | `REWRITER_SYSTEM`（`compose_global_skill(v2=False)` 内部调 `llm(REWRITER_SYSTEM, user, ...)`） | `"Rewrite the INITIAL system prompt into a stronger GLOBAL skill by incorporating the distilled experience.\nKeep it concise and concrete...\n\n## INITIAL SYSTEM PROMPT (S_0)\n{s0}\n\n## DISTILLED EXPERIENCE\n{experiences}\n\n## YOUR OUTPUT\n"` | `tf_skill_optimizer_appsplus.py:983-1016`（v2=False 分支） |
| **judge (C0)** | — | stdin: `stage5_os_sandbox.evaluate_isolated(code, test_code)` → `hard/soft/reason`；非 stdin：`harness_v2` | `fc_contract.py:121-145` |

> 注意：`compose` 的 `s0` 参数传的是 **`parent.render()`（当前父本）**，不是原始 S0；经验池在 compose prompt 里以 `## DISTILLED EXPERIENCE` 出现（GLM 运行同）。

---

## 4. 经验池状态（Lineage 语义）

- **pool 的表示**：`pool_ops = [{'legacy_text': body}]`，`pool = json.dumps(pool_ops)`；`pool_to_prompt_text(pool)` 会解析回文本（`stage5_a2_run.py:199`）。R1 开始时 `pool=''`。
- **每次 merge 都替换整个池**（无 append/删除 API）：新池 = LLM 在 `current_pool` 基础上对 70 条本轮候选做去重/合并/泛化后的结果（上限 24 条，但 Flash 实际产出 25 条，见 `EXPERIENCE_POOL_LINEAGE.md` §1）。
- **被拒轮次**：`accepted=False` 时 `committed=parent`（Skill 不变），但 `pool=stored['pool']` 仍更新 → **池 ≠ 仅由已晋升经验组成**。Flash R2 被拒后池含 R2 新增/改写条目。
- **下一轮**：`parent = 上轮 committed`（若上轮被拒则仍是更早的父本）；`pool = 上轮 pool` → 下一轮 rewrite prompt 的 `## DISTILLED EXPERIENCE` 直接用该池；merge 的 `current_pool` 也是该池；compose 的 `DISTILLED EXPERIENCE` 同样。
- **最终 P**：Flash R1 `accepted=True`（net 36）→ `committed=979b1229`（P），R2 `accepted=False`（net 17 < best 36）→ P 保持 R1 产物。**最终 P 来自第 1 轮**；R2 的 pool 未进入 P。

---

## 5. 候选合成与失败回退

| 环节 | 正常路径 | 失败/异常回退 |
|---|---|---|
| rewrite | `clean_skill_text(LLM content, parent.render())`（去 `<!-- -->` / ` thinking` 块，空则回退父本） | `rr['infra']` 或 content 非 str → variant skill = `pr`（父本文本）；仍跑 train 记录 `real=False` |
| distill | 取 `<Experiences>(.*?)</Experiences>` 或全文 strip → `[{'legacy_text': body}]`；`finish=='length'` 且 cap<8192 → 重发一次 `cap×2`（key `#c2`） | infra → `ops=[]`，`meta={'error':'infra'}`；若任一 variant hard is None → 该 qid 返回 stopped，整轮在 resume 时重做 |
| merge | `<Experiences>` 块或全文 strip | `mr['infra']` 或 content 非 str → **`body = pool`**（沿用旧池）；`finish=='length'` 同样 `#c2` 重试 |
| compose | `compose_global_skill(parent.render(), pool_text, v2=False)` → `Skill(txt)` | txt 非 str 或空 → `parent.render()`（即候选=父本；`candidate.sha == parent.sha` 时跳过 gate，`scores={}`，`accepted=False`） |
| gate | 337 题并行 solve，`gate_solve` 中 infra → `None` | `uncertain += 1`；`net = rescue - regress - uncertain`；`accepted = bool(scores) and (net > best or (net == best and len(candidate) < len(parent)))` |
| 跳过 gate | 候选 sha 与父本相同 → 不评 | `gate_executed=False`, `net=None` |

**GPU/进程级**：ledger 幂等（同 key 回执复用，不重复计费；resume 时 `res_in_progress` 重新发送）；每轮结束 `kv_set('round_N', row)`，已存在则跳过整轮；`stopping()` 时中断当前轮不写 row，`progress.json` 记录 `done/total`。

---

## 6. 晋升规则（唯一冻结判定）

```python
rescue    = #{q in 337 : s0_hard[q]==0 and candidate[q]==1}
regress   = #{q in 337 : s0_hard[q]==1 and candidate[q]==0}   # 排除 uncertain
uncertain = #{q in 337 : s0_hard[q]==1 and candidate[q] is None}  # infra 记入 net 扣分
net    = rescue - regress - uncertain
accepted = bool(scores) and (net > best or (net == best and len(candidate) < len(parent)))
best   = net if accepted else best
```
- `s0_hard` 是 **Flash 自己在 Gate337 上以 S0 解的 hard**（不是 GLM 的），来自 `phase_s0` 的 `s0_gate337`。
- 337 题 gate 集合与 Flash S0 评估的 gate 集一致；`true_regressions = regress`，`candidate_infra = sum(v is None)`。
- 同分时「更短」胜出（`len(candidate.render()) < len(parent.render())`）。

---

## 6b. 状态更新细则与历史版本对照（v1.1 补充）

### 6b.1 Skill 状态 与 Pool 状态 独立更新（已在历史代码中如此）

```
每轮（rnd）：
  C = candidate = Compose(parent, pool_new)   # 见 §6c
  net = rescue(C) − regress(C) − uncertain(C)          # vs S0 参照（gate 集，同判题器）
  accepted = (net > best) or (net == best and len(C) < len(parent))
  if accepted:  Skill = C; best = net
  else:         Skill = parent; best unchanged
  Pool = pool_new                 # ← 无条件（即使 accepted=False，pool 也被更新）
  parent = Skill                  # 下一轮父本
```
- `pool_new` = 本轮 Merge 的输出（70 条逐题 distill 汇总后合并）；`pool = stored['pool']` 无条件（Flash `fc_engine.py` 末尾；GLM `stage5_a2_run._run_arm` 的 `pool, best = row['pool'], row['best']`）。
- **被拒轮的经验是否进入下一轮**：是（下一轮 rewrite 的 `## DISTILLED EXPERIENCE` 用该池；下一轮 merge 的 `current_pool` 也用该池）。
- **被拒候选的技能**是否进入下一轮：否（Skill 保持上轮 committed）。
- Flash 证据：R1 accepted（net 36）→ P；R2 rejected（net 17 < best 36）但 R2 pool（25 条，22 条被改）存于 `rounds.json`/ledger；final F = P（R1）。
- **独立意义**：算法维护两个状态——「决定当前求解行为的 Skill 状态」与「保存学习经验的 Pool 状态」；Pool 的学习不因候选被拒而丢弃。
  **在没有独立消融（No-Historical-Pool）之前，不得宣称该机制改善性能**（见 `CORE_ABLATION_PREFLIGHT.md`）。

### 6b.2 历史版本要点（B 在引用 Pro 结果时必须知道）

- 历史 Pro（Dec iter3 `06ed548f`，80.50% = 2151/2672）与 Flash Arm1（`03c2cc8a`）来自同一个 `tf_skill_optimizer_appsplus.py` 算法家族，
  但 (a) compose **从固定 S0** 重写（不是当前父本）；(b) distill 证据是 legacy `GROUP_ADVANTAGE_TEMPLATE`（只管 skill 前 1500 字）；
  (c) merge cap 2000 / max 12；(d) routed gate（Flash Arm1/Pro 11-25）或 net gate（Pro Dec iter3）；(e) D5 判题。
- **A0fix 的两项关键变化**：compose 基准改为当前父本；distill 给全文本+代码+fail_reason；merge cap 8192；net gate 含 uncertain；
  compose 仍为全量重写（不是 patch）。
- 因此「Pro 80.50%」是 **A0fix 前身的证据**，不是最新 A0fix 在 Pro 上的复现。详见 `HISTORICAL_VS_A0FIX_DIFF.md`。
- **数学线 B 用 DeepSeek-V4-Pro 时**：若要与 Flash A0fix 严格对齐，使用本 spec §7.1 的核心机制 + §1–§6 的流程；不要用历史上的固定-S0 合成。

### 6c. Compose 的真实输入（v1.1 核实）

- 历史原版：`compose_global_skill(s0_train, experience_pool, v2=False)` → `C_t = Compose(S0, M_t)`（固定 S0）；
- **A0fix**：`compose_global_skill(parent.render(), pool_text, v2=False)` → `C_t = Compose(S_{t−1}, M_t)`（当前父本）；
- 已核实：Flash R1 compose prompt base = S0（`S0 + "\n\n"`），R2 base = P（`P + "\n\n"`）；GLM A0fix R1 base 是 S0 标题，R2 base 是 P 标题。
- `M_t = Merge(M_{t−1}, E_t)`：`M_0 = ''`（空）。R1 时 `current_pool=''`；R2 时 `current_pool = M_1`。

### 6d. 历史池的全部作用位置（Flash R1/R2 + GLM A0fix 已核实）

| 阶段 | 是否使用历史池 | 证据 |
|---|---|---|
| 训练题选择 | 否（题单 = Train 的 S0-hard-fail 池，`training_order(fail_pool, 2, 70)`，与池无关） | `round_qids.json` |
| 父本求解（parent） | 否（只注入父本 Skill 文本） | ledger `EVO/<r>/parent/*` 无 `[G#]` |
| 变体生成（rewrite） | **R1 否（0/280）；R2 是（280/280 含 R1 池 JSON 36,979 chars）** | ledger rewrite prompt |
| 变体求解（train） | 否（只用变体 Skill 文本） | ledger train prompt |
| 对照经验蒸馏（distill） | 否（输入 = parent + 4 变体摘要；不含池） | ledger distill prompt |
| 跨题 Merge（M3a） | 输入 `current_pool`：R1 空；R2 = R1 池（25 条） | merge prompt `## Current Experience Pool` |
| 跨轮 Merge（M3b） | 同上（R2 的 current_pool 来自 R1 pool） | 同上 |
| 全局 Compose（M4） | 是（`DISTILLED EXPERIENCE` = 本轮 merge 产物） | compose prompt |
| Gate 及候选选择 | 否（gate 只注入候选 Skill 文本） | ledger gate prompt 无 `[G#]` |

→ 能分别干预：`M3a`（跨题整合）只发生在 merge；`M3b`（跨轮历史）从 **R2 rewrite** 起才进入。R1 本身是「无历史池」轮。
故 **R1 的 +181（P−S0）不能归因于跨轮历史经验积累**；跨轮池的独立贡献尚无验证（见 `CORE_ABLATION_PREFLIGHT.md`）。
`No-Historical-Pool` 的最低合法干预位置 = **R2 rewrite 之前**（R2 的 70 条 parent 解答无池、可复用）。

### 6e. M3a 与 M3b 是否同一个 Merge

Flash/GLM 实现里 **同一 `merge` 调用**同时做两件事：(i) 把本轮 70 条逐题 distill 合并为 `pool_new`（跨题整合，M3a）；
(ii) 以 `current_pool = M_{t−1}` 作去重/参考（跨轮，M3b）。因此「跨题整合」与「跨轮历史」**不能靠一次 merge 调用分开**：
- 干预 M3a → 去掉/替换 merge（No-Aggregation：直接 compose 70 条 distill）；
- 干预 M3b → 保持 merge 但令 `current_pool=''`（No-Historical-Pool）；两者可分别实施（见 `CORE_ABLATION_PREFLIGHT.md` §2）。

### 6f. 三种「继承」的区分

1. **显式历史经验池继承**：`M_{t−1}` 进入 R2 rewrite prompt 与 merge 的 `current_pool`（已核实）。
2. **父本 Skill 隐式知识继承**：`S_{t−1}`（含前轮经验）进入 R2 的 parent/rewrite/train/compose 输入；P 的 14 个 section 中约 9 个与 R1 池标题同义对应
   （`EXPERIENCE_POOL_LINEAGE.md` §3）→ 即使显式池为空，父本仍携带前轮知识。
3. **被拒候选所产生执行经验的继承**：被拒轮次的经验（distill 文本）进入该轮 `pool_new` 并被下一轮继承（`pool` 无条件更新）；被拒**技能**不继承。

---

## 7. 核心机制 vs 允许适配（B 交付边界）

### 7.1 跨任务必须保持一致（不可改）——否则不再是 A0fix

1. 两轮结构（`max_rounds=2`）；每轮 70 题（从 Train 的 S0-hard-fail 池按固定顺序 `training_order(pool, 2, 70)` 取）。
2. 父本全量解答 → **4 个变体**（slot 0..3；温度 0.7/0.8/0.9/0.7；cap 4096）→ 各变体各自解答并判分。
3. distill 以「parent + 4 变体（按 delta 降序）的 fail_reason/code/system_prompt」为证据，输出 `<Experiences>`。
4. merge 将 70 条本轮蒸馏文本与 `current_pool` 合并；**每轮无条件替换 pool**；**被拒轮次的 pool 仍被下一轮继承**。
5. compose 以「parent.render() + 本轮 pool」生成完整候选 Skill（输出完整 skill 文本，非补丁）。
6. gate 相对 **S0 参考** 计算 `net = rescue - regress - uncertain`；晋升 `net > best` 或 `net == best and 更短`。
7. 每轮结束 `parent = committed`；`best` 仅 accepted 时更新；候选 sha == 父本时跳过 gate。
8. ledger 幂等 key 语义（`EVO/<rnd>/<role>/<qid>/<slot>`）与中断续跑（`kv round_N`）。

### 7.2 允许适配的任务接口

1. **求解器契约**：`SOLVER_SYSTEM_TEMPLATE`（skill 注入段 `## Skill\n{skill}`）、`SOLVER_USER_TEMPLATE`、答案抽取（```python``` 代码块）——数学线改为数学题面/答案格式即可，但 skill 注入位置与 skill 语义（system prompt 文本）保持。
2. **判题器**：APPS-Plus C0（stdin OS-jail / `harness_v2`）；数学线为数学判题（pass@k 二值 hard）；只需输出 `hard ∈ {0,1}` 与 `soft`/`reason`。
3. **模板文本**：distill 的 `A0FIX_DISTILL_TEMPLATE`、merge 的 `CROSS_PROBLEM_MERGE_TEMPLATE`、compose 的 `compose_global_skill(v2=False)` 用户文本可按领域改写措辞，但**证据字段（parent/变体/失败原因/pool）与 `<Experiences>` 解析规则不变**。
4. **预算/采样配置**：`EDIT_CAPS`（distill 2500 / merge 8192 / compose 4096 Flash vs 8192 GLM）、`SOLVER_MAX_TOKENS 16384`、`T`（solver 0, edit 0.3, rewrite 0.7/0.8/0.9/0.7）、`RPM/WORKERS`、`num_exp=3`、`max_experiences=24` 可任务内固定为不同常量——**但同一实验内必须冻结并记录**。
5. **数据与门控集**：Train 池、Gate 集（337）与 S0 参考按任务重算；`training_order` 的抽样顺序固定。
6. **gate 用的 S0 参考**：必须用同一模型/同一判题器在 gate 集上的 S0 结果（不能借用其他模型）。

### 7.3 已知易踩错（B 必读）

- **不要**把「被拒候选」当作「经验池不变」：`pool = stored['pool']` 无条件更新（见 §4）。
- **不要**把最终 P 当成 R2 产物：Flash P = R1 committed（R2 被拒）。
- **不要**把 R1 的 rewrite/train 当作「带池」：R1 池为空（无池轮）；R2 的 rewrite 才含池（280/280）。
- **不要**把 compose 的输入当原始 S0：传的是 `parent.render()`。
- **不要**用 `raw file sha256` 判断 P 身份：P 的冻结身份是 `parse_skill` clause digest `979b1229…`（`fc_analyze.identity_check` 对比 raw bytes 会显示 MISMATCH，属显示口径问题，见 `APPSPLUS_FINAL_RESEARCH_SUMMARY.md` §2）。
- **不要**把 `uncertain`(infra) 当通过或当失败：`net` 中按扣分处理，`candidate_infra` 单独计数。

---

## 8. 版本哈希（2026-12-30 实测）

| 文件 | sha256 |
|---|---|
| `outputs/flash_appsplus_c0_20261227/code/fc_engine.py` | `9be31380283200b49e2dd90ee473254116d557b1b625825d29ff98083c3bf490` |
| `outputs/flash_appsplus_c0_20261227/code/fc_contract.py` | `2fd6b3bb9fff66368e9a93b011faa931a44b33aac68f9a0de42b150b626c4d16` |
| `outputs/flash_appsplus_c0_20261227/code/stage5_a2_run.py` | `04a9cc9e97a84d64b576856af6d4b0317532af5b54034cc97b520c234a8c8e27` |
| `outputs/flash_appsplus_c0_20261227/code/stage5_run.py` | `3a0b859e6420e59be0bde2b4245aa0effba9222538d0e79afe39742752d52759` |
| `rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py` | `25721084e1fcc5e2772e457f3edc9c42885559f2732bc46e06916c4d5cbce120` |
| `experience/templates.py` | `c92e1ba343fb6faf772f8890964c53d625ffc5b9d349328d6a6495a72f47c3ff` |
| `scripts/stage5_knowledge_mock.py` | `552ae62f5320968ea236ab2dc8b2f03974539e4969e88f87b0e8b290a6e0e930` |
| `outputs/flash_appsplus_c0_20261227/code/stage5_os_sandbox.py` | `51f6ed01173661292612ffaf2c00c8fb137c9637fc2659b1b6db23be934c5c3e` |

冻结臂 / 候选哈希（P 为 clause digest；文件字节 sha 见 `FREEZE.json`）：

| 对象 | 身份 sha256 | 字节 sha256 | 长度 |
|---|---|---|---|
| S (=S0) | `40c8886cc6889c009f1dcfb0f163b497659bf1ce50a79debbbc7a917d671f4d2` | 同 | 1797 |
| K (SkillOpt) | `a4f8518ca49e6d0df6d6db6320924d448ff416515d3dca41e06a82aa8ef79bea` | 同 | 2986 |
| P (A0fix R1) | `979b1229e4424cfa5bdf2b8a70232821a63015f9c34a08911cdc0625c28a5b08` | `3fd67b5d…` | 7981 |
| R (AR1) | `c8c7bf6d1678726834e24cdbffe3469d7473610f97387b919b01982c2a86920c` | 同 | 15827 |
| R2 candidate (被拒) | `63d00157ad52d6d855731d9568e2a516e116a34a0e266610ac76da002fe1f1f4` | `94dda4b0…` | 8502 |
| R1 candidate = P | `979b1229…` | `3fd67b5d…` | 7981 |

实验入口 / 状态：
- 运行目录 `outputs/flash_appsplus_c0_20261227/`；`state/state.json`（phase=analyze, finished）；`state/ledger_EVO.sqlite`（2078 回执）；`evolve/rounds.json`、`evolve/round_{1,2}_{candidate,committed}.md`、`evolve/round_qids.json`、`evolve/s0_train785/`、`evolve/s0_gate337/`。
- GLM 对照：`for_review/review_glm52_appsplus_complete_20261229/raw/evolver/stage5_a2_main_v1/A0fix/{rounds.json,journal.sqlite}`（R1 accepted net 16, pool 12→R2 13, R2 rejected net 5）。

---

## 9. 可复用模块清单（B 可直接 import / 读取）

| 模块 | 复用方式 | 备注 |
|---|---|---|
| `fc_contract.py` | 复制求解器契约模板与 `judge_c0` 接口 | 数学线替换 `judge_c0` 为数学判题 |
| `fc_engine.py::run_a0fix` | 参考实现（两轮/幂等/并发/截断重试） | 依赖 `fc_flash`/`fc_ledger`/`fc_stopflag`；数学线可换 transport |
| `stage5_run.py::legacy_functions` | AST 抽取 legacy 函数（免 import 副作用） | 数学线若改 legacy 源需保持抽取集合一致 |
| `stage5_a2_run.py::_a0fix_distill_user` | 蒸馏 prompt 构造器 | 与 GLM/Flash 完全同模板 |
| `stage5_knowledge_mock.py::Skill` / `parse_skill` | Skill 解析与 clause 级 sha | `sha256` 口径必须与冻结臂一致 |
| `fc_ledger.py` | 逻辑调用幂等 ledger + 回执 | 建议直接用（或等价 SQLite 语义） |
| `stats_transitions.py` / `stats_flash_c0.py`（本目录） | 逐题状态/配对统计 | 数学线可套用同口径的 S0/P/R 三状态分解 |

---

*只读交付；如需与数学线 B 对齐「core 机制冻结 + 接口适配」边界，以 §7.1/§7.2 为准。本文件不改变任何冻结实验产物，不发起任何模型请求。*


---

## 10. 面向数学线 B 的 13 项交付清单（v1.1 新增；逐条对应实际实现）

| # | 项目 | 是否一致（A0fix 核心） | 实际实现位置（代码/证据） | B 的适配点 |
|---|---|---|---|---|
| 1 | 实际代码入口与版本身份 | 核心 | `fc_engine.py::run_a0fix`（Flash）；`scripts/stage5_a2_run.py` a0fix 分支（GLM）；历史 `tf_skill_optimizer_appsplus.py`（Pro/Flash Arm1）；§8 哈希 | 数学线换求解器/判题器；保留入口调用链 |
| 2 | 父本求解及执行反馈 | 核心 | `solve_payload` / `one_solve`；`C.judge_c0` → hard/soft/reason | 换判题 → 数学答案判定；反馈结构保留 |
| 3 | 多变体生成机制 | 核心 | `make_rewriter_user(parent.render(), q, 'stdin/stdout', pool_text, hint)`；T 0.7/0.8/0.9/0.7；cap 4096；4 变体 | hint 文本可改；槽位数=4 建议同 |
| 4 | 变体求解及组内对照 | 核心 | `one_solve` train ×4；delta = soft − 0；排序 | 数学评分可二值/连续，必须给出 hard 与 soft |
| 5 | 对照经验蒸馏 | 核心 | `A0FIX_DISTILL_TEMPLATE` + `_a0fix_distill_user`：parent 摘要 + 4 rollout（delta 排序）+ 代码 + fail_reason | 保留「对照」结构（高分 vs 低分）；题面可换 |
| 6 | 跨题经验整合 | 核心 | merge：`CROSS_PROBLEM_MERGE_TEMPLATE`，`num_problems=70`，`current_pool`，`max_experiences=24`，cap 8192 | 模板可改措辞；`<Experiences>` 解析保留 |
| 7 | 跨轮历史经验池更新 | 核心 | `pool = stored['pool']` 无条件；`M_t = Merge(M_{t−1}, E_t)` | 同 |
| 8 | 历史池参与探索的方式 | 核心 | R2 rewrite prompt 的 `## DISTILLED EXPERIENCE`（25 条 JSON）；R1 无池 | 同（显式池文本） |
| 9 | 全局技能合成 | 核心 | `compose_global_skill(parent.render(), pool_text, v2=False)`（`REWRITER_SYSTEM`） | 输出完整 skill 文本（非 patch） |
| 10 | Skill 与 Pool 的独立状态更新 | 核心 | 见 §6b.1（accepted 才换 Skill；Pool 每轮都更新） | 同 |
| 11 | 候选拒绝及后续继承 | 核心 | 拒绝：Skill=parent、best 不变；Pool=pool_new；被拒轮经验进池 | 同 |
| 12 | 晋升、回退与最终返回逻辑 | 核心 | `net = rescue − regress − uncertain`；`net > best` 或同分更短；`F` 由 selection 规则（Flash F=P；GLM F=AR1） | 候选选择语义保留；最终返回 = 最后 committed（或 AR 胜出时的 R） |
| 13 | 可直接复用的函数和 Prompt 模板 | 可复用 | `A0FIX_DISTILL_TEMPLATE`、`_a0fix_distill_user`、`CROSS_PROBLEM_MERGE_TEMPLATE`、`compose_global_skill`、`make_rewriter_user`、`REWRITER_SYSTEM`、`parse_skill/Skill`、`fc_ledger` | 复制函数即可；不要改写语义 |

**必须一致（核心）**：经验演化数据流（§2）| 模块输入输出关系（§2/§6c）| 知识继承逻辑（§6d/§6f）| Skill/Pool 状态更新（§6b.1）| 候选生成与选择语义（§6）。
**允许适配**：题型 | 答案/执行反馈 | 判题器 | 提示词中的任务接口 | 模型配置 | 训练规模与资源预算（§7.2）。

**不要求 B 等消融完成**；**不得**提前把未验证机制（如 Pool 的独立贡献、局部更新）包装成已证实创新。

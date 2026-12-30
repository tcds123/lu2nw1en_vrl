# HISTORICAL_VS_A0FIX_DIFF — 历史代码算法 vs 最新 A0fix 的实际源码与行为差异

> 2026-12-30 ｜ 依据：实际运行的源码、调用日志、journal、rounds.json（0 API）。
> 对照对象：`tf_skill_optimizer_appsplus.py`（历史 Pro/Flash 运行；11 月与 12 月两版本）←→ `scripts/stage5_a2_run.py` A0fix 分支
> （GLM A0fix）←→ `outputs/flash_appsplus_c0_20261227/code/fc_engine.py::run_a0fix`（Flash A0fix）。
> 相关：`ALGORITHM_MODULE_MATRIX.csv`、`APPSPLUS_ALGORITHM_LINEAGE_AUDIT.md`、`A0FIX_ALGORITHM_SPEC.md`。

## 0. 结论

- **同一算法家族（M1–M5 全部存在）**：历史代码（`tf_skill_optimizer_appsplus.py`）已经具备「多变体 rollout → 组内对照蒸馏 →
  跨题 Merge → 全局重写 → 门控」的完整流程（`for_review/ALGORITHM_APPSPLUS.md` §0 亦如此描述）。**A0fix 没有新增或删除模块**。
- A0fix 相对历史代码的差异可分为 7 类，其中：
  - **2（调用/解析/状态处理修复）**：蒸馏证据字段的截断修复（全文本+代码+fail_reason）、截断重试、pool 无条件更新；
  - **3（经验蒸馏策略）**：A0fix 模板把 `A0FIX_DISTILL_TEMPLATE` 的 4 段证据（parent summary、4 rollouts 按 delta 排序、
    `<program>`、`<system_prompt>`）全量写入，而 legacy v2=False 只给 `skill[:1500]`；
  - **4（经验整合策略）**：Merge 用 CROSS 模板、cap 8192（历史 2000）、`max_experiences=24`（历史 12）；
  - **5（Skill 知识继承）**：A0fix 的 compose 基准是**当前父本**（`parent.render()`），历史是**固定 S0**；
  - **6（候选选择策略）**：A0fix 用 `net = rescue − regress − uncertain` 的净收益（历史 routed 用 `delta ≥ best`，无回归项；
    Pro Dec 的 net_gate 已用 net 门控）；同分时更短（历史 routed 无 tie 规则，net_gate 是同分更短）；
  - **7（核心算法结构）**：**无**。
  - **1（工程修复）**：Flash 侧 ledger 幂等、并发、截断重试、失败回退（`body=pool`、`parent.render()`）、`fc_phase_check` 断点续跑等；
    GLM 侧 stage5_a2_run 的 `a0fix` merge 分支 cap 8192 等。
- **缺点/代价**：A0fix 的 merge 没有 `pool_max` 截断（GLM R2 池 13 条 > 12；Flash R1/R2 均为 25 条 > 24）；这是已知、曾记录的。

---

## 1. 实际代码 diff（逐点，带文件/行号）

### 1.1 蒸馏（M2）

| 项 | 历史 legacy (`tf_skill_optimizer_appsplus.py`) | A0fix (`stage5_a2_run.py` / `fc_engine.py`) |
|---|---|---|
| 模板 | `GROUP_ADVANTAGE_TEMPLATE`（v2=False） | `A0FIX_DISTILL_TEMPLATE`（stage5_a2_run.py:466） |
| 变体摘要 | 仅 `skill[:1500]`，按 delta 排序（L892-955） | `### Rollout k (delta=.., pass=.., hard=..)\nfail_reason=..[:300]\n<program>..[:1200]</program>\n<system_prompt>..[:2200]</system_prompt>`（stage5_a2_run.py:558-572） |
| parent 信息 | 无（v2=False 无 parent 段） | `Parent (current system prompt) on this problem: hard=.. pass=..; reason=..[:300]` |
| 题面长度 | `problem[:2000]` | `problem[:2500]` |
| 输出解析 | `extract_experiences`：`<Experiences>…</Experiences>` 或全文 | 同（`mm = re.search(r'<Experiences>(.*?)</Experiences>', txt, re.S)`） |
| cap | `max_tokens=1500` | 2500，`finish=='length'` 时重发一次 min(2×cap, 8192)（config `EDIT_CAPS['distill']=2500`） |
| 截断重试 | 无 | 有（`#c2` key） |

**行为差异**：A0fix 的蒸馏能看到 4 个变体的**代码与失败原因**，历史只看到 skill 文本前 1500 字符 → 蒸馏出的经验更贴近执行证据。
证据计数：历史 A0 `experience_iter*.md` 与 Flash/Arm1 的 `experience_iter*.md` 均为 1 次 distill/题；A0fix 同样 1 次/题，但 prompt 长度
约 15–18K chars vs 历史 ~13K（同一量级）。

### 1.2 Merge（M3a / M3b）

| 项 | 历史 legacy | A0fix（stage5_a2_run `--merge a0fix`；Flash 同模板） |
|---|---|---|
| 模板 | `CROSS_PROBLEM_MERGE_TEMPLATE`（v2=False，L961-981） | 同 `CROSS_PROBLEM_MERGE_TEMPLATE`（templates.py:122） |
| cap | `max_tokens=2000` | `MERGE_CAP=8192`（`EDIT_CAPS['merge']=8192`） |
| `max_experiences` | `--max_pool 12` | `max_experiences=24`（config `pool_max=24`），**但实际输出未截断**（`pool_ops` 不分片） |
| current_pool | `current_pool` 参数（字符串） | `current_pool=pool`（**旧池的 JSON 字符串** `[{"legacy_text": ...}]`，被直接嵌入 prompt 的 `## Current Experience Pool`） |
| 截断重试 | 无 | 有（`#c2`） |
| 失败回退 | `except: return current_pool` | `if mr.get('infra'): body = pool`（沿用旧池） |

**行为差异**：①A0fix 给了 4 倍的输出 cap，池条目不再因 length 截断；②`current_pool` 在 A0fix 里是 JSON 字符串而历史
`current_pool` 直接是文本（`stage5_run`/legacy 传 `experience_pool` 文本）→ 对 LLM 而言都是文本，差异只是外层 JSON 包装。
③历史 max=12、A0fix 名义 24，但 A0fix 实际未截断（GLM 12→13，Flash 25）。

### 1.3 Compose（M4）

| 项 | 历史 legacy | GLM A0（stage5_formal_run_v3 A0） | A0fix（GLM stage5_a2_run / Flash fc_engine） |
|---|---|---|---|
| 基准 | `compose_global_skill(s0_train, experience_pool, v2=False)` → 固定 S0 | `compose_global_skill(parent.render(), next_pool, v2=False)` → 当前父本 | `compose_global_skill(parent.render(), pool_text, v2=False)` → **当前父本** |
| 函数 | `tf_skill_optimizer_appsplus.py:983-1016` | 同函数 | 同函数（`stage5_run.legacy_functions` AST 抽取） |
| 系统提示 | `REWRITER_SYSTEM` | 同 | 同 |
| 用户提示 | `Rewrite the INITIAL system prompt into a stronger GLOBAL skill… ## INITIAL SYSTEM PROMPT (S_0)\n{s0}\n\n## DISTILLED EXPERIENCE\n{experiences}` | 同 | 同（`{s0}` 位置填父本） |
| 输出 | 全文 skill | 同 | 同（`clean_skill_text`） |
| cap | `max_tokens=4096` | 同 | GLM: `COMPOSE_CAP=8192`；Flash: `EDIT_CAPS['compose']=4096` |

**行为差异**：历史 compose 在每轮都**丢弃当前 skill、从 S0 重写**（包括被接受的迭代）；A0fix 以**当前 committed 父本**为基准，
因此多轮时被接受的改动会累积。Flash R1 compose 的基准是 S0（已验证：R1 compose prompt 中 base == S0+`\n\n`），R2 是 P（已验证 base == P+`\n\n`）；
GLM A0fix R1 base 是 S0 title，R2 base 是 P title。

> 注意：`stage5_formal_run_v3.py` 的 A0 分支已把 `parent.render()` 传入 `compose_global_skill`（L372 附近），所以「当前父本合成」
> 在 GLM A0（12-24 Stage5）**已经出现**；它是相对历史 legacy（固定 S0）的差异，但不是 A0fix 独有。

### 1.4 状态更新（Skill 与 Pool 是否独立）

| 项 | 历史 legacy | GLM A0 v3 | GLM A0fix / Flash A0fix |
|---|---|---|---|
| 接受 → `best_S = S_new` | 是 | 是 | 是 |
| 拒绝 → `best_S` 不变 | 是 | 是 | 是 |
| `experience_pool` 更新 | 每轮 `experience_pool = merge_experiences(...)`，**无条件**（L2029） | `experience_pool = next_pool`，无条件（`_one_round` 返回，`_run_arm` 赋值） | 同（`pool = stored['pool']`；`pool, best = row['pool'], row['best']`） |
| 被拒轮的经验是否进入下一轮 | **是**（池带入下一轮） | 是 | 是（Flash R2 280/280 rewrite 含 R1 池） |
| 下一轮父本 | `s0_train`（固定 S0） | `parent.render()`（= committed） | `parent.render()`（committed） |
| resume 时 pool 恢复 | ⚠️ Pro Dec 的 `_load_resume_state` 未把 pool 恢复（iter3 池=0）：历史缺陷 | — | Flash：`stored` 从 `ledger.kv_get('round_N')` 恢复，含 pool |

**结论**：**Skill 状态与 Pool 状态从一开始（legacy）就是独立更新**：`best_S/committed` 只在 accepted 时换，`experience_pool` 每轮都换成 merge 结果。
A0fix 没有改变这条规则，只是把它在 Flash 端显式化（`pool = stored['pool']`）并修复了 resume 时的池恢复（Flash）；历史 Pro Dec 的
resume 缺陷恰好反证「池未被正确继承」是工程问题而非算法设计。

### 1.5 门控与晋升（M5）

| 项 | 历史 legacy（routed 路径） | 历史 legacy（`--net_gate 1`，Pro Dec） | A0fix（GLM / Flash） |
|---|---|---|---|
| 候选评价 | `eval_on_routed`：只对 S0-fail 题调候选（S0-pass 题复用 S0 cache） | `eval_net`：全 val 调候选；infra 计 regress | 337 gate（C0 判题）：`s0_hard` 参照；infra → None（uncertain） |
| 净额 | `delta = rescue / n`（纯 rescue） | `net = rescue − regression`（infra 保守计） | `net = rescue − regress − uncertain` |
| 接受 | `new_delta >= best_delta` | `net > best or (net == best and len(new) < len(best))` | `net > best or (net == best and len(candidate) < len(parent))` |
| 初始 best | `0.0` | `0` | `0` |
| 回归可观测 | ❌ 结构性不可见 | ✅ | ✅ |

**行为差异**：routed 门控下「回归不可见」，候选只要多救回就会被接受（历史 Flash Arm1 与 Pro 11-25 都是这样）；`--net_gate 1` 与 A0fix 的规则一致
（同分更短）。GLM A0 用 v3 的 net 门控（`rescue−regress−uncertain`），与 A0fix 相同。所以「门控」不是 A0fix 的新增；**A0fix 只是把 nem gate 与
un-certain 扣分统一到了 C0 判题**。

### 1.6 其它工程差异（不影响算法）

- Flash A0fix 的并行/幂等/ledger（`fc_ledger.py`），断点续跑（`fc_phase_check.py`），`resume` 严格按预期 qid 集判定——这些属于工程。
- Flash 的 compose cap 4096（比 GLM A0fix 的 8192 小）——同一算法但配置差（Flash R1/R2 candidate 7981/8502 chars 均在 4096 tokens 预算内）。
- A0fix 的 `A0FIX_DISTILL_TEMPLATE` 仍保留「Generalization Check」（要求拒绝过拟合的题解式技能）——历史 legacy 模板 `GROUP_ADVANTAGE_TEMPLATE`
  没有显式该节（v2=False）。这是**蒸馏策略**差异（第 3 类）。

## 2. 七类归因汇总（§3.4 要求）

| 类别 | 具体变化 | 历史 Pro/Flash 是否有 |
|---|---|---|
| 1 工程修复 | ledger 幂等、并发、断点续跑、截断 `#c2` 重试、失败回退 `body=pool`/`parent.render()`、`fc_phase_check` | GLM 无（`stage5_a2_run` 有 truncation retry）；Flash 有 |
| 2 调用/解析/状态处理修复 | distill 证据字段（fail_reason / 代码 / 全文） | 历史无（legacy 模板只在 v2 里加 fail_reason 且未启用） |
| 3 经验蒸馏策略 | `A0FIX_DISTILL_TEMPLATE`（含 Generalization Check + 4 段证据）、`num_exp=3`、prompt 长度上限 2500/2200 | 历史：`GROUP_ADVANTAGE_TEMPLATE` v2=False（1500 字符 skill 摘要） |
| 4 经验整合策略 | merge cap 8192、`max_experiences=24`、`current_pool` 传 JSON 串、不截断 | 历史：cap 2000、max 12 |
| 5 Skill 知识继承 | compose 基准 = 当前父本 `parent.render()`；Flash R1 S0 → R2 P | 历史：固定 S0（Pro/Flash 都如此） |
| 6 候选选择策略 | net 门控 `net = rescue − regress − uncertain`，同分更短；C0 判题 | 历史 routed：无回归项、`>=`；Pro Dec net_gate：相同规则；GLM A0 v3：相同规则 |
| 7 核心算法结构 | 无变化：M1–M5 全部相同 | — |

## 3. 对「能否作为统一算法证据」的含义

- 历史 Pro / Flash Arm1 是 **A0fix 的同一算法家族**，但 **M2（蒸馏证据）、M3a（merge cap/条目）、M4（合成基准）** 三处是
  Level 2 差异，且正式评测是 D5 判题（与 C0 不可同表）。→ 论文主表若把它们列进「最终统一算法」列，必须标注「历史版本（无 A0fix 三项改进，D5 判题）」，
  不能当作 A0fix 在 Pro/Flash 上的直接复现。
- 若要把 Pro 作为「最终统一算法」的 4 模型证据之一 → 需要**用最新 A0fix 在 Pro 上重跑**（成本见 `CORE_ABLATION_PREFLIGHT.md` 的「Pro 重跑」估算）或
  接受并在论文中显式披露 Level 2 差异。
- GLM A0 → A0fix 的差异（蒸馏/merge/合成基准）已经经过同一模型上 Mini559 的配对：A0 → A0fix 提升（Mini559 A0 329 vs A0fix 347）；
  但这是**组合差异**（不是单模块），不能归因到其中某一项。

# ALGORITHM — APPS-Plus 代码生成研究线（实际实现，基于源码）

> 来源代码：`code/appsplus/tf_skill_optimizer_appsplus.py`（2529 行，主线）、`code/appsplus/custom_reward.py`（1114 行）、`code/appsplus/appsplus_eval_v2.py`、`code/math/skill_evolver_math_original.py`（Original Evolver，329KB）、`code/experience/`、`code/appsplus/validate_routing_appsplus.py`、`code/model_backend/rescue_regression_guard.py`。
> 状态标注：**[D]**=设计/spec  **[I]**=已实现于代码  **[R]**=真实 run 中启用  **[V]**=实验验证有效。未标 [R] 的 [I] 机制在真实 run 中未启用，**不计入算法贡献**。

---

## 0. 两条进化器，一个研究线

APPS-Plus 代码题（stdin/stdout + 函数签名题，test≈2765）上实际跑过两种进化器，产出不同结果：

| 进化器 | 代码文件 | 候选生成 | 历史结果 |
|---|---|---|---|
| **SkillOpt-style Evolver（"Training-Free GRPO"）** | `tf_skill_optimizer_appsplus.py` | 整段 skill 重写（Rewriter），群组蒸馏经验 | Flash +2.68pp(p=8e-4) [V]、Pro Evolver≈S₀>SkillOpt [V]、GLM routed +4.67 [V] |
| **Original Facet-Tree Evolver** | `skill_evolver_math_original.py` | 分 facet 轴 patch + 慢更新 consolidate | APPS-Plus 上**未作为主线运行**（该文件主体服务数学线；其 `collect_failures`/`PATCH_TEMPLATE`/`consolidate` 机制与 APPS-Plus 评测后端兼容但未在 APPS-Plus 正式 run 中启用） |

**结论**：APPS-Plus 的 Flash/Pro/GLM 正式结果**全部来自 SkillOpt-style Evolver**（`tf_skill_optimizer_appsplus.py`），不是 facet-tree。本文件以该主线为准。

---

## 1. 初始 Skill 进入流程

**[I][R]** `S0_DEFAULT = "/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md"`（L195）。`s0 = open(S0).read()`。S₀ 是固定参照基线，所有 delta 都对它计算。SkillOpt 的初始 skill 同源（`baselines/skillopt` env 的 `initial.md`），保证两条方法同起点。

S₀-cache 三段预计算 **[I][R]**（L199-202）：`precompute_s0` 在 train/val/test 三 split 各跑一次 S₀，缓存 `{id: {hard, soft, pass_rate}}`。val/test 复用 SkillOpt v2 baseline 的 results.json（同 split 同 S₀，0 重算）。

---

## 2. 失败池构造与训练样本选择

**[I][R]** 训练池**只选 S₀-fail 题**（L30 注释 6：S₀-pass 题 variant delta 恒 0 无信号）。具体：从 `train` split 的 items 中，用 `s0_cache_train[qid]["pass_rate"] == 0` 过滤出 fail 子集作为训练池。

**[I][R]** 覆盖式轮换（`--covering`，L1995 `_covering_pick(t-1)`）：跨 iter 轮换训练子集，使多轮覆盖全 fail 池而非反复磨同一批题。**[V]** 这是为放大经验的题覆盖广度而设计，实际 run 中启用。

**[D]** Original Evolver 的 `collect_failures`（`skill_evolver_math_original.py` L893）是数学线的等价机制：在 val 上跑当前 skill，收集仍错题（`pass_rate==0`）做诊断样本，同 pass 顺带收集 wins（解对且 S₀ 非满分的难题，`--learn_positive` 正向蒸馏）和 meta_passes（解对的 meta 题，对照对称化）。**该函数在 APPS-Plus 主线中不调用。**

---

## 3. 候选生成：Analyst & Rewriter

### 3.1 SkillOpt-style Evolver（主线）

**[I][R]** `rollout_group(item, s0, experiences, s0_pass, g, variant_temps, ...)`（L778）：对单题生成 g 个 skill 变体并评测。

- **Rewriter**：`make_rewriter_user(s0, question, test_code_repr, experiences, variant_hint)`（L254）构造 prompt。`REWRITER_SYSTEM`（L248）= "expert System Prompt Engineer optimizing a code-generation AI"。prompt 注入 S₀ 全文 + 目标题面 + 测试 I/O 契约（代表子集）+ 蒸馏经验池 + variant_hint。**输出整段改进后的 system prompt**（非 patch）。
- **g 个变体**：每候选用不同 `variant_temps`（默认 0.7/0.8/0.9 循环）+ 不同 hint。温度经 D2 修复（L80-97）真正生效（原 bug：`chat_target` 不收 temperature → TypeError 静默回退全 S₀ → rewriter 形同未运行）。

### 3.2 机制桶（mechbucket）候选多样性 — P2

**[I][R]** `_MECH_BUCKETS`（L795-806）：5 个互补失败机制桶——输入解析/边界、算法与复杂度、数值/溢出、输出格式、反循环鲁棒性。每候选显式指派一个桶，prompt 要求"PRIMARILY target THIS bucket, do NOT duplicate others' mechanisms"。

**[D][V 未定]** 设计动机：旧 hint "take a slightly different angle" 导致候选冗余（单候选独特贡献仅 18-21%）。机制桶意图迫使候选攻击互补失败面。`TF_MECH_HINT=0` 回退旧通用 hint 做 A/B。**机制桶是否改善等预算搜索效率，尚无已验证的显著结论**（P2 实验运行中，见 `results/crossmodel_appsplus/pro/p2_mechbucket_*`）。

### 3.3 Original Evolver 的 facet patch（对照，非 APPS-Plus 主线）

**[I]** `PATCH_TEMPLATE`（`skill_evolver_math_original.py` L960）：从当前 skill 出发的**局部补丁**——喂诊断失败样本，要求 add/replace 小改，保留已接受的累积改动。`PATCH_TEMPLATE_COVERAGE`（L986）喂全失败分布（覆盖驱动）。`POSITIVE_SECTION`（L1029）从成功解蒸馏正向决策程序。**[R]** 仅数学线启用；APPS-Plus 主线用 Rewriter 整段重写。

---

## 4. 候选评测、竞争与筛选

**[I][R]** `run_one(item, skill_content, stage)`（L719）：单题用候选 skill 生成代码 → 单测。B 模型（deepseek-v4-flash/pro/glm）单次生成，无工具无迭代。返回 `{id, hard, soft, pass_rate, agent_ok, fail_reason, ...}`。

- **hard** = 单测全过(1)/不过(0)；**soft** = 部分通过比例；**pass_rate** = hard?1:soft（`>=1.0` 判 pass）。
- D5 fn-call harness（L384 `_evaluate_fn_call`）：~30 道函数签名题（`class Solution`）经 `truncate_test_code` 的 str(list) 化导致 stdin 变 Python repr → SkillOpt evaluator 喂错 → 0/30 全 fail。修复：检测 fn-call 模式走独立子进程 harness（per-pair subprocess, timeout 6s, 类型感知数值比较 + 严格保序 normalize）。**[I][R][V]** 30/30 正确评测。

候选间竞争在门控阶段（§5）发生，训练阶段不直接竞争——训练侧每题的 g 个 variant 只为蒸馏经验，不决定晋升。

---

## 5. 门控机制（核心）— 四种选择口径

> 这是 APPS-Plus 线最核心的研究问题：**用哪种"净收益"口径决定候选接受**。四种口径对同一候选会给出不同裁决。`TF_GATE_MODE` 环境变量切换（L2045，默认 `net`）。

### 5.1 Routed 门（`eval_on_routed`，L1030）— S₀-pass 回归在门控层不可见

**[I][R]** 评测逻辑：
```
对 S₀-pass 题: 直接复用 S₀ cache（不调候选）→ routed = S₀ 结果
对 S₀-fail 题: 调候选 run_one → keep_better(S₀, cand)
delta = routed_mean − s₀_mean   # 恒 >= 0（纯 rescue 计数）
accept ⇔ new_delta >= best_val_delta
```
`keep_better`（L1022）：hard 优先，tie 偏候选（soft >=）。

**门控层的回归盲**（L19-22 注释 + L1055-1056 代码）：S₀-pass 题**不碰候选**，所以候选若在这些题上让原本通过的解变成不过（regression），**在门控的 delta 里不可观测**——delta 恒 = 纯 rescue 计数。

**⚠️ 重要更正**（`resguard-gate-and-regression-finding-20261214.md`）："回归结构性 = 0" 仅指门控的 delta 计算，**不指候选本身没有回归**。GLM Test 逐题实测：routed 臂的 S₀-pass 回归率 **12.9%**（212/1646）真实存在且非零，与 soft 臂 16.9% 相近。**胜负主要在救回率**（routed 30.6% ≫ soft 24.2%），回归是次要对冲项。即 routed 之所以显著正，**不是因为"没有回归"，而是因为救回率系统性更高**。

**[V]** GLM routed +4.67pp vs S₀ 显著（p=4.6e-8），但 routed **比真 SkillOpt 低 4.22pp**（SkillOpt .686 > routed .645）。门控口径（routed vs soft）决定能否净正，这与"用哪种进化器"是两个维度。

### 5.2 Net 门（`eval_net`，L1077）— 真实净收益

**[I][R]** 对 val 全集 S₀ 有效题（state∈{0,1}）**全部**调候选（不只 S₀-fail）→ regression 可观测：
```
rescue = #{S₀-fail → cand-pass}
regression = #{S₀-pass → cand-fail}   # 含候选崩溃的保守计 (regress_uncertain)
net = rescue − regression
accept ⇔ net > best_net  (tie 偏更短 skill)
```
**[V]** Pro iter2: net=+2（rescue 31 / regress 29）→ 晋升；iter1: net=−3 → 拒。Net 是最保守、成本最高（全量调候选）的口径。

infra 边界加固（L1083-1089）：候选 `agent_ok=False`（崩/超时）重试后仍失败 → S₀-fail 记 both_fail（不加分）、S₀-pass 记 regress（不能因候选崩溃假装没做坏，否则 net 虚高）。

### 5.3 Soft 门（L2046-2073）— 平均 delta 净

**[I][R]** 同候选跑一次全量 eval（与 net 共用调用，回归可观测），判据改为**软分净**：
```
soft_net = mean(cand_pass_rate − s0_pass_rate) over valid
accept ⇔ soft_net > best_soft  (tie 偏更短)
```
**[V]** GLM soft −0.25pp n.s.（不超 S₀）；Pro SkillOpt（soft 口径）显著低于 S₀ −1.82pp。Soft 口径把"小幅多救 + 小幅多回归"的均值正偏当收益，但 hard net 可能为 0——三门分歧的活体案例（见 `results/thinking_3arm/gate_study/`）。

### 5.4 A_resguard 门（`resguard_decision`，resguard_gate.py L78 + rescue_regression_guard.py）

**[I]** 救回驱动 + 真实回归保护（L2074-2117）。设计：
```
rescue_frac  = rescued / n_s0fail      # 主信号（救回驱动）
regress_frac = regressed / n_s0pass    # 硬约束上限（真实回归，非盲）
accept ⇔ rescue_frac > best_rescue_frac  AND  regress_frac <= tau
(tie rescue_frac 相等 → 取更短 skill)
```
`tau` 默认 = 0（零回归容忍，可调做消融）。

**[I][R]** 实现两种形态：
- `scripts/resguard_gate.py` `resguard_decision`（L78）：0-API 复用 eval_net 的 per_item，从已有逐题结果算 rescue_frac/regress_frac。**[R]** 在 `TF_GATE_MODE=resguard` 路径启用。
- `rescue_regression_guard.py` `eval_rescue_with_regression_guard`（L37）：**省成本版**——救回全量跑 S₀-fail 池，回归用 S₀-pass **抽样**（frac 0.3, min 20, max 200）估 rate_hat + Wilson 上界外推。`net_point = rescue − regression_hat`，`net_lower_guard = rescue − regression_upper`（护栏：`<= eps` 则 regress_risk=True）。**[D][I]** 纯函数设计（传入 mock 可 0-API 验证）。**[R]** 抽样版在真实 run 中**未作为主门控启用**——真实 run 用 eval_net 全量 + resguard_gate 决策。

**[V 未定]** A_resguard 在当前候选集合中**无独立收益证据**（见 EXPERIMENTS.md §3.3 与 RESEARCH_STATUS.md RQ5）。其价值在于理论上比 routed 公平（回归可观测）比 net 省钱（抽样），但需 tau 调优 + 实验验证。

### 四门对照表

| 门 | 评测范围 | 回归在门控delta可观测? | 选择目标 | 成本 | 真实 run 启用 | 验证 |
|---|---|---|---|---|---|---|
| Routed | 仅 S₀-fail | ❌ delta不可见（但候选回归真实12.9%） | 纯 rescue 计数 | 低（只 fail 池） | ✅ GLM | ✅ +4.67 但<SkillOpt |
| Net | 全 val | ✅ | rescue−regression | 高（全量） | ✅ Pro | ✅ +2 晋升 |
| Soft | 全 val | ✅ | mean delta 净 | 高（全量） | ✅ GLM/Pro | ✅ −0.25/−1.82 |
| A_resguard | 全 val | ✅ | rescue_frac 主序 + regress 硬约束 | 高（全量）或中（抽样） | ✅（全量版） | 🟡 无独立收益证据 |

---

## 6. 经验积累（跨题泛化、合并、累积）

**[I][R]** 三步管道：

1. **组内蒸馏** `distill_experiences(problem, variants, ...)`（L892）：对单题的 g 个 variant 按 delta 排序，好坏对比 → `GROUP_ADVANTAGE_TEMPLATE`（`experience/templates.py`）蒸馏出 ≤3 条经验（prompt-writing techniques that increased pass-rate）。v2 模板（`GROUP_ADVANTAGE_TEMPLATE_V2`，OFF-default）删"REJECT specific/domain"泛化偏置，加 Anchor 必填字段（引用 fail_reason/stdout/runtime）。

2. **跨题合并** `merge_experiences(all_exp, current_pool, max_exp=12, ...)`（L961）：所有题的经验用 `CROSS_PROBLEM_MERGE_TEMPLATE` 去重合并成全局经验池。v2（`CROSS_PROBLEM_MERGE_TEMPLATE_V2`）按 trigger 聚类、同 trigger+同失败模式才合并、保留互异失败模式具体配方，不做"Reject problem-specific"泛化压缩（该偏置导致经验池 iter1 即坍缩为 9 条通用陈词）。

3. **全局合成** `compose_global_skill(s0, experiences, ...)`（L983）：用经验池合成新一轮全局 skill。v2（M3 增量补丁，OFF-default）对**当前 skill** 做 ≤N 条带锚点增量补丁而非每轮从 S₀ 全量重写——对照 SkillOpt 累积式（2371→17598c, 6 accept），解决 Evolver"每轮重置=不累积"弱点。

**[D][I]** v1/v2 模板差异是研究消融点；**[R]** 真实 run 默认 v1（`_evv2` OFF）。v2 的累积式补丁**未在正式 APPS-Plus run 中启用为默认**。

---

## 7. Skill 合成与最终选择

**[I][R]** 主循环（L1990+）每轮：
```
for t = 1..T:
  for each train_item (S₀-fail 子集, 覆盖轮换):
    rollout_group → g variants → distill → all_exp
  experience_pool ← merge_experiences(all_exp, pool)
  S_new ← compose_global_skill(s0, experience_pool)  # v1: 从 S₀ 全量重写
  gate(S_new):  # §5 四门之一
    eval → accept/keep_prev
  if accept: best_S ← S_new; _committed_S ← S_new  # v2: 累积基点上移
  落盘: skill_iter{t}.md, experience_iter{t}.md, net_val_iter{t}.jsonl, iter{t}_state.json
```
最终输出 `best_S`（门控接受过的最优 skill）+ test 路由评测 + McNemar vs baseline。

**[I][R]** 断点续跑（#185, L2001-2008, L2081-2087）：候选 Skill + experience 在进入可能长阻塞的 eval_net **之前**落盘。`--resume` 复用已 done 轮 + pre_eval 轮的已落盘 S_new + 合法逐题结果，只重评 infra 题。

---

## 8. 预算分配

**[I][R]** 每轮成本 = `len(train_items) × g × (rewriter 1 调 + B-eval 1 调)` + 门控 eval（net: `n_valid × 1` 调；routed: `n_fail × 1` 调）+ 蒸馏/合并/合成（少量 LLM 调）。
- `budget_guard.py`：HTTP 请求计数 + 墙钟监控，达上限安全停止（fcntl 先记账）。
- 派生式墙钟（#190, L1096-1142）：每题 run_one 内部基于自身进度心跳计时，排队不计入超时——修旧版"在 8-worker 队列排队也被算超时"的误判。

**[V]** SkillOpt P0-D（LiveMath）~1,481–1,725 calls / 1.5h（可核对下限 1,481 = 训练 845 + L2 636，见 README §3.3.1 成本注）；Pro/Flash/GLM APPS-Plus run 各数千~数万 calls。

---

## 9. Original vs Redesign 实质性差异

| 维度 | SkillOpt-style（APPS-Plus 主线） | Original Facet-Tree（数学线） |
|---|---|---|
| 候选单元 | 整段 skill 重写（Rewriter） | 局部 patch（PATCH_TEMPLATE，锚定失败题） |
| 参考基准 | S₀（每轮从 S₀ 重写，v2 才累积） | 当前已提交 G（单链累积，stepping stone） |
| 经验通道 | 群组蒸馏 + 跨题合并 + 全局合成 | 诊断失败 + 正向蒸馏 + meta 对照 |
| 门控 | Net/Soft/Routed/A_resguard 四口径 | bootstrap CI（ci>0）+ L/G 双路竞争 |
| 累积方式 | 经验池累积，skill 每轮重写 | skill 单链累积（G→G′→G″） |
| 慢更新 | 无（v2 增量补丁近似） | consolidate（全量重组 + M3-gate 容差回退） |
| 实际结果 | Flash +2.68 / Pro≈S₀>SkillOpt / GLM routed+4.67 | Run E +6.92(test106, 数学线) |

**设计动机差异**：SkillOpt-style 把"经验"作为可累积资产（跨题蒸馏→合并→合成），skill 只是经验的瞬时投影；Facet-tree 把"skill 本身"作为可累积资产（单链 patch 累积）。前者经验可泛化但 skill 不累积（v1），后者 skill 累积但经验不显式跨题。

**预期收益 vs 实际证据**：SkillOpt-style 的 routed 口径在 GLM 上拿到显著正收益（+4.67），但**低于真 SkillOpt**——证明 routed 的回归盲是真实代价而非仅理论。Net 口径在 Pro 上仅 +0.79（n.s.），说明真实净收益在强模型上很小。

---

## 附：机制四态总表

| 机制 | [D] 设计 | [I] 代码 | [R] 运行时启用 | [V] 验证有效 |
|---|:-:|:-:|:-:|:-:|
| Rewriter 整段重写 | ✅ | ✅ | ✅ | ✅ Flash/Pro/GLM |
| 机制桶候选多样性 (P2) | ✅ | ✅ | ✅ (TF_MECH_HINT=1) | 🟡 无显著结论 |
| Net 门 | ✅ | ✅ | ✅ (默认) | ✅ Pro |
| Routed 门 | ✅ | ✅ | ✅ | ✅ GLM（但<SkillOpt） |
| Soft 门 | ✅ | ✅ | ✅ (TF_GATE_MODE=soft) | ✅ GLM/Pro（负） |
| A_resguard 门 | ✅ | ✅ | ✅ (全量版) | 🟡 无独立收益证据 |
| A_resguard 抽样版 | ✅ | ✅ | ❌ | ❌ 未启用 |
| 覆盖式轮换训练池 | ✅ | ✅ | ✅ (--covering) | ✅ |
| D2 温度修复 | ✅ | ✅ | ✅ | ✅ |
| D5 fn-call harness | ✅ | ✅ | ✅ | ✅ 30/30 |
| v2 去偏模板 (M1/M2) | ✅ | ✅ | ❌ (默认 OFF) | ❌ |
| v2 累积式补丁 (M3) | ✅ | ✅ | ❌ (默认 OFF) | ❌ |
| 派生式墙钟 (#190) | ✅ | ✅ | ✅ | ✅ |
| 断点续跑 (#185) | ✅ | ✅ | ✅ | ✅ |
| Facet-tree (Original) | ✅ | ✅ | ❌ (APPS-Plus 不用) | ❌ (APPS-Plus) |
| consolidate 慢更新 (Original) | ✅ | ✅ | ❌ (APPS-Plus 不用) | ❌ (APPS-Plus) |

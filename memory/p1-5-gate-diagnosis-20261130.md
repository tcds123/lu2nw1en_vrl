# P1-5 (#26) Pro 六阶段门控诊断 — 2026-11-30, 0 API

**性质**: 离线诊断, **exploratory, 材料已被研究触碰**。所用产物 (`outputs/rq3/deepseek-v4-pro/*`,
val split 100 题, test 2676 题) 已参与 #22–#25 与 D1 → 最终确认性验证必须换独立题集。
**未**发任何请求, **未**改动算法/skill/门限。脚本: `data/offline/rq3_engine/d26_gate_bypass_0api.py`
→ `d26_gate_bypass_0api.json` (文中 "脚本输出" 均指它)。

## 0. 源产物

| 阶段 | 产物 |
|---|---|
| S₁ 失败诊断 | `outputs/rq3/deepseek-v4-pro/{train,val,test}_s0_cache.json` |
| S₂ 候选生成 / S₃ 候选评估 | `arm1/run_20261125_154821/{skill_iter1..3.md, experience_iter1..3.md, experience_pool_tf.json}` |
| S₄ 晋升门控 | 同上 `tf_run_log.json` (逐 iter val_new_pass/accepted) |
| S₅ Skill 合成 | `skill_iter3.md` (= `tf_global_skill.md`)、`s0 = skillopt/envs/appsplus/skills/initial.md` |
| S₆ 模型执行 | 同上 `tf_run_log.json` + `arm1_test_combined.json` (2707 条, sha `5be5cdf5`) |
| harness | `rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py` (只读 import) |

## 1. 结论先行

**Pro 的主要瓶颈不在门控。** 回归主要集中在 **def-scaffold 题面组**:
‒ 非 def 子集 260 题: Arm1 比 S₀ **+2**; def 组 2416 题: **−21** (全量 −19)。注意 −19 是净净数,
两个子集的和 = −21+2 = −19, 净负全部来自 def 组; 但 def 组的 +21/−? 拆分**未逐题分解** → 只能说
"净负集中在 def 组", **不能**说 "非 def 组 Arm1 有效" (脚本未算子集内 2×2, 且子集 +2 在 260 题上完全不显著)。

真正的信号断裂在 **S₁ 失败诊断 → S₅ 合成**: 训练池 21/21 是纯 stdin 题面; 而 S₅ 合成的 skill 新增条款
全是 stdin 解析/手推样例/输出格式, 对 "题面给了 `class Solution` 骨架、评测以 stdin 运行" 这种接口冲突**零条款**;
此外评测器 system prompt 明写 "and possibly a starter function scaffold" 而 skill 无任何应对条款。
**但** def 组为何掉分, 现有产物**不能判定到条款**(见 §3.3), 因此 §1 与 §5 的建议是**候选假设**, 不是已证机制。

## 2. 六阶段证据表

| 阶段 | 已确认事实 (源) | 判定 |
|---|---|---|
| S₁ 失败诊断 | train 21 题失败构成: mismatch 10 / RuntimeError 4 / nonzero 3 / **INFRA 4**; **stdin 风格 21/21** (脚本输出) | ⚠️ **缺陷**: 4 道 infra (provider 错误) 进了 fail pool (见 §3.3); def-scaffold 类失败在训练池 **0 道** |
| S₂ 候选生成 | 3 iter × g=4 变体, 全部 rewriter 调用成功 (`skill_real` > 0, 否则 D2-fix abort); 3 份 experience 文件均非空 | ✅ 正常 |
| S₃ 候选评估 | 每 iter 对 g=4 变体跑 train 80 题; `train_mean_best_delta` 1.19 / 1.14 / 1.21 | ✅ 正常 (但只在 stdin 池上评估) |
| S₄ 晋升门控 | baseline_val pass 0.6083 → delta 按冻结 S₀ 快照口径 (见 §3.2 ①, 不能直接读成 56/100); iter1 0.7883 accepted; iter2 0.7617、iter3 0.78 rejected (未超 best 0.7883) | ✅ 行为符合 `new_delta > best_delta` 规则; **非**当前瓶颈 |
| S₅ Skill 合成 | S₀ 1797 ch → skill 3470 ch; 新增 Phase 0 Hand-Trace / Invariant / Input Parsing / Output Format / Correctness / Final Check; **`class Solution`、`self-contained`、`NameError`、`starter`、`scaffold` 在 S₀ 与 final skill 中均为 0 次** (脚本输出) | ⚠️ 条款全部针对 stdin 输入解析/手推样例, 无接口自包含条款 |
| S₆ 模型执行 | test 有效 2676: S₀ 2136 → Arm1 2117 (**−19**, p=0.337 双侧); **非 def 子集 260 题: 142→144 (+2)**; **def 组 2416 题: 1994→1973 (−21)** (脚本输出) | ⚠️ 主结果全部由 def 组驱动, 而 def 组在训练池与 skill 中都不存在 |

关键候选 (唯一进入最终 skill 的 lineage): 全部 3 iter 的 6 个 section, 均源自 iter1 的 pool
(`experience_pool_tf.json`: G1 Hand-Trace / G2 Invariant / G3 Input Parsing / G4 Output Format),
iter2/3 是同一组条款的**措辞强化**, 无新机制。**parent/child**: 无跨代结构 (pool 从空开始线性追加)。

## 3. 已确认事实 / 合理推断 / 未知

### 3.1 已确认 (可直接复核)
1. ~~**harness 不是诱因**: 真实 cache 上 fn-call 路由 = 0/0/0~~ → **本条已撤回, 见 §3.4**。
   原脚本 `*_fncall_routed` 用 **raw** `test_code` 调用 `_d5_is_fn_call_item`, 但生产路径
   (`_evaluate_d5`) 收到的是 **`truncate_test_code` 之后**的 test_code。两者检测结果不同:
   raw 0/0/0, 截断后 **train 9 / val 57 / test 291**。据此 "105 道 NameError 是模型行为,
   harness 无关" 的结论 **不成立**。
2. **门控不是瓶颈**: 见 §2 S₄ + §1。
3. **进化 bid 的信号与主评测信号不同源**: 训练池 stdin 21/21, 主结果由 def 组决定。
4. **回归集中在 def 组**: 非 def 子集 +2, 全量 −19。

### 3.2 需记录的修正 (产物与既往叙述冲突处)
- `arm1/val_s0_cache_list.json` 与 canonical `val_s0_cache.json` 的 S₀ 失败几何一致
  (68P/16mm/9RT/2nz/1to/4infra), 但 `arm1/run_.../s0_cache_val_d5*.json` 系另一批产物
  (56P/**21 EmptyCode**/16mm…, 逐条与 canonical 均不一致, 含 `_d5_pair_0.py` 痕迹)。
  **门控实际用的是 `val_s0_cache_list.json`** (`tf_run_log.json → args.s0_cache_val`), 与 canonical 一致;
  那份 `s0_cache_val_d5` 的 EmptyCode=21 属**另一个缓存**, 不能与 canonical 混算。
  ⟹ 之前会话中 "7 道 val NameError 由 legacy/截断路由造成" 的推断**撤回**: 7 道 NameError 在
  `val_s0_cache_list.json` 中确有其事 (7 道), 但成因未定位 (harness 在本环境不路由) → 列**未知**。

### 3.3 未知 (产物不能判定, 不补证)
- def 组 −21 的**机制**: 无法区分 "skill 条款让模型更保守地读 stdin → 对 scaffold 题丢掉入口"
  与 "skill 让代码更短/更少 validation → 原本误打误撞通过的在 scaffold 题上失手"。需按条款做消融, 现有 3 iter 无此设计。
- 7 道 val NameError 的成因 (见 §3.2, 但 §3.4 给出强候选: fn-call 驱动 `sol = Solution()` 缺类)。
- 训练池 def 类失败**是否**会被同一 pipeline 正确进 pool / 被 distill 抓到: 无产物 (池内 0 道), 不可测。

### 3.4 复核修正 (2026-11-30, 0 API): harness **确实**路由, §3.1 第 1 条与 Issue #136 撤回项推翻

- **检测口径差异 (实测)**: canonical split 的 **raw** `test_code` 里 `stdin[0]` 已是 JSON list (如
  `[["0110111"]]`), `ast.literal_eval(list)` 抛 TypeError → 检测 False。`truncate_test_code` 把每个
  stdin 元素转成 `repr(str)`, 截断后 `stdin[0] = "['\"0110111\"']"` (str) → literal_eval 得 list → True。
  生产路径 `_evaluate_d5` 收到的正是截断后 test_code ⇒ **路由数 = train 9 / val 57 / test 291**, 不是 0。
  (原脚本对 raw test_code 计数, 属口径错误, 不是 harness 无路由。)
- **Pro/GLM train 池 9/9 legal 失败中有 7 道走的是 `_evaluate_fn_call`** (fail_reason 内含
  `/tmp/.../_d5_pair_0.py line 22: sol = Solution(); got = sol.xxx(...)`):
  Pro/GLM 共有: 1430 3516 5395 5449 5987 (Pro) / 1430 3516 5395 5449 5987 6911 7205 (GLM, 7 道)。
  这 7 道题面都是 `class Solution: def ...`。**NameError `name 'Solution' is not defined` 是模型输出里
  缺 `class Solution` 自包含入口的真实失败**, 不是 harness bug; 但 "105 道 NameError 与 harness 无关"
  这句仍不准确: 它们是 **harness 下的真实模型失败**, harness 只是把它们跑了。
- 另注: Pro 的 5395 / 6911 / 7205 在 Pro cache 里当前 `hard=1` (已被后续重评修正), 故 Pro 池里
  class-Solution-NameError 是 **4 道** (1430 3516 5449 5987); GLM 是 **7 道**。两份 cache 的 train legal
  失败 **均以 class-Solution NameError 为主**, 不是 "纯 stdin"。
- 剩余 2 道（GLM 5089 / 6968）确实是非 fn-call (stdin) 输出格式失败:
  5089 precision (47052.10714286 vs 47052.10714285714…), 6968 tab vs space。
- 影响: **§5.4 D5 "本 split 0 路由、无需修复 harness" 撤回** (实际 9/57/291);
  **D3 接口自包含条款反而更站得住**: 训练 legal 失败池里 interface 类失败是主体。

## 4. 门控脆弱点 (即使不是当前瓶颈)
- `train_fail_pool` 只按 `hard==0` 取池, **未过滤 `agent_ok=False`** (代码 §1140 区); Pro train 池 21 题中 4 道是 infra。
  Pro 这几道全是 provider HTTP 错误, `run_one` 的 `agent_ok` 已正确标 False; 未被利用。**GLM 当前 28 道 infra 若照此逻辑进池, 将是同样的错误** → 与已冻结规则 "基础设施失败不得进 Evolver 失败池" 冲突。
- 训练池按 `difficulty=="hard"` 排序取前 N, 与题面风格无关 → 池内风格偏置是**数据排序的副作用**, 不是门控问题。

## 5. 对 D2–D5 的建议 (均需先过统计口径)

1. **D2 (失败池口径) — 最高优先**: fail pool 过滤 `agent_ok is False`; 池 ≥ 30 题并**按题面风格分层**
   (stdin-only / def-scaffold / 含 import 骨架), 保证训练侧至少 η 比例覆盖 test 的 def 组 (260/2676 ≈ 9.7%)。
2. **D3 (skill 条款)**: 新增一条 **接口自包含** 条款: 题面给出 `class Solution`/函数框架而测试以 stdin 运行时,
   必须提供 `if __name__ == "__main__"` 读 stdin 并输出, 同时保留可直接调用的入口 (实测能覆盖多少 def 组回归, 需新 eval)。
3. **D4 (门控)**: canary val 改为**按风格分层**且**报告 def 子集 delta**; 保留 total 门控, 但新增 "def 子集不得净负" 的分项门 (与 D1 的 r 方向一致)。
4. ~~**D5 (harness)**: 本 split 实测 0 路由, 无需修复~~ → **撤回 (§3.4)**: 截断后路由 train 9 / val 57 /
   test 291。harness 本身行为正确 (`sol = Solution()` 的 NameError 是模型输出缺类), **无需修复 harness**;
   但 "0 路由" 的前提错误, 结论（不需修 harness）**另行成立**, 理由改为 "路由正确且失败归因于模型输出"。
5. **确认性验证**: 全部需在**新独立题集**上进行; 本报告所用 2676 题已被研究触碰。

## 6. 诊断产物被研究触碰的声明

本报告 §2 S₆ 与 §3.1 用的 `test_s0_cache.json` / `arm1_test_combined.json` (2676 有效题) 已用于 #22–#25 与
D1 归因。**据此得出的 D2–D5 改进只能在新的独立评测集上做确认性验证**, 不得用本 split 的复评充当证。

## 7. 提交清单

- Issue 追加: `docs/phase2_issues_202611.md` (fail pool 未过滤 agent_ok / val d5 cache 混算 / harness 路由假设撤回)
- 索引: `MEMORY.md` 一行
- 脚本与原始输出: `data/offline/rq3_engine/d26_gate_bypass_0api.{py,json}` (0 API)

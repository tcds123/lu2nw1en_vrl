# APPS-Plus 跨模型获胜机制复核（2026-12-28 离线研究，0 新 API 调用；APPS-Plus 版）

> 本文件在 2026-12-28 复核后**重写**：上一版以 LiveMathBench 为主体，不符合本项任务要求，已更名为 `APPSPLUS_CROSS_MODEL_WINNING_MECHANISM_v1_superseded.md` 仅作历史存档。本版只以 **APPS-Plus Test2765** 的 Flash / Pro / GLM 数据为正式证据；LiveMathBench 的数学线分析移到文末附录 A（单独的跨任务参考）。
> 数据与脚本：`crossmodel_appsplus.py`（产出 `data/flash2765_arms.csv`、`data/pro2765_arms.csv`、`results_crossmodel_appsplus.json`、`tables/table_flash_pro.tex`）、`harness_v2.py`（判题协议审计）、`analysis_glm.py`。**全部为读已有文件、0 API。**

## 0. 一句话结论

**Flash 与 Pro 的 APPS-Plus 历史胜出，首先来自「评测接口」而不是「技能质量」：两者的历史评测用 D5 路由（class Solution / 函数签名题走 fn-call harness 直接调方法），而 GLM 的 2026-12-19 正式评测是纯 stdin/stdout harness（260 道 class-Solution 题参考解 0/260 通过）。在 D5 下，Flash 的 Arm1 把 class-Solution 题从 45/260 提到 132/260（+87 题），而它和 S0 在 stdin 题上打平（−13 题）；Pro Evolved 比 S0 高 +21 题（class +7、stdin +14），并显著高于 SkillOpt (+2.66pp, p≈2e-4)。GLM 上 D5 式接口对模型不可见（official 只走 stdin），所以 GLM 的 Evolver 增益只能来自纯 stdin 题且确实很小（AR1−P +23, p=.33）。→ 跨模型比较前必须先统一判题接口，否则「Flash 超过 SkillOpt」「Pro Evolver 好」这些历史结论不能被 GLM 的同口径结果反驳，也不应直接搬到 GLM。**

---

## 1. 资产恢复：来源、身份、完整度

| 资产 | 位置 | 状态 |
|---|---|---|
| Flash S₀ 2003/2765 | `rl/train/verl1/outputs/crossmodel_baseline/phase3b-static-baseline-2765-20261120/run_20261120_030416_full/all_results.json['s0']` | ✅ 2765/2765 有效 |
| Flash Arm1 2077/2765 | `.../tf48-arm1-full-20261117/run_20261118_091052/test_independent_results.json` | ✅ 2765 |
| Flash SkillOpt 1956/2765 | `.../run_20261120_030416_full/all_results.json['skillopt']` | ✅ 2765 |
| Pro S₀ 2143/2695 | `for_review/results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/test_s0_cache.json` | ✅ 2695/2765（70 缺） |
| Pro Evolved 2162/2693 | `.../_recover_20261214/arm_evolved_test_cache.json` | ✅ 2693 |
| Pro SkillOpt 2101/2726 | `.../_recover_20261214/arm_skillopt_test_cache.json` | ✅ 2726 |
| 三臂共同 2672 | 上述三个 cache 交集 | ✅ 2672 = 2130/2151/2080（与 `for_review/EXPERIMENTS.md` §三臂吻合） |
| 六臂共同 2667 | GLM3 臂（`for_review/results/crossmodel_appsplus/glm-5.2/{test_s0_cache, skillopt_test/, routed/}`）+ Pro3 臂 | ✅ 2667 = GLM s0 1632 / skillopt 1856 / routed 1754 / Pro s0 2128 / evolved 2149 / skillopt 2079（与 `for_review/incoming/20261216_codex/audit.json` matched_ids 一致） |
| 技能身份 | Flash Arm1 = `tf_global_skill.md` 3683B md5 `9cd6d602e4e6`（iter1, 三轮 A/K/K）；Flash SkillOpt = `appsplus-skillopt-flash-20261111-v2/train/best_skill.md` 3000B sha `a4f8518c…`；Pro Evolved = `for_review/.../evolved_arm_skill/skill_iter3_DEC_FORMAL_RUN.md` 3552B md5 `06ed548f7126`（round3 更正后的 Dec iter3；无逐字节 prompt 收据，UNRESOLVED-high-confidence）；Pro SkillOpt = `outputs/skillopt_appsplus_deepseek-v4-pro_20261203_140259/best_skill.md` 5938B | ✅（Pro evolved 绑定是“高置信”非收据） |
| 训练/评价配置 | Flash：D5 routing evolver，3 iters × 80 train（train fail pool 27），val 100，T=0, max_tokens=16384, stream=False, enable_thinking=False；phase3b 基线晚于 Arm1（别名漂移风险已记录）；Pro：rq3 Dec run iter3 3552B, T=0, thinking off, max_tokens 16384, `evolver.launch.log` | ✅ |
| Flash 2077 skill 的早期版本 3567B（20261113 日志） | `rl/.../tf-appsplus-routing-formal-20261113/run_20261113_101637/` | ✅ 仅作历史（round3 已更正不是正式 Arm1） |
| Flash 历史 300 前缀 S0（215）与 SkillOpt（218）缓存 | `appsplus-skillopt-flash-20261111-v2/train/test_eval_baseline/...` | ✅ 仅作历史 |
| **缺失/缺口** | ① Flash/Pro 逐题**回复文本**未落盘（只存 hard/soft/fail_reason；Flash 300 前缀 s0_cache 存 response）→ 不能对 Flash/Pro 回复用 harness v2 重评；② Pro 三臂正式 runs 的原始 JSONL 在 `outputs/rq3/deepseek-v4-pro/formal_test_20261211/calls_*.jsonl`（逐题 hard 可读，无 response）；③ 没有独立的 `six-arm 2667` 汇总文件（由 cache 交集重算复现）；④ Flash Arm1 的 107 题 NameError 证据表（`audit_0api_20261118/nameerror_107_evidence.md`）已有，记录了 harness 缺陷。 |

> 说明：`outputs/skillopt_appsplus_glm-5.2_20261206_202150` 的 GLM SkillOpt 训练用 split_dir 同 boltonsplit（train 785）。**GLM 的 12-06 crossmodel 臂（S0 1647/2765、SkillOpt 1889/2752、Routed 1775/2761）与 12-19 formal 臂（S0 1607、SkillOpt 1888/2764）是两个不同的运行批次，不能混用**（差 40 题≈1.4pp，同一模型同名 skill 不同批次 T=0 也有差异）。

## 2. Flash APPS-Plus（Test2765，D5 判题）

| Arm | N | Hard | Rate | vs S0 | vs SkillOpt | class-Sol | stdin | fn |
|---|---|---|---|---|---|---|---|---|
| S0 | 2765 | 2003 | 72.44% | — | −1.70pp (p=.019) | 45 | 1932 | 26 |
| **Arm1 (Evolver 最终)** | 2765 | **2077** | **75.12%** | **+2.68pp** [+1.16,+4.23] p=8.0e-4 | **+4.38pp** [+2.82,+5.90] p=3.3e-8 | **132** | 1919 | 26 |
| SkillOpt | 2765 | 1956 | 70.74% | −1.70pp | — | 28 | 1906 | 22 |

逐类配对（`results_crossmodel_appsplus.json → flash.by_kind`）：
- **class-Solution 260**：Arm1 132 vs S0 45 → **+33.46pp** [+27.7,+39.2] p=2.9e-25（88 救回/1 回退）；Arm1 vs SkillOpt 132 vs 28 → +40.0pp p=2.6e-30。
- **stdin 2474**：Arm1 1919 vs S0 1932 → **−0.53pp**（[−2.06,+1.09]，p=.54）；Arm1 vs SkillOpt +0.53pp（p=.53，不显著）。
- **fn_style 31**：Arm1 26 vs S0 26（±0）；Arm1 vs SkillOpt +12.9pp（p=.22）。
- 结论：**Arm1 全部净增 +74 题来自 class-Solution（+87 题），stdin 题上反而 −13 题**；与 SkillOpt 的 +121（class +104，stdin +13，fn +4）。这与 Flash 的 Arm1 技能文本一致：其 `## I/O Contract` 一节写了 “If a `class Solution` stub or value-comparison harness is implied, return the bare value — no `input()`/`print()`/`main`/`sys.stdin`”，这是 **D5 fn-call 路由下的行为规则**（在 GLM 的 stdin harness 下此规则是无效/有害的）。
- 其他：Flash S0 在 class 题上失败 209 题（其中 104 条 `_d5_pair` NameError）：D5 路由把 class 题送进 fn-call，S0 却写 stdin 程序 → `NameError: name 'Solution'`。Arm1 有 107 条 NameError，其余 132 通过。`docs/p0_1_flash_integrity_review.md` 与 `audit_0api_20261118/nameerror_107_evidence.md` 记录了这 107 题“harness 不可解”的属性。

## 3. Pro APPS-Plus（_recover_20261214；三臂共同 2672 / 两两）

| 对比 | n | a_hard | b_hard | Δ pp | 95% CI | McNemar p |
|---|---|---|---|---|---|---|
| Evolved − S0 | 2673 | 2152 | 2131 | +0.79 | [−0.56,+2.17] | 0.276 |
| **Evolved − SkillOpt** | 2689 | 2160 | 2085 | **+2.79** | [+1.38,+4.20] | **1.5e-4** |
| S0 − SkillOpt | 2688 | 2138 | 2089 | +1.82 | [+0.37,+3.24] | 0.015 |
| 三臂共同 2672 | 2672 | S0 2130 / Evolved 2151 / SkillOpt 2080 | | Evolved−SkillOpt +2.66; Evolved−S0 +0.79; SkillOpt−S0 −1.87 | | |

（`for_review/EXPERIMENTS.md`: Evolved−SkillOpt 三臂 2672 = +2.66pp；两两 2689 = +2.79pp。本报告用 cache 重算一致。）

逐类（`pro.by_kind`，两两共同集）：
- stdin：Evolved−S0 +0.59pp（p=.46）；Evolved−SkillOpt +1.79pp（p=.02）；S0−SkillOpt +1.00pp（p=.21）。
- class-Solution：Evolved−S0 +2.69pp（p=.21）；**Evolved−SkillOpt +11.54pp**（p=2.8e-6）；S0−SkillOpt +8.85pp（p=8.2e-4）。class pass：S0 142 / Evolved 149 / SkillOpt 119 / 260（D5 fncall）。
- fn_style：Evolved−S0 0；Evolved−SkillOpt +6.7pp（p=.69）。
- 注意 Pro 的 class-Solution 通过率（119–149/260 ≈ 46–57%）远超 GLM 的 2–3/260——因为 Pro 用 D5 fncall harness（`_d5_pair` 在 Pro 的 fail_reason 中大量出现），而 GLM 用 stdin harness。

**Pro 的机制**：Pro 的 Evolved 技能（3525 chars，5 个 Phase：Hand-trace/Input Parsing/Algorithm Design/Output Format/Final Verification）在 class 题上达到 149/260，而 SkillOpt 技能（5938B，14 节）只有 119/260——即 **Pro 的 Evolved 相对 SkillOpt 的胜出来自“会写方法签名/返回值”（D5 接口兼容），不是算法**；stdin 题两者只差 1.8pp。Pro S0 的 class 142 已经很高（S0 是同一份 1797 字初始 skill，但模型本身在 D5 调用下会自行写 class Solution）。

## 4. 六臂共同 2667（GLM 3 臂 + Pro 3 臂，同一 2667 题）

| | GLM S0 | GLM SkillOpt | GLM Routed | Pro S0 | Pro Evolved | Pro SkillOpt |
|---|---|---|---|---|---|---|
| pass/2667 | 1632 | 1856 | 1754 | 2128 | 2149 | 2079 |

> GLM Routed 臂身份：`outputs/rq3/_gate_study/glm_arms/routed_traj_v2/run_20261210_234854/best_skill.md`（2057 B，thinking off，max_tokens 16384，`for_review/.../routed/arm_skillopt_test_summary.json`）；GLM SkillOpt = `outputs/skillopt_appsplus_glm-5.2_20261206_202150` 的 best_skill（17598B）；这批是 12-06~12-10 的 crossmodel 批次（S0 1647/2765、SkillOpt 1889/2752、Routed 1775/2761），与 12-19 formal 批次（S0 1607、SkillOpt 1888/2764）不同运行。
| rate | 61.2% | 69.6% | 65.8% | 79.8% | 80.6% | 78.0% |

（与 `for_review/incoming/20261216_codex/audit.json` `matched_ids` 一致；`results_crossmodel_appsplus.json → six_arm_common`。）

**排序**：Pro Evolved (80.6%) ≈ Pro S0 (79.8%) > Pro SkillOpt (78.0%)；GLM SkillOpt (69.6%) > GLM Routed (65.8%) > GLM S0 (61.2%)。同题下两个模型对 SkillOpt 的响应方向相反：GLM SkillOpt 比 S0 高 +8.4pp（GLM crossmodel 批次），Pro SkillOpt 比 S0 低 −1.8pp。

## 5. 为什么 Flash/Pro 能赢，GLM 差距在哪（APPS-Plus 口径）

1. **评测接口是首要因素。** Flash/Pro 用 D5 路由（fn-call 给 class/函数题），GLM 正式用 stdin harness（class 0/260 参考解通过）。因此：
   - Flash/Pro 的 class-Solution 通过率在 45–149/260 范围内，而 GLM 全系列 2–3/260——差异约 40pp 是接口，不是能力。
   - Flash Arm1 的 +87 题、Pro Evolved 的 +30 题（vs SkillOpt）几乎全部来自 class-Solution 的 fn-call 接口行为规则，不是算法知识。
   - Flash/Pro 的 107/205 题 NameError 是 D5 harness 对“只写 stdin 程序”的解的不可解标记；GLM 的 260 题等价于“全部不可解”。
2. **技能文本形态**：在 D5 下，Flash Arm1 的 4 节 3683B 技能中关键一节是 `I/O Contract`（Return vs print：写 class Solution 时直接 return，不写 input/print）；Pro Evolved 5 个 Phase 的 Phase 1 是 input parsing（Token-based）、Phase 3 是 output format，**不含算法模板**；GLM SkillOpt 17.6KB 有 10 段代码模板（Union-Find/Bitmask DP/二分…）。可见在 D5 下，“接口/格式规则”比算法模板更直接地解释了 Flash/Pro 的增益；GLM 用 stdin harness，SkillOpt 的算法模板反而有效（+10.2pp over S0 on 2474 stdin）。
3. **GLM 的缺口**：GLM 的 Evolver 线（S0→A0→P→AR1）在 stdin 子集 2474 题上 1725/1703/1605 vs SkillOpt 1885 → 差 −6.5pp（AR1−SkillOpt），而 class-Solution 上两者都是 2–3/260（无差）。→ 若给 GLM 换 D5 harness，按 Flash/Pro 的估计 class 题的通过率会升到 45–150/260（取决于 skill 是否写方法），但这只是**评估口径变化**，不是模型能力。
4. **同题下两模型对 SkillOpt 方向相反**（Pro SkillOpt −1.8pp vs S0；GLM SkillOpt +8.4pp vs S0，GLM crossmodel 批次）：同一 SkillOpt 方法在不同模型上效果不单调，说明“跨模型可迁移的获胜机制”目前没有；需要对每个 base model 重新做 D5-vs-stdin 口径与模型偏好的校准。

## 6. 对统一算法的含义（修正版；尚未验证，不得作为正式算法）

- 上一版 Unified v1 的 M1 “协议可行性预检”需要升级为 **接口路由器**：对每题按其 test_code 形态选 harness（stdin 用 stdin；stdin[0] 为 list 字面量且题面有带参函数/类签名 → fn-call，同 D5 的 `route` 规则）；**同一模型同一基准的所有臂必须用同一个路由器**。
- **不得**把 class-Solution 的 D5 分数与 stdin harness 的分数混在同一张表里（Flash/Pro 的表与 GLM 的表不可直接比较）。
- 在 D5 下，技能优化的直接杠杆是 I/O contract 规则（Flash Arm1 的 I/O Contract 一节）——它比算法模板更“可判定”；在 stdin 下（GLM），杠杆是算法模板（SkillOpt）与流程规则（Evolver）。
- 因此统一算法需要两个“模式”：`harness_mode = stdin | d5_route`，并按 harness 选择技能模板的侧重。

## 7. 证据缺口（APPS-Plus 部分）

| id | 缺口 | 影响 |
|---|---|---|
| G1 | Flash/Pro 的逐题回复文本未落盘（只有 hard/soft/fail_reason） | 不能对 Flash/Pro 的回答做 harness v2 重评或逐题失败原因分析 |
| G2 | Pro Evolved 最终技能与正式 run 的逐字节绑定只有 3525 字符的证据（无 prompt 哈希收据） | 技能身份为高置信但非收据 |
| G3 | Flash Arm1 的技能有两份（20261113 3567B 与 20261118 3683B）；正式是后者（round3 已更正） | 已处理；旧版仅作历史 |
| G4 | GLM 的 crossmodel 臂（12-06）与 formal 臂（12-19）不同批次（同名 skill 差 ∞ 种） | GLM 六臂共同 2667 的 GLM 臂用的是 crossmodel 批次，不是 12-19 formal 数 |
| G5 | Pro/Flash 的 S0 技能相同（`initial.md` 40c8886c…）且 GLM S0 相同 | 跨模型 S0 一致；但不同批次的采样不可比 |

---

## 附录 A：数学线（LiveMathBench）跨模型参考——**不是 APPS-Plus 获胜机制的正式证据**

以下全部来自 2026-12-16 起的 LiveMathBench 研究（Flash thinking ON / Pro thinking OFF，test106 k=3），仅供跨任务对照，**不得**用来说明 APPS-Plus 的获胜机制：

- Flash test106（k=3 mean pass@1）：S0 0.3553 → Evolver 0.4654 → SkillOpt 0.5252 → R(anti-override, 探索性) 0.5629。SkillOpt−S0 +16.98pp 中 **96% 来自 Meta 46 题**（Meta +52.2pp, Normal +1.7pp）；Evolver 增益 100%+ 来自 Meta（Normal −5.0pp）。
- Pro test106（k=3）：S0 0.2987 → SkillOpt 0.5283；Meta +47.8pp（88%）。
- 预算扫（Flash）：16K/32K/64K 下 SkillOpt−S0 = +10.1 / +17.0 / +15.7pp；截断只贡献 ~1.7pp。
- 重复采样：同技能 K=3 的 any-pass union（SkillOpt 70.8%）vs 4 技能 union（81.1%）；SkillOpt 失败的 31 题上 Evolver 只救回 3 题（独立预期 13）→ 技能互补不超过同技能重复采样多样性。
- Val53（k=3）：EvolverParent 0.4717 / P 0.4528 / AR1 0.4214 / AR2 0.4717 / R 0.5535（AR1/AR2 未晋升，见 memory）。

（详见 `results_crossmodel.json`、`out/meta_gain_decomp.json`、`tables/table_trunc.tex`、`tables/table_meta_gain.tex`。）

## 8. 补充（2026-12-28 总控复核后）：Flash 收益精确分解、Pro 两种口径、与 C0 的关系

> 脚本 `analysis_flash_decomp.py`（→ `results_flash_decomp.json`、`tables/table_flash_decomp.tex`）；与 `data/flash2765_arms.csv`、`data/pro2765_arms.csv` 逐题复算一致。**历史 Flash/Pro 获胜结果保留**（D5 口径）；本节只明确协议差异与收益来源，不改冻结分数。

### 8.1 Flash（D5，2765 题）：精确分解（a_only 救回 / b_only 回退）

| 对比 | class-Solution (260) | fn_style (31) | stdin (2474) | 合计 (2765) |
|---|---:|---:|---:|---:|
| **Evolved(Arm1) − S0** | **+87**（132 vs 45；88/1；+33.46pp，p=2.9e-25） | **0**（26 vs 26；2/2） | **−13**（1919 vs 1932；185/198；−0.53pp，p=.54） | **+74**（+2.68pp，CI[+1.16,+4.23]，p=8.0e-4） |
| **Evolved − SkillOpt** | **+104**（132 vs 28；105/1；+40.00pp，p=2.6e-30） | **+4**（26 vs 22；5/1；p=.22） | **+13**（1919 vs 1906；189/176；+0.53pp，p=.53） | **+121**（+4.38pp，CI[+2.82,+5.90]，p=3.3e-8） |
| **SkillOpt − S0**（反算） | **−17**（28 vs 45；a_only/b_only 7/24；p=.0033） | **−4**（22 vs 26；a_only/b_only 1/5；p=.22） | **−26**（1906 vs 1932；a_only/b_only 160/186；p=.18） | **−47**（−1.70pp；按 S0−SkillOpt 方向 +47，+1.70pp，CI[+0.36,+3.07]，p=.019） |

- “others”拆分：Evolved−S0 的 others = fn 0 + stdin −13 = −13（合计 +74 = class +87 + others −13 ✓）；Evolved−SkillOpt 的 others = fn +4 + stdin +13 = +17（+121 = +104 + 17 ✓）；SkillOpt−S0 的 others = fn −4 + stdin −26 = −30（−47 = −17 − 30 ✓）。
- **收益来源**：Flash 的历史获胜几乎全部来自 class-Solution（D5 fn-call 路由下，Arm1 的 `## I/O Contract` 规则让模型写 `class Solution` 并 return 裸值）；stdin 题上与 S0 无差（−13，p=.54），对 SkillOpt 只有 +13（p=.53，不显著）；fn_style 仅 31 题、差异不显著。
- **与 GLM（C0）的协议差异**：Flash 历史 = D5 路由（全部 291 道非 stdin 题走 fn-call）；GLM 历史正式 = 纯官方 stdin（该类 291 题参考解 0/291）。所以在同一个“类通过率”上 Flash 45–132/260 vs GLM 2–3/260（官方）→ **差距约 40pp 量级是协议造成的**，不能直接作为模型能力结论。若要与 GLM 同口径比较，Flash 需在新 C0 口径下重评/重现（见 `FLASH_UNIFIED_APPSPLUS_PREFLIGHT.md`）。

### 8.2 Pro：两种口径独立并报

| 口径 | n | S0 | Evolved | SkillOpt | Evolved−S0 | Evolved−SkillOpt | S0−SkillOpt |
|---|---:|---:|---:|---:|---|---|---|
| **三臂共同 2672** | 2672 | 2130 | 2151 | 2080 | +0.79pp（p=.28） | **+2.66pp** | −1.87pp |
| 两两（2689/2673/2688） | 2689 等 | 2143（n=2695 单臂） | 2162（n=2693 单臂） | 2101（n=2726 单臂） | +0.79pp（+21，n=2673，p=.28） | +2.79pp（+75，n=2689，CI[+1.38,+4.20]，p=1.5e-4） | +1.82pp（+49，n=2688，p=.015） |
| **六臂共同 2667** | 2667 | Pro 2128 | Pro 2149 | Pro 2079 | +21（+0.79pp） | +70（+2.62pp） | −49（−1.84pp） |

（六臂共同 2667 的 Pro 侧为 Pro S0 2128 / Evolved 2149 / SkillOpt 2079 → Evolved−SkillOpt = +70（+2.62pp）、Evolved−S0 = +21（+0.79pp）、SkillOpt−S0 = −49（−1.84pp）；**六臂**同时含 GLM 三臂：GLM s0 1632 / skillopt 1856 / routed 1754——GLM 为 12-06 crossmodel 批次，与 12-19 formal 不同，不与正式 GLM 数混用。）
- 三臂共同按题型（`results_flash_decomp.json → pro.by_kind_three_arm_common`）：Evolved−SkillOpt = class **+30**（149 vs 119）+ fn_style **+2**（23 vs 21）+ stdin **+39**（1979 vs 1940）= +71；Evolved−S0 = class +7 + fn 0 + stdin +14 = +21；S0−SkillOpt = class +23 + fn +2 + stdin +25 = +50。Pro 的 Evolved 相对 SkillOpt 的胜出主要在 stdin（+39）与 class（+30）——与 Flash 的 class 单一来源不同。
- 六臂共同的结论：Pro Evolved (2149) ≈ Pro S0 (2128) > Pro SkillOpt (2079)；GLM SkillOpt (1856) > GLM Routed (1754) > GLM S0 (1632)。

### 8.3 口径声明（写入论文的限制）

1. Flash 与 Pro 的历史结果全部是 **D5 判题口径**；GLM 正式结果是 **官方 stdin 口径**；GLM C0（`APPSPLUS_FINAL_MECHANISM_AND_COMPLEMENTARITY.md` §8）是另列的敏感性口径。三者在同一张表时必须标注协议。
2. 未从任何历史 Test 失败记录反向生成技能知识或规则文本；未修改任何冻结技能文件（哈希不变）。
3. Flash 的 2077/2003/1956 与 GLM 的 1607/1705/1728 不可直接比较；只有同协议同判题器的对比（如 C0 下 GLM 各臂；未来的 Flash C0 实验）才有意义。

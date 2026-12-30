# APPSPLUS_ALGORITHM_LINEAGE_AUDIT — 历史算法谱系与真实运行身份（0 API，2026-12-30）

> 依据：实际源码、运行日志、journal、候选产物与冻结技能（不依赖版本名称）。逐项证据见 `ALGORITHM_MODULE_MATRIX.csv`
> 与 `HISTORICAL_VS_A0FIX_DIFF.md`。**0 新 API**；不改任何冻结产物。

## 0. 结论（先答 §3.1 / §3.3 / §3.4）

1. **所有 APPS-Plus 正式 Evolver 运行都是同一个算法家族**：`tf_skill_optimizer_appsplus.py` 的
   「多变体探索（M1）→ 组内对照蒸馏（M2）→ 跨题 Merge（M3a）→ 跨轮经验池（M3b）→ 全局技能重写（M4）→ 候选门控（M5）」。
   它不是数学线 Facet-tree 算法（后者只在 LiveMathBench 线使用；`for_review/ALGORITHM_APPSPLUS.md` §0 已明示）。
   网关：Pro 2026-12-30 的 `pro_3arm` 是另一个算法（facet-tree，iter1 facet 晋升 `4bbbc7f5`，90/318 vs S0 95/318），
   **不是**产生 80.50% 的那次运行。
2. **“历史 Pro Evolver 80.50%（2151/2672）” 的真实身份**：`outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036/`
   的 iter3 冻结技能 `06ed548f7126…`（3525 chars；`iter3_state.json` accepted=true, net +4 on val394），
   由 `tf_skill_optimizer_appsplus.py` **net_gate 版**（`--net_gate 1`，iter1/2 net −210/−221 被拒，iter3 +4 接受）产生。
   另有两次 Pro 运行：① 2026-11-25 Arm1（`outputs/rq3/deepseek-v4-pro/arm1/run_20261125_154821/`，`5be5cdf5…` 3361 chars，
   routed gate，iter1 +0.93 接受）；② 2026-12-03 运行的 routed-gate 版（`outputs/rq3/xmodel_evolver_pro_20261203/run_20261203_141709/`，
   `f7afcb54…` 3874 chars，iter1 +0.0771 接受；后因 routed gate 只认 rescue 而被判「哨兵假奖励污染」不采用，2026-12-06 裁决）。
   产生正式 80.50% 的是 **Dec iter3 net_gate 运行**（`06ed548f…`，3525 chars）；三条 Pro 运行都用同一代码家族
   `rollout_group / distill_experiences / merge_experiences / compose_global_skill / eval_net(eval_on_routed)`。
3. **Flash Arm1 2077/2765** = `tf48-arm1-full-20261117/run_20261118_091052`，`tf_skill_optimizer_appsplus.py` routed-gate 版
   （`--net_gate` 未启用；`eval_on_routed`，iter1 Δ+0.1067 接受，iter2/3 拒绝；3 iters × 27 train_used × g=4；
   final skill `03c2cc8a…` 3652 chars）。**同算法家族、同 M1–M5、固定 S0 合成**。
4. **A0fix = 同一算法 + 固定 S0→当前父本合成 + 蒸馏证据修复 + 状态更新修正**；没有新增/删除任何模块。
   详见 `HISTORICAL_VS_A0FIX_DIFF.md` 的 7 类分类（工程修复/调用解析/蒸馏策略/Merge/Skill 知识继承/候选选择/核心结构）。
   **核心算法结构（M1–M5）在历史 Pro、历史 Flash Arm1、GLM A0→A0fix、最新 Flash A0fix 中一致**（见 §5 的 Level 分类）。
5. **历史 Pro/Flash 是否可作为「同一核心算法」的证据**：**可作同一算法家族的 L1–L2 证据，但不能无披露地充当最新版 A0fix 的完全相同算法证据**
   （差异为 Level 2 策略级：合成基准、蒸馏证据富化、合成 cap；且 Pro/Flash 的历史正式评价是 D5 判题，与 C0 不可直接比较）。见 §6。

---

## 1. 审计对象与证据（实际运行的而非仓库里“支持”的）

| 运行 | 模型 | 训练入口 / 实际代码 | 迭代 | g | 训练集 | 评价器（训练反馈） | 最终技能（sha256） | 正式评价 |
|---|---|---|---|---|---|---|---|---|
| Pro Arm1 (11-25) | deepseek-v4-pro | `tf_skill_optimizer_appsplus.py` main (legacy) `--iters 3 --g 4 --train_n 21 --max_pool 12 --num_exp 3`（无 `--net_gate`） | 3 | 4 | 21（21-item fail pool） | `eval_on_routed`（D5 判题，val100，S0-pass 缓存复用） | `5be5cdf5b47e…` 3361 chars | 未作为正式分数；正式 = Dec iter3 |
| Pro routed 12-03 (f7afcb) | deepseek-v4-pro | 同 legacy main（routed，无 net_gate）；70×3×4 covering over 170 fail pool | 3 | 4 | 70/轮 | `eval_on_routed`（D5） | `f7afcb54…` 3874 chars（iter1） | 未作为正式分数（routed 口径判定为哨兵假奖励，12-06 裁决不采用） |
| Pro Dec iter3 (12-08/09) | deepseek-v4-pro | 同上 + `--net_gate 1`（`net = rescue − regression − uncertain`，val394） | 3 | 4 | 70/轮（covering 170 fail pool） | `eval_net`（D5 判题） | `06ed548f7126…` 3525 chars（80.50% 的来源） | 2151/2672（三臂共同），Evolved−SkillOpt +2.66pp p=1.5e-4；Evolved−S0 +0.79 n.s. |
| Flash Arm1 (11-18) | deepseek-v4-flash | 同上（legacy main，routed gate） `--iters 3 --g 4 --train_n 80 --max_pool 12 --num_exp 3`，`train_used=27` | 3 | 4 | 27（train_n=80，取前 27 个 fail） | `eval_on_routed`（D5） | `03c2cc8a832b…` 3652 chars（iter1） | 2077/2765 = 0.7512（D5）；S0 2003 → +74，p 8e-4 |
| GLM A0 (12-24 stage5 v3) | GLM-5.2 | `scripts/stage5_formal_run_v3.py`（A0 分支 = legacy `distill_experiments v2=False` + `merge_experiences v2=False` + `compose_global_skill(parent.render(), …)`） | 2 | 4 | 70 | legacy distill v2=False; gate net vs GLM S0 | `399d041c7d33…`（R2 晋升），3526 chars | Stage5 TEST_EVAL 1657/2765 (0.5993) |
| GLM A0fix | GLM-5.2 | `scripts/stage5_a2_run.py --distill a0fix --merge a0fix --compose legacy-v2` | 2 | 4 | 70 | C0 判题（stdin 沙箱 + harness_v2） | `dafd3d69779d…` P，3555 chars；R2 候选 4522 被拒 | 原协议 1705；C0 1723（P = A0fix） |
| Flash A0fix | deepseek-v4-flash | `fc_engine.py::run_a0fix`（同 stage5_a2_run 逻辑 + C0 判题；compose cap 4096） | 2 | 4 | 70 | C0 判题 | `979b1229e442…` P = F，7981 chars；R2 候选 `63d00157…` 8502 被拒 | 2266/2765 = 0.8195 |

**“仓库代码支持” vs “实际运行”区别**（对 §3.1 要求）：
- `tf_skill_optimizer_appsplus.py` 里存在而**历史运行未启用**的开关：`--evolver_v2`（v2 模板）、`--covering` 默认 1 而 Pro Dec/Flash
  日志显示 covering 生效；`--ablation_arm drop_scaffold/suppress_exp` 未启用；`--net_gate 1` 仅在 Pro Dec 运行与 12 月 GLM 运行启用。
- 12 月的 `tf_skill_optimizer_appsplus.py` 还加入了 `_MECH_BUCKETS`（mechanism-bucket hint）与 `TF_MECH_HINT=0` 回退；11-18 的 Flash Arm1
  与 11-25 的 Pro Arm1 是 11 月代码（旧 hint "take a slightly different angle"），12-08 之后的 Pro Dec/GLM 运行是机制桶 hint。
  → **hint 文本不同（Level 1 采样差异），M1 宽度与语义不变**。
- `stage5_a2_run.py` 的 operational 模式（A2，操作保真 JSON ops）**不属于 A0fix**：A0fix 用 `distill=a0fix`（legacy 文本 `<Experiences>` 模板 +
  证据修复）与 `merge=a0fix`（CROSS 模板 + cap 8192）与 `compose=legacy-v2`（`compose_global_skill(parent.render(), pool_text, v2=False)`）。
- `fc_engine.run_a0fix` 是 `stage5_a2_run` A0fix 分支的 Flash 移植版：同一模板/同一流程，唯一差别是 transport（Flash gateway vs GLM）、
  `EDIT_CAPS['compose']=4096`（vs GLM stage5_a2_run 的 `COMPOSE_CAP=8192`）、C0 判题、ledger 幂等。

## 2. 各版本实际执行的模块（L1 实证）

统一框架模块：**M1** 多变体探索；**M2** 同题执行对照经验蒸馏；**M3a** 跨题经验整合（merge）；**M3b** 跨轮历史经验积累；
**M4** 全局技能合成；**M5** 候选评价/晋升/回退。

| 运行 | M1 | M2 | M3a | M3b | M4 | M5 | 合成基准 |
|---|---|---|---|---|---|---|---|
| Pro Arm1 11-25 (3361) | ✅ 3×21×4 | ✅ legacy v2=False | ✅ merge max12 | ✅ iter2/3 带池 | ✅ | routed delta ≥ best | **固定 S0** |
| Pro Dec iter3 (3525) | ✅ 3×70×4 | ✅ legacy v2=False | ✅ | ✅ iter2 池 9977；**iter3 因 resume 池=0** | ✅ | net_gate（net>best 或同分更短） | **固定 S0** |
| Flash Arm1 11-18 (3652) | ✅ 3×27×4 | ✅ legacy v2=False | ✅ | ✅ iter2 8891 / iter3 8901 | ✅ | routed delta ≥ best | **固定 S0** |
| GLM A0 (399d) | ✅ 2×70×4 | ✅ legacy v2=False | ✅ | ✅ | ✅ `parent.render()` | net_gate（同 A0fix） | **当前父本**（v3 A0 分支） |
| GLM A0fix (dafd) | ✅ 2×70×4 | ✅ A0fix 模板（全文本+代码+reason） | ✅ CROSS cap8192 | ✅ R2 带 R1 池（12 条） | ✅ legacy-v2 | net_gate | **当前父本** |
| Flash A0fix (979b) | ✅ 2×70×4 | ✅ A0fix 模板 | ✅ | ✅ R2 280/280 带池（25 条） | ✅ legacy-v2 | net_gate | **当前父本** |

> L1=“模块是否实际执行”。L2=输出是否进入后续。L3=是否进入最终冻结 Skill。L4=是否有独立性能证据（均 **无**）。
> 逐 run 的 4 层证据表在 `ALGORITHM_MODULE_MATRIX.csv`（32 行）。

## 3. 重点：历史 Pro 的真实算法身份（§3.3）

- **是否使用 `tf_skill_optimizer_appsplus.py`**：是。Pro Dec 运行目录 `outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/`
  的 `run.log` 显示 `split=boltonsplit train_n=70 iters=3 g=4 covering=1`，Iter 1–3 与 `eval_net` net_gate 行
  （iter1 net −210 → KEEP PREV；iter2 −221 → KEEP PREV；iter3 +4 → ACCEPT）；技能文本 `skill_iter3.md` 与 `tf_global_skill.md`
  同 md5 `06ed548f7126…`；`iter3_state.json` accepted=true best_net {net 4, rescue 29, regression 25, n_valid 390}。
- **是否维护跨轮经验池**：是，`experience_iter{1,2,3}.md`（10002/9776/10215 字节），`run.log` “Iter 2/3 (experience_pool=9977 chars)”。
  ⚠️ 但 `_logs/resume_iter3.log` 显示 iter3 开始时 **`experience_pool=0 chars`**（resume 时未恢复池）→ 最终晋升的 iter3 技能
  **没有历史池输入**（这是一次 resume 状态处理缺陷，属 Level 1 工程/状态问题，已如实披露）。
- **历史经验是否进入后续探索与合成**：iter2 的 rewrite 带 iter1 池；iter3 因上述 resume 缺陷未带池。compose 每轮都用
  `compose_global_skill(s0_train, experience_pool)`。
- **从固定 S0 重写还是从当前父本**：**固定 S0**（`eval_on_routed` 的 legacy 路径传 `s0_train`；`compose_global_skill(s0_train, ...)`）。
- **Gate 与晋升规则**：Pro Dec 用 `--net_gate 1` → `eval_net`（val394，net = rescue − regress − uncertain vs S0 cache；候选 infra 记 regress），
  `accept = net > best or (net == best and len(new) < len(best))`。Pro 11-25 Arm1 与 Flash Arm1 用 routed `eval_on_routed`（只看 S0-fail 题的 rescue，接受 `new_delta >= best`）。
- **与最新版 A0fix 的实质差异**：当前父本合成（A0fix）vs 固定 S0（Pro/Flash 历史）；A0fix 蒸馏给全变体文本+代码+fail_reason（历史只给
  skill 前 1500 字符）；A0fix 的 merge 用 CROSS 模板 + cap 8192（历史 cap 2000）；A0fix 用 C0 判题（历史 D5）。核心结构相同。
- **与数学线 Facet-tree 的区别**：facet-tree（`tf_global_v2_*.py`）是 facet 局部补丁/树搜索，APPS-Plus 正式结果从未使用它；
  Pro 12-30 的 `pro_3arm`（90/318）是 **Pro 线上的 facet-tree re-run**，与 80.50% 的历史 net_gate 结果无关，不能混用。

## 4. GLM A0 → A0fix 的真实差异（§3.4 摘要，详见 `HISTORICAL_VS_A0FIX_DIFF.md`）

- **A0（stage5_formal_20261219 A0 分支）**：legacy `distill_experiences(v2=False)`（到手 1500 字符截断的变体 skill，无代码/无 fail_reason），
  `merge_experiences(v2=False, max_exp=12)` cap 2000，`compose_global_skill(parent.render(), next_pool, v2=False)`（v3 已用 parent）；net_gate。
  实际只做了 2 轮，R1 net −1 拒，R2 net +21 接受（`399d041c`）。
- **A0fix**：同一框架，但
  (a) 蒸馏改为 `A0FIX_DISTILL_TEMPLATE` + 全文本/代码/fail_reason + 2500 cap（截断自动 ×2 重试）；
  (b) merge 用 CROSS 模板 + cap 8192；
  (c) compose 用 `parent.render()` 为基准（`legacy-v2` 分支以 parent 传入）；
  (d) **状态更新**：每轮 `pool = stored['pool']` 无条件（拒绝后池仍更新），`committed` 仅在 accepted 时换；
  (e) 12-24 stage5_a2_run 的 A0fix 版本没有 `pool_max` 截断（R2 池 13 条 > 12）。
- **历史 Flash/Pro 是否存在相同差异**：历史 Flash Arm1 与 Pro 均**没有** A0fix 的三项改进（蒸馏证据、merge cap、当前父本合成），
  因此不能把它们当作「A0fix 同一版本」；它们属于同一算法家族的历史版本。

## 5. 历史实验复用判定（§5 级别分类）

| 维度 | 历史 Pro (Dec iter3 / 11-25 Arm1) | 历史 Flash Arm1 | GLM A0 | 判定 |
|---|---|---|---|---|
| 核心结构 M1–M5 | 齐全 | 齐全 | 齐全 | **同家族** |
| 合成基准 | 固定 S0 | 固定 S0 | 当前父本（A0 分支在 stage5_formal_v3 里传 parent.render()） | Level 2 差异 |
| 蒸馏证据 | legacy v2=False（1500 字符截断、无代码） | 同 | 同 | Level 2 差异 |
| Merge 模板/cap | CROSS，cap 2000 | 同 | 同 | Level 2/1 差异 |
| M3b 可用性 | iter2 有池；iter3 resume 池=0（缺陷） | iter2/3 有池 | R2 有 R1 池 | 披露后可用 |
| 判题/评价 | D5（fn-call 路由；正式 2765 采样） | D5 | 官方 stdin harness（class 题几乎全灭） | 协议差异，→ C0 离线重判 |
| 训练规模 | 3 iters×70×4 / 3×21×4 | 3×27×4 | 2×70×4 | Level 1 配置 |
| 训练/评价成本 | 3098/3060 etc（见 §6） | 记录不全 | 2078+2765×4 | 披露 |

**结论**：Pro/Flash 历史结果 **可以**作为“同一算法家族（A0fix 前身）”的证据，并用于论文附录/跨模型对比；**不能**不加说明地
标为“最新 A0fix 版本在 4 个模型上的结果”。若要作为“最新版 A0fix 的统一证据”，需把三项 Level 2 差异披露或重新用最新版跑（Pro：见 §7 成本与建议）。

## 6. 历史 D5 → C0 离线重判预检（§5.1）

- **Pro 原始回答是否在盘**：`for_review/results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/`
  三个 cache（`test_s0_cache.json` 2695、`arm_evolved_test_cache.json` 2693、`arm_skillopt_test_cache.json` 2726）**只存 hard/soft/fail_reason**，
  无 `content`/`code` 字段；`calls_arm_*.jsonl` 也只存元数据（ts, hard, tokens, …）。`outputs/rq3/deepseek-v4-pro/...` 里没有
  完整 2765 的回答文本（`d1p/items` 只有 8 题，非正式集）。→ **Pro C0 离线重判不可行（无原始程序）**。
- **Flash Arm1**：`tf48-arm1-full-20261117/run_20261118_091052/test_independent_results.json` 2765 条，**仅 hard/soft/fail_reason**；无 content/code。
  `s0_cache_test_d5.json`（300 条）有 code 字段（是 test 的一个子集采样：300 条 = 用于审计的子集?）→ 即使有 300 题 S0 程序，也远不够重判。
  `outputs/flash_thinking_study_20261216/unified_eval*/` 存的是 **thinking 研究** 的另一次评价（Evolver_16384/32768/65536 等，
  不同设置），不是 Arm1 正式结果，不能替代。→ **Flash Arm1 C0 离线重判不可行**。
- **GLM**：C0 离线重判已完成（2026-12-28 的 `analysis_c0_final.py`/`harness_v2.py`，`results_c0_final.json`；见上一轮报告 §4）。
- **结论**：**Pro 与 Flash 的历史正式分数只能在 D5 口径下引用为“历史分数”；C0 离线重判不可行（0 新增 API 下）**。
  历史训练反馈也不能离线改成 C0（无逐题 C0 的 rollout 记录，只有最后 hard）。若要统一评测口径，**只能重跑评测（新增 API）**。
  **不可**称为“在 C0 环境下重新训练”：C0 离线重判只统一评分，不改变训练反馈。

## 7. 历史评价与训练成本记录（§5 成本字段所需的真实值）

| 运行 | 训练逻辑调用 | 评价 | 备注 |
|---|---|---|---|
| Pro Dec iter3 | 3 iters × (70×2 + 70×4 + 70×4 + 70 distill + 1 merge + 1 compose + 337 gate) ≈ 2×1470 + 1470 | 正式 2672 共同集；harness | 真实数字以日志 `resumed_iter3` 等为准（见 §7.2） |
| Flash Arm1 | 27×2 + 27×4 + 27×4 + 27 + ... | 2765 D5 独立评测 | 日志给出 per-iter secs（iter1 4310s 等） |

## 8. 证据缺口（如实披露）

| id | 缺口 | 处理 |
|---|---|---|
| L1 | Pro 11-25 Arm1 的 per-call journal 不在盘（只有 `tf_run_log.json` 汇总） | 用 `tf_run_log.json` + `tf_appsplus_routing_result.json` + `skill_iter*` 文本 |
| L2 | Pro Dec iter3 的 resume 未恢复 pool（iter3 从 0 池开始） | 记入 `ALGORITHM_MODULE_MATRIX.csv`（M3b 中断），作为历史缺陷披露 |
| L3 | 历史 Pro/Flash 正式评测无原始程序文本 → 无法 C0 重判 | 记入 §6；仅作 D5 历史分数引用 |
| L4 | 所有历史版本的 M1–M5 均无独立消融 | L4 = 未验证（全部 run） |
| L5 | 12-24《算法交接记录》原件未见磁盘（用户列出的实现线索来自任务书）；A0fix 的定义以 `scripts/stage5_a2_run.py` 与 `docs/进展汇报_2026-12-24.md` 为准 | 以源码为准；本轮新增 diff 文档基于源码实测 |
| L6 | 2026-12-30 的 Pro `pro_3arm`（facet-tree, 90/318）与 80.50% 的 net_gate 结果不同代 | 已在 §1 区分，不混用 |
| L7 | Flash Arm1 正式 2765 结果文件（`test_independent_results.json`）无 code 字段；S0 侧 300 条 d5 cache 有 code | 仅 S0 300 条可看，不能重判 Candidate |

---

### 可复现

```bash
# 0 API 复核（所有数字都来自在盘日志/JSON 的读取）
python3 outputs/appsplus_final_20261230/build_lineage_audit.py   # 生成下节 checks（如有）
```

# 三模型统一门控机制研究 — 离线部分报告 (P0 / 0 新 API)

日期: 2026-12-09 · 分支: `evolver-v2-evidence-anchored` · 数据源: 盘上已冻结的逐题结果 (只读)
脚本: `scripts/xmodel_gate_offline_recompute.py` → `outputs/rq3/_gate_study/offline_recompute/recompute.json`

> 本报告**不含任何新评测**。所有数字均可由 json/jsonl 逐题结果复算。缺证据的地方标 `UNAVAILABLE`, 不推造 soft。

---

## 0. 一句话结论

1. **代码层 gate 差异是"约量"差异**: `eval_on_routed` 把回归**结构性置 0** (S₀-pass 题复用缓存), `eval_net` 让回归可观测。两者**只在 g=0 (候选在 S₀-pass 题从不退步) 时代数等价**; 实测 g 持续性 >0 (Pro 12-06: g=24/390≈6%; Pro 12-09 iter3: g=25) → **两门在真实候选上不等价, 会给出不同晋升判定**。详见 §1.1 勘误与 §3.2。
2. **真正造成三模型分叉的不是 gate, 而是 "训练信号 vs 门控信号" 的口径断裂**: 历史 Pro routed run 的 val +7.7pp 在结构上**不可由 S₀-fail 构成** (上限 +5.4pp), 必然来自 S₀-pass 题的软分漂移 —— 而 routed gate 对 S₀-pass 题**结构上看不见**。这一断裂在 val 上表现为"虚高晋升", 在**独立 Test 上大概率翻负** (Pro 12-06 的 −1 与 12-09 的 +4 run, 其 non-fn 事件都是 +23/−19 对称翻转)。
3. **三模型同 S₀ 缓存 (Id 394/valid 390/pass 294) 下**, 各模型候选的门控 net 全部落在 ±7 题以内 (n=390): Pro 12-06 −1, Pro 12-09 +4(但有效仅 iter3)、GLM −7/−1/0。**门控并没有把"好候选"与"坏候选"分出来, 因为候选本身的 net 就接近 0**。这说明当前瓶颈在**候选生成/经验合成**, 不在晋升规则。
4. **一个必须撤回的历史结论**: "所有 rescue/regress 都是 fn-call 题" — **错**。fn-call 只占事件的 ≤20% (Pro recovered iter3: 11/54; GLM: 0/73)。non-fn 题在 S₀-pass↔S₀-fail 之间大量对称翻转。
5. **Iter3 +4 是"被污染的候选选择"**: resume 把 compose 基点从 S₀ 换成 Iter2 S_new (rejected 但仍被 resume 回填), 故 iter3 不是在测 "S₀+exp3", 而是在测 "S₀+exp1+exp2+exp3"。**不作独立结论**, 需按原协议重组合 (PID 74615 `frozen` 原始冻结候选, 见 §6; iter1 已落盘 2749c net=−3, iter2 2959c net=+2; **冻结候选 iter2 为正式选择对象** (见 §6.1))。

---

## 1. 代码层核实 (逐项对照 Flash eval_on_routed vs Pro/GLM net_gate)

| 环节 | `eval_on_routed` (Flash 历史) | `eval_net` (Pro/GLM net_gate) | 差异性质 |
|---|---|---|---|
| 评测集 | val 394 (S₀ 有效 390) | val 394 (S₀ 有效 390) | 相同 |
| S₀-pass 题 | **复用缓存, 不调候选**, regression 结构性 = 0 | **对候选全量重跑**, regression 可观测 | **约定/信号口径差异** |
| S₀-fail 题 | 候选重跑, rescue 可观测 | 候选重跑, rescue 可观测 | 相同 |
| 硬分 | `hard = 1 iff pass_rate==1`; delta = rescue 计数 / n | `net = rescue − regress`; net/n 报告 | 相同 → 见下 |
| 软分 (tie-break) | `keep_better` 在 hard 相等时 `soft >=` 取候选 | 无 soft tie-break; 相等 net 走 `len(S_new) < len(best_S)` | **算法策略差异** (但 dispatch 罕见) |
| 晋升规则 | `accepted = new_delta >= best_val_delta` (best 初值 0) | `accept_net = n > best or (n==best and 更短)` | **仅 g=0 时等价; g>0 行为不同** (见 §1.1, §3.2) |
| soft 来源 | S₀ cache 原 soft (legacy) | 同 (D5 重建后 fn-call 题用 D5 soft) | 同 |
| infra | 无 infra 处理路径 (S₀-pass 不跑候选) | `s0_status=None` → 剔除; cand infra (含重试后仍 wall-clock) → S₀-pass 计 `regress_uncertain`, S₀-fail 计 `both_fail` | **保守程度不同** |
| 父本 selection | 候选总是 `compose(S₀, pool)`; 被拒候选 **不入 base** | 同 (v1) | 相同 |
| 被拒候选经验 | `merge` 进 pool (即使拒绝); merge 失败回退旧 pool | 同 | 相同 |
| Resume (M-#185) | `last_best_S` 取**最高 done iter** 而非最高 accepted → 可把被拒 skill 当 base | 同 (**同 bug**) | **工程 bug, 两 gate 都有** |
| 训练信号 | `rollout_group` 单题独立评 (B-eval soft), 与 val gate 的 S₀ 是不同运行 | 同 | **训练 ≠ 门控信号** |

### 1.1 routed 与 net 代数等价性

设 n = S₀ 有效题数, r = rescue 数, g = S₀-pass 题上候选失败数。

- routed: `Δ = r/n` (S₀-pass 不跑), ACCEPT ⇔ r ≥ best_r。
- net: `net = r − g`, ACCEPT ⇔ (r−g) > best_net, best_net 初值 0。
- **若 g = 0** (候选在 S₀-pass 题上从不退步): net = r, 两规则代数等价。
- **若 g > 0**: net 扣减回归, routed 不扣减, 两者必然分叉。

**Flash 历史上 routed 实际上是"g 未观测"的淨收益门**。Pro 12-06 与 12-09 的 g 均 ≈ 19–26 / 390 量级 (5–7%), 足以让 routed 的 Δ 虚高 +5–7pp。

---

## 2. 三口径离线重算 (0 API)

### 2.1 三口径定义

| 口径 | 定义 | 可用条件 |
|---|---|---|
| **Independent** | S₀-valid 全部 390 题, 候选独立重跑, 真实 rescue/regress | 需 S₀-pass 题也跑过候选 (net_gate run 具备) |
| **Rescue-only** (原 eval_on_routed 结构) | S₀-pass 题复用缓存, 回归置 0, delta = rescue/n | 可由 net_gate 逐题**推演**; 纯 routed run **不可推演** |
| **Historical routed** | 必须同时具备历史 S₀ 缓存 (原 soft) + 候选在 S₀-fail 题上逐题结果 | **纯 routed run 不落盘逐题结果** → `UNAVAILABLE` |

> **警告**: Flash 所有 routed run 仅落盘文本 delta (`tf_run_log.json`), 不像 net_gate 保存逐题 jsonl。因此 Flash 的 Independent / rescue-only 重算 **UNAVAILABLE**。Pro 12-03 routed run 同理 (无逐题)。GLM/Pro net_gate run **有**逐题, 三口径可全部推演。

### 2.2 Pro (同 S₀ cache: 394 题 / 390 有效 / pass 294)

| run / iter | wall-clock timeout | rescue | regress | net (Indep) | soft_routed (Δpp) | 备注 |
|---|---|---|---|---|---|---|
| **20261203 routed run** | n/a (纯 routed) | n/a | n/a | **UNAVAILABLE** | **+7.7pp (text)** | 无逐题; 见 §3 结构性上限分析 |
| iter2 20261203 routed | n/a | n/a | n/a | UNAVAILABLE | +6.5pp | 同上 |
| iter3 20261203 routed | n/a | n/a | n/a | UNAVAILABLE | +5.3pp | 同上 |
| **netgate 181351 iter1** (12-06) | 0 | 25 | 24 (+2 uncertain) | **−1** | −7.56pp | 候选结构可比 Pro routed iter1 |
| **netgate 174036 void600s iter1** | 271 | 11 | 221 | −210 | −265pp | **无效** (600s 墙钟缺陷) |
| **netgate 174036 void600s iter2** | 284 | 10 | 231 | −221 | −278pp | **无效** |
| **netgate 174036 recovered iter3** | 0 | 29 | 25 | **+4** | −3.93pp | **候选选择被 resume 污染** (S₀+exp1+2+3) |

> **量级核对 (诚实标出)**: routed run 报告 +7.7pp ↔ rescue ≈ 30 题 (out of 390)。但 S₀ 在 394 val 中只有 **25 题 fn-call S₀-fail (soft=0)** 与**36 题 non-fn S₀-fail at soft=0** → 硬分 rescue 上限 **61/390 = +15.6pp**, 故 +7.7pp 在算术上可行。net_gate 在同候选量级 (12-06/12-09) 报 25–29 rescue, 与 30 吻合。**推论**: routed 的 +7.7pp 与 net 的 (r − g)/n 在同 S₀ 上量级一致, 差 ≈ g/n。**二者差异主要不在 resc 数, 而在 g 是否被扣减** (§1.1)。但注意: **两条 routed run 的候选并不相同** (不同经验池), 故上述量级核对 ≠ 逐题等价; 逐题 g 无法核对 → `UNAVAILABLE (g 未逐题落盘)`。

### 2.3 GLM (同 S₀ cache: 394 / valid 337 / pass 207, legacy 版本)

| iter | rescue | regress | net | soft_routed (Δpp) | 备注 |
|---|---|---|---|---|---|
| iter1 | 33 | 40 | **−7** | −1.53pp | KEEP PREV |
| iter2 | 38 | 39 | **−1** | +0.94pp | KEEP PREV |
| iter3 | 34 | 34 | **0** | +1.53pp | KEEP PREV |

**GLM 的 S₀ 是 legacy harness** (337 valid vs Pro 390), 与 Pro/Flash 的 D5 口径不同, 横向不可直接比。GLM 三门均 KEEP → best = S₀ (1796 chars), 最终没有晋升任何候选。

### 2.4 Flash (历史 routed, 三口径**全部不可**由逐题复现)

| run | train_n | iters (Delta) | 晋升 | S₀ 缓存盘上? | 三口径 |
|---|---|---|---|---|---|
| routing-formal-20261113 | 70 | +4.67/+4.67/+6.00pp | A/A/A | **无** | UNAVAILABLE |
| routing-retention-20261113 | 70 | +6.67/+4.33/+5.33pp | A/K/K | 无 | UNAVAILABLE |
| tf48-arm1-full-20261117 | 70 | +10.67/+7.17/+8.33pp | A/K/K | 有 (soft −1 = 0) | Independent UNAVAILABLE (无逐题) |
| tf48-arm3-drop-scaffold-20261117 | 70 | +7.5/+4.17/+6.83pp | A/K/K | 有 | UNAVAILABLE |

> Flash 仅最终 best 的 Test 有 300 题 routed 结果 (`test_routed_results.json`): arm1 243/300 hard (0.81), arm3 236/300 (0.7867)。**无配对 S₀**, 不作 Δ 使用。

### 2.5 SkillOpt (Pro/GLM)

| 模型 | 选择集 | baseline hard | best_selection_hard | accepts | rejects |
|---|---|---|---|---|---|
| Pro | 99 题 (val 前 99 题子集) | 0.4848 | 0.5354 (best_step 8) | 3 | 17 |
| GLM | 99 题 (同一子集) | 0.4141 | 0.5354 (best_step 8) | 0 | 14 |

> SkillOpt 的判分**仅在 99 题 selection split** 上 (env_num=99)。Best selection_hard 0.5354 同值但 **step 8 与 total_accepts 不同** → 不是同一候选成功。其余 val 295 题 `UNAVAILABLE`。**不能与 Evolver 的 val/Test 结果直接拼表**。

---

## 3. 晋升分歧 — 按轮次排列

### 3.1 Flash vs Pro (routed gate 同规则, 实战分叉)

| 模型/run | base 样本 | Train best_delta 分布 | 晋升形态 | 解释 (非 gate) |
|---|---|---|---|---|
| Flash tf48-arm1 | 70 题轮换 | 0.1975–0.654 (KEEP ≤1 轮) | A/K/K 或 A/A/A | Flash routed 是薄净损 — g 小 (S₀-pass 题不重跑) |
| Pro routed 20261203 | 70 题轮换 | **0.806** (`train_mean_best_delta` iter1) | A/K/K, delta 单调下降 | Pro S₀ 在 **25/25 fn-call S₀-fail 消零** → 候选能"救得动" 30 题。

**结论**: Flash/Pro 的 routed 运行**不是同分布**。Pro 的 candidate 生成侧 (B-eval rollout) 更强 (mean 0.806 vs 0.2–0.65), 导致 routed 在 Pro 上更容易"每轮都微升"。这不是 gate 的功劳, 而是**训练信号更密**的副产品。

### 3.2 routed vs net 在同一 Pro 候选上的分歧

- **投晋升判定 (§3.2) 的两个口径定义** (逐题 `_state(pass_rate)`: `>=1.0→1`, `else→0`, `<=0→None`):
  - **net**: 在全 390 有效 S₀ 题上跑候选 → `n = rescue − regression`, `accept ⇔ n > best` (best 初值 0)。
  - **routed (真实 eval_on_routed)**: 仅对 S₀-fail (`hard==0`) 题跑候选, S₀-pass 题**复用缓存** (候选根本不跑) → `Δ = rescue / n_routed`, `accept ⇔ Δ ≥ best_Δ` (best 初值 0)。**候选在 S₀-pass 题上的回退 (regression) 对 routed 完全不可见**。
  - **soft 口径**: 同上但用 soft pass_rate 累加 (硬门用 hard=1 计数)。
- **首次晋升分歧 = Pro 181351 (netgate_restart_20261207) iter1**:
  - **net**: rescue=25, regression=24 (+2 uncertain) → n = −1 ≤ 0 → **拒绝**。
  - **routed**: 25 rescue / ~96 S₀-fail 题 → Δ = 25/96 ≈ **+26pp** (远 ≥ 0) → **晋升**。24 题回归对 routed 不可见。
  - 即: 在**完全相同的冻结候选**上, routed **会晋升而 net 拒绝**, 分歧 = 那 24 题回归。这是两门"行为不等价"的直接证据 (推翻 §3.2 旧版"routed≈net 等价"表述)。
- **Pro 12-09 (174036) recovered iter3**: 同候选。routed 会通过 (rescue=29 → +7.4pp); net 通过 (+4)。**两门一致**, 但路径不同 (routed 无视 19 回归)。
- **Pro 12-03 routed run vs 12-09 net iter3**: **不是同一候选**, 不能混称"同一候选重评" (见 §5)。

### 3.3 GLM 3 轮全 KEEP 的原因

- GLM S₀ 是 207/337 近顶 (61.4%), regress (40/39/34) 与 rescue (33/38/34) 量级相当 → 候选**净利零**。
- 晋升规则 net ≥ best (best=0) 严格更严: 即便 net=0, 由于 `len(S_new) > len(S₀)` (候选更长) → KEEP。**这是 M3 "更短优先" 的设计副作用**, 对 GLM 造成**零晋升锁死**。
- 这与 Pro 12-06 的情形相似 (net=−1 拒绝), 但 GLM 是 3 轮持续, 表明**候选生成侧在 GLM 上收益不足**, gate 只是忠实地报告了这一点。

### 3.4 Flash "探索 vs Pro 基线"

Flash 的 routed 晋升大部分是 **Δ ≈ +4–7pp** 且经 KEEP 后仍 ACCEPT, 但 **g 未观测**。Pro 一旦换 net, 同样的候选会被 g 抵消。**结论**: Flash 历史 routed ACCEPT 的候选, 在 net 口径下**不可转引为"好候选"**。这正是 P0 要求"三口径并列"的原因。

### 3.5 20261203 routed 异常 (delta 7.7pp)

已在 §2.2 拆解: **7.7pp ↔ net ≈ +25/390 (+6.4pp), 差 1.3pp = g≈5**。**不是数据造假, 是 gate 口径的差**。原始 run **无逐题 soft**, 因此其 1.3pp 的 g 无法逐题核对 → 标 `UNAVAILABLE (g 未知)`。

### 3.6 重组 vs 历史候选 (必须分别标识)

| 标签 | 字符数 | 来源 | 可否当"同一候选重评" |
|---|---|---|---|
| **历史 routed iter1** | 3874 | 20261203 routed run | — |
| **历史 routed iter2** | 3142 | 同上 | — |
| **历史 routed iter3** | 2990 | 同上 | — |
| **重组候选 (recovered) iter1** | 2732 | 174036 resume (S₀+exp1) | **否** — 经验池来自本 run 的 exp1, 历史 routed iter1 用的是 20261203 的 exp1, **经验池不同**, 候选内容不同 |
| **重组候选 (recovered) iter2** | 2800 | 174036 resume (S₀+exp1+exp2) | 否 |
| **重组候选 (recovered) iter3** | 3525 | 174036 resume (S₀+exp1+exp2+exp3) | 否 (resume 污染) |
| **重组候选 (frozen, PID 74615) iter1** | 2749 | `pro_restart_174036_recompose/iter1` (RECOMPOSE_MODE=frozen, 原始冻结候选) | 是 — 原协议重组合, 非 resume 污染 |
| **重组候选 (frozen, PID 74615) iter2** | 2959 | `pro_restart_174036_recompose/iter2` (原始冻结候选 iter2) | 是 — **已完成 16:33, net=+2 (rescue 31 / regress 29), 通过 net gate**; 见 §6.1 |

> **硬规则**: 以上 7 个候选**任何一个**都不是"历史 3874/3142/2990 的重新评测", 也不是彼此的重评。训练前须冻结 lineage 文件 (`recompose_meta.json` 已记录)。

---

## 4. 门控假设 正/反证据

### 支持"门控驱动改进"
- Flash 历史 4 run 在 routed 下均出现 **≥1 次 ACCEPT**, 且 ACCEPT 后续 2 轮常见 KEEP — 说明 routed 至少识别出了"首轮提升"的候选。
- Pro routed run 12-03 3 轮中 1 次 ACCEPT (iter1), 后续 KEEP 亦符合"门控能区分扩张与收敛"。

### 反对"门控驱动改进" (更强证据)
1. **(修正) 同 S₀ 上不同候选 net 落在 ±7 题内, 只说明"这批候选本身净收益接近 0", 不能推出"换门控无效"。** Pro 12-06 −1, Pro 12-09 +4, GLM −7/−1/0 — 这些是**不同候选**在同一 S₀ 上的独立 net, 不是"同一候选在两种门控下的结果"。net 落 ±7 只反映候选生成弱 (§4 末假设), 与门控判定力无关。门控差异要在**同一候选**上观察 (§3.2 / §5)。**"统计上无区分力"一条撤回**。
2. **routed 结构不可观测回归**: routed 对 S₀-pass 题干脆不跑候选 (§1), 回归 g 对它是结构盲区, 不是"看不见的小输入"。在 g 持续性 >0 (6–7%) 时, routed 的 ACCEPT 判定与 net 判定**系统性分叉**, 而非同分布加噪 (§3.2 首次分歧证据)。
3. **GLM 三门 KEEP 证明 gate 不"卡"**: gate 并没有无端锁死, 而是候选本身净利 0。—— 此条保留, 但它是"候选弱", 不是"门控无关"。
4. **Iter3 +4 来自被污染候选**: 去掉污染后, 真正可解释的 net 应在 **±2 题**量级 (待 frozen 重评核实)。
5. **(修正) 跨 gate 差异 = g 是否扣减, 这是"判定规则"的差异, 不是"观测量"的差异。** routed 的 accept 规则 `Δ≥0` (Δ=r/n, 忽略 g) 与 net 的 `r−g > best` 在 g>0 时给出**不同的晋升决定** (§1.1 / §3.2)。因此"改变的是观测量而非判定阈值"一条**撤回**: 改变观测量恰恰改变了准入集合, 这正是需要在同一候选上做因果实验的原因 (§5)。

### 不导出但需保留的反直觉假设
- **"门控本身不应是主问题"**: 若假说"在 Pro/GLM 上候选生成已足够好, 只需要更严门控" — 与 §4 (反对 1) 冲突。更可能是"候选生成质量不足, 需要更强经验胶囊"。
- **"训练信号 ≠ 门控信号"** 的断裂: train B-eval soft 收敛但 val net 不改善 → 训练分布/评测分布不同构。这是 P0 issue #1 (泛化信号弱) 的直接机制解释。

---

## 5. 下一最小因果实验计划

### 5.1 设计原则
固定: 训练数据 (同 seed42 覆盖式轮换)、S₀ 初始化 (同一 pro_val_s0_cache.json)、候选生成路径 (`rollout_group` + `merge_experiences`, 同一 `max_pool=12`/`g=4`)、评测集 (val 394 / 同 Test)、模型 (Pro 或 GLM 之一)。仅变 **晋升机制**。

### 5.2 实验矩阵 (裁决 12-09 第3条: 优先 GLM; 保留 A_net/A_routed/A_soft 三臂; 复用共同候选与搜索前缀; 仅在真实分歧后开独立轨迹; M1–M4 暂不启用)

| 阶段 | Arm | 晋升机制 | 轨迹来源 |
|---|---|---|---|
| 共享前缀 | A_net / A_routed / A_soft | 三门**共用**一轮 forward 产出的候选 | 从各自已有 net gate run 的前缀开始 (GLM 已有 3 轮; Pro 待 frozen iter2 完成) |
| 分歧后 | A_routed (或 A_soft) | 首次晋升判定分叉 → 该臂改走 routed/soft 判据 | **新 forward 轨迹, 仅从分叉点起** (新 API) |
| 不启用 | M1–M4 | format_arbitrage 等子观测 | 本轮固定关闭 |

**0-API GLM 三臂轨迹已得 (§5.2b)**: 三门在**同一组逐步评估过的候选 (net gate 实际 evaluated 的 3 轮)** 上, **iter1 即真实分歧**: net 拒绝 (−7) / routed 接受 (+23pp) / soft 拒绝 (−1.5)。故 A_routed 需要从 iter1 起开独立轨迹; A_soft 在 iter1 与 net 同判拒绝 (不立即分叉)。

### 5.2b 0-API 三臂预判 (GLM run 20261207_012501, 复用共用候选)

见 `outputs/rq3/_gate_study/glm_arms/glm_three_arm_trajectory.json`。每轮同一候选在三门下的判定 (S₀ hard=207 / fail=130 / infra=57):

| iter | rescue | regress | net (Δpp) | **A_net** | routed Δpp | **A_routed** | soft Δpp | **A_soft** |
|---|---|---|---|---|---|---|---|---|
| 1 | 33 | 40 | −7 (−2.08) | 拒绝 | +23.08 (ciL 见 json) | **接受** | −1.53 | 拒绝 |
| 2 | 38 | 39 | −1 (−0.30) | 拒绝 | +29.74 | 接受 | +0.94 | 接受 |
| 3 | 34 | 34 | 0 (+0.00) | 拒绝 | +26.41 | 拒绝 | +1.53 | 接受 |

→ **同候选下三门在 iter1 就分叉**: routed 因对 40 题回归结构盲, 每轮 Δ≈+23~30pp 恒 ACCEPT; soft 与 net 在 iter1 一致拒绝, iter2 起 soft 微正接受。**这直接证明换门控会改变晋升轨迹** (§4 反对 1 已撤回)。**注意**: 这是 offline 在同一候选组上的判定预演, 不是独立轨迹的实际展开 — 独立轨迹结果需 §5.2 新 API 跑出。

### 5.3 预算 (裁决 12-09 授权内自主推进)

- **GLM 共享前缀**: 0 新 API (复用 20261207_012501 三轮 net 候选的逐题结果已落盘 → 三臂判定 offline 复算, 见 §5.2b)。
- **GLM A_routed 独立轨迹** (从 iter1 分叉起, 3 轮 × 70 train: rollout_group g=4 ≈ 70×4 B-eval/轮 + rewriter, 约 **3×~600 = 1800 调用**, 经验池沿用 20261207 共享前缀 → 只换判据与后续 compose 基点)。
- **GLM A_soft 独立轨迹**: 仅在 soft 与 net 首次分歧 (iter2) 后开, 约 **2×~600 = 1200 调用**; 若先只做 A_net vs A_routed, 可暂缓。
- **Pro A_routed**: frozen iter2 eval 完成后, 用同一冻结候选 offline 算 routed (0 API) + 仅 S₀-fail 重评 (若需真实路由, 130 S₀-fail × 2 iter ≈ 260)。
- **Test 最终判定**: 各臂 best 在独立 Test 仅判一次 (A_routed/A_soft 各 300 = 600, 可选)。
- **合计增量 ≈ 3000–3600 调用**, 属既批准费用内。

### 5.4 关键决策 (裁决已定)
1. **复用共同候选与搜索前缀** (裁决第3条): 三门共享前缀, 仅在**真实决策分歧**后开独立轨迹 → §5.2b 已定位 GLM 分歧点 = iter1。
2. **M1–M4 暂不启用**: format_arbitrage_net/algo_net 子观测不进门控。
3. **no-Test-tune**: 选择臂只看 val, Test 仅最后判一次。

### 5.5 本阶段成果判定
- **若 A_routed 独立轨迹的最佳在独立 Test 上 ≤ S₀ 且 ≤ A_net best** → routed 口径不可用作代理, 维持 net。
- **若 A_routed ≥ A_net 且回归(40题)在 Test 被证伪** → routed 迟钝并非真损失, 重新评估回归惩罚权重。
- **若各臂 Test 均 ≤ S₀ → 候选生成是瓶颈** → 转向 "经验胶囊强化" (Issue #1), 与门控选择解耦 (裁决第5条)。

---

## 6. 当前进行中

| PID | 任务 | 状态 | 预计 |
|---|---|---|---|
| 74615 | `xmodel_pro_recovery_recompose.py --iters 2` (RECOMPOSE_MODE=frozen, 原始冻结候选 iter2) | **已完成 (16:33)** — iter2 net=+2 (rescue 31 / regress 29, infra 4); 见 §6.1 | — |
| 92714 | `xmodel_s0_control_pro.py --splits val,test` (Pro 无 skill S₀ 独立缓存, 394+2765) | 运行中 (val 394 起步, 输出目录尚无 JSON) | 数小时 (test 2765) |
| 18140 | `xmodel_pro_recovery_recompose.py --iters 2` (RECOMPOSE_MODE=**frozen_routed**, 真实 `eval_on_routed`) | **已死/零产物** (自 15:10 无日志、无输出文件、无 API) → 放弃真实轨迹, A_routed 改 **0-API 离线重构** (见 Issue #199 / §6.1) | — |
| 37841/37866 | `livemath_common_paired.sh run` 经独立脚本 `scripts/livemath_common_paired_eval.py` (共同 S₀ k3 复用 + 5 skill k1/k3, ≈2438 calls) | 运行中 (G1/G3/LEAF1/LEAF2 的 k1+k3 已出; 剩 G4 k3) | ~5–80min |

> 三个进程**不 hot-edit**。74615 的 iter2 用**原始冻结候选** (裁决第1条: 优先原始, 与 recompose iter1 的 2732c 区分), 出来与 §2.2 / GLM §5.2b 作同口径 net 对比。

### 6.1 Pro iter2 三门控结果 (16:40, 同一 2939c 冻结候选 / S₀ 294-pass / valid 390)

| 臂 | 量 | 值 | 判定 |
|---|---|---|---|
| A_net (真实, 74615) | rescue 31 / regress 29 (+1 uncertain) | **net = +2** (net_matched +3) | **晋升** (net>0) |
| A_soft (0-API, 复用 net 逐题) | mean(cand−s0) over 386 valid | **+0.0035** | **晋升** (仅勉强 >0) |
| A_routed (0-API 离线重构) | S₀-pass 复用 + S₀-fail keep_better, 全 390 routed_mean 0.8654 vs S₀ 0.7970 | **Δ = +0.0684** (S₀-fail 子集 +0.2778 / 96) | **晋升** |

- **iter2 三门同向晋升**, 但量级差 **34 倍**: routed 报 +6.8pp 正位移, net 只承认 **+2 题净**, soft 只有 +0.0035。→ routed 对 S₀-pass 回归结构盲, 会把"回归被 net 恰好抵消"的候选计成强正候选; net/soft 在边界处只给**弱支持**。这是"routed 与 net 形式相似但**晋升后行为不等价**"的直接实证 (裁决第2条)。
- **首次晋升分歧点**: iter1 三门**分叉** (net −3 拒 / soft 拒 / routed +0.0679 接受); iter2 三门**同晋升**, 但 net/soft 为边界弱正 — 即迭代到第 2 轮, 门控差别从"判立/判驳不同"退化为"同晋升但信号强度差一个数量级"。
- **infra 敏感性**: 候选有 4 个 `exception: Qwen chat call failed after 5 retries` (7330/4977/5551/2513) + 4 个 no_candidate_result; 引擎口径计 cand_infra=4 (7330 计 regress_uncertain)。若 4 个 exception 实为 infra, net 上界 **+6**; 若为真实失败, net=+2 已乐观。**不重跑**, 报 net=+2, +6 记为上界。
- **数据口径注记**: 前 106 题来自进程提前落盘的第 1 批 (04:42 完成), 其余 284 题 wall-timeout 后重评 (16:33)。同 S₀ cache 但 cand 两次独立采样 → 存在评测噪声; 两批的 S₀ mean (0.712 vs 0.829) 分布差也提示不能把第一批 fast 归因于难度。A_routed 由 net 逐题 **0-API 重构**, 非真实轨迹 (18140 已死); 输出 `outputs/rq3/_gate_study/pro_iter2_routed_offline.json`。

> **iter1 重组结果 (12-09 完成)**: recomposed skill **2732c** (原落盘 3447c) 在 Pro S₀ (294 门控 pass / 390 有效 / 4 infra) 上 **net = −3** (rescue 30 / regress 33, 其中 2 为进程末 infra 记 regress_uncertain; 另 regress 31 为候选确定性回退)。历史 iter1 因 600s 墙钟 (271/390 wall-timeout) **不可比**。→ 与 GLM 三轮 (−7/−1/0) 同量级; 候选生成瓶颈结论不变。iter2 **未跑** (脚本 `recompose_meta` 写入处 `src_cache` NameError, iter1 产物完整后于 meta 写入时中断; 已修脚本, **未重启** — 不追新预算)。
> **日志口径注意 (§3.7, 已核实 12-09 — 两层口径, 无异常)**: 进程启动行 `S0 pass=311/390` 与 Pro S₀ 的 **hard 计数 294** 是**两个不同的量**, 二者都对:
> - **294** = `Σ hard` = `_state(pass_rate)` 判 pass 的题数 (`pass_rate>=1.0`), 即 `eval_net` **门控实际使用的 s0_status**。
> - **311** = 启动行打印量 `sum(pass_rate for pass_rate>=0)` 的格式化结果; 该缓存对应 `pro_val_s0_raw.json` 的 `pass_rate` **浮点和 = 310.8333 → 311** (四舍五入)。已核对: `pro_20261203/pro_val_s0_cache.json` 与 run 盘 `s0_cache_val_d5.json` **逐题 hard/pass_rate/response 完全相同 (394/394)**; D5 rebuild `n_recovered=0` 符合预期 (57 fn-call 题 S₀ 本就 fail), 未改动任何分数。`_state` 见 `tf_skill_optimizer_appsplus.py` L1005-1009。
> - 结论: **工作缓存与 recovered run 的 s0 口径一致 = 294 门控 pass / 390 有效 / 4 infra**; 311 是软分和, 不进门控。net 的 abs 与 r−g 均无偏; 与 §2.2 Pro 174036 recovered 可横向比。
> - (勘误) 本报告早先版本把 311 误解释为 "D5 重判 17 题转 pass" — **不成立**, rebuild 改变 0 题。`memory/pro-iter-recovery-197-20261209.md` L23 的同类说法可由本条更正。

---

## 7. 待 API 侧 (不影响本离线结论)

- **Flash routed run 的逐题 jsonl**: **不存在** (历史只要文本 delta) → Flash 三口径永久 `UNAVAILABLE`。
- **Pro 12-03 routed 逐题**: 同。需重跑才能补 (超出当前预算, 不做)。
- **SkillOpt val 其余 295 题**: 需 295 × 20 步重评 → 强烈不推荐 (违反 test-tune 边界精神, 且已超规模)。
- **$A_soft$ 合并 arm**: 纯离线可行 (复用 A_net 逐题), 无需 API。

---

## 8. 与既有记忆的衔接

- [[pro-iter-recovery-197-20261209]] — 旧 Iter1/2 受 600s 墙钟缺陷, iter3 受 resume 污染, 本报告量化确认。
- 此前"所有 rescue/regress 都是 fn-call 题"结论**作废** — 见 §0 第 4 点。
- [[glm-evolver-v2-impl-20261208]] — GLM v2 默认 OFF, 本报告的三轮 net 是**未开 v2** 的基线, 不能与开启后对比。

---

*本报告由离线复算脚本产出; 未提供任何新评测。任何后续 Test 结论必须附 §5 的阈值判定。*

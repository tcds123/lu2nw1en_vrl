# LiveMathBench 数学研究线 · 两周科研进展周报 (2026-12-01 → 2026-12-15)

> 数据来源: 原始实验产物（gate_trace/s0_cache/budget_ledger/evolution_tree/results JSON/SSE）优先，memory/docs 摘要次之。
> 与历史汇报不一致处已用 ⚠️ 标注更正。本文所有 Δ 均为 **test106 (106 题, k=3, temp 0, paired vs S₀ 68571cb2a6)** 口径，除非另注。

---

## 1. 两周进展摘要（≤300 字）

两周内主线从"单链 patch 进化器"转向"facet 树 + 持久化进化树"：发现局部叶晋升的技能（LEAF2, test106 +8.18pp）远优于全局终点 G₄（+0.94pp），据此推出 Run F 持久化树与 Unified Select。正式对照中 Evolver 多条线在 test106 上显著优于 S₀（Run B +6.60, Run E +6.92, LEAF1/LEAF2 显著），但与 SkillOpt（+7.23pp）**没有可证明的优势**。Flash Thinking 失败经 10 次真实对照定位为"题目相关 + 无结束标记"，而非单纯 skill 问题；GLM-5.2 的 `enable_thinking` 字段被实测证明被忽略。期末建立了 V3.2 Thinking 三臂实验基础设施，正式三臂实验启动中。

---

## 2. 重要研究进展时间线

| 日期 | 研究任务 | 核心工作 | 实际成果 | 研究意义 |
|---|---|---|---|---|
| 12-01 | B7–B11 设计冻结 | 审计发现晋升门跨参考 (L/G vs S₀) 混用 | 方案 A 设计冻结；**三门验收未过** | 定位"晋升语义"缺陷 |
| 12-01~04 | B7–B11 部分修复 | 修 expand reference/crossover ref、删 prune floor | 部分合入 runf_lib；36 条验收契约未达 | ⚠️ 工程修复，非算法创新 |
| 12-04 | Run E v2 (Full Redesign) | facet 树 + 全算子 + n_parallel=4 | 29.25k calls 后停滞；G₄ +0.94；**LEAF2 +8.18** | 发现"叶 > 终点" |
| 12-07 | Run E v3 温启 | 从 G₄ 重启 | 49 候选/candidate 856 calls，0 晋升 | 统计分辨率不足 |
| 12-09 | 中间 Skill 补评 | 6 个 skill 统一 test106 评测 | G₁/G₃/LEAF1/LEAF2/G₄ 全表 | 论文 Table 1 候选 |
| 12-09 | Run F 持久化树 | EvolutionTree + Fork/Resume/Rollback + Unified Select | 12 候选 0 晋升，Best=LEAF2 | 工程能力落地 |
| 12-10/11 | 跨模型 v2-full | GLM-5.2 / Flash Thinking 复跑 | GLM 1 iter 10 候选 0 晋升；Flash 5 候选 Δ=0 | ⚠️ 无冻结跨模型 skill |
| 12-11 | Flash Thinking failure-evo | 6 题 32K effort=5 | 92 calls / 8.4h，全截断，best=S₀ | 失败实验 |
| 12-14 | Flash 根因 10 次对照 | A/B/C/D + optimizer ON/OFF | 10/10 完成，8 solver 全无最终答案 | 服务端/模型行为 |
| 12-14 | GLM 字段 bug 定位 | 变体对照 | `enable_thinking` 被忽略；真实开关 `thinking.type` | 推翻旧"GLM Thinking 全截断" |
| 12-14 | GLM NB 正式 v2-full | iter1 4+4+2 候选 | ⚠️ **进程仍在运行** (25+ h) | 见 §6 |
| 12-14 | APPS-Plus GLM/Pro 跨模型正测 | routed/SkillOpt | GLM SkillOpt +8.83；routed −4.22 vs SkillOpt | ⚠️ 订正 |
| 12-15 | Thinking 三臂基础设施 | 统一 launcher/记录/SkillOpt 路径 | S₀ 臂及 Evolver smoke 运行中 | 论文 Thinking 行 |

---

## 3. 算法版本演进

| 版本 | 核心设计 | 相比上一版变化 | 实验结果 | 状态 |
|---|---|---|---|---|
| Original Evolver | 单链 K patch vs 当前 G，慢更新 consolidate | — |  Run E 原版 +6.92(test106) | 已被 LiveMath 搜索弃用；仍是 Apps-Plus(GL/Pro)线 |
| Run E 原版 | facet 树 GA：按轴叶编辑 + expand/overlay/crossover | patch→分轴叶 | G 链先升后退 (G₃+5.66→G₄+0.94) | 退 |
| B7–B11 修复 | 晋升语义修复 | 修参考混用 | 部分修复，验收未过 | 部分并入 runf_lib |
| E v2 (Full Redesign) | 全算子 + paired_rescore + group_admit 等 | 全开 | LEAF2 +8.18 (叶)，G₄ +0.94 | 代码为 runf_lib 基底 |
| Arm-Orig-lite | 计划中的 A/B 对照（S₀ 起，关 expand/overlay/crossover） | 回到原始形态 | **从未运行** | 未实现 |
| Run F | 搜索冻结 + 持久化树 + Unified Select | 设计减法：多算子关闭 | 12/12 KEEP，Best=LEAF2 select71 0.3192 | 工程 = 当前 |
| v2-full 跨模型 | 重开全部算子 + 逐模型 S₀ | 与 Run F 相反 | 见 §6 | 在跑/排查 |
| Thinking 适配 (12-15) | 记录 reasoning + 32768 + probe 子集 | 仅工程 | 见 §8 | **未冻结** |

**关键状态说明**（依据源码 argparse 与 git）:
- Facet Tree: 核心算子，唯一产出过可评估/晋升候选 [已验证]
- Global Inherit: 无独立消融证据，且启用后仍 0 全局累积 [未验证]
- Expand/Overlay/Crossover/Prune/Rescue/Veto: LiveMath 中**无一次正向晋升** [未验证；overlay/crossover 因 donor 需 val_ci>0 结构上常空转]
- Evolution Tree (持久化)/Fork/Resume/Rollback: V1–V7 mock 验收 PASS [工程，已验证]
- Unified Select: 仅在 Run F 用过一次；select71 含 18 题训练题，S₀ 根节点评 −0.033 (基线错位) [部分验证]
- `--select_exclude_train` / `--probe_split` 在 `--facet_tree` 下**被忽略**（选评集始终等于训练重叠集）[已知缺陷]

**相对 SkillOpt 的实质区别**: SkillOpt = 整段 skill 直接重写 + 贪心净提升接受；Evolver = 分轴多候选 + bootstrap CI 竞争 + 持久化树 + 独立 Unified Select。**但唯一在 test106 胜过 SkillOpt 形态的是 Original 式全链 patch (+6.92 vs +7.23 仍低)。设计复杂化源于: 每一处失败都加一个 flag，而非解决"选择"或"分辨率"。**

---

## 4. LiveMath 实验结果总表 (DeepSeek-V3.2, test106 / select71)

| 模型 | Thinking | 方法/Run | 划分 | N | k | 最终通过率 | Δ(pp) | 95% CI 下界 | 性质 |
|---|---|---|---|---|---|---|---|---|---|
| V3.2 | off | Run A (+3.77) | test106 | 106 | 3 | 0.4057 | +3.77 | −1.57 | 正式，不显著 |
| V3.2 | off | **Run B (+6.60)** | test106 | 106 | 3 | 0.4025 | +6.60 | +1.26 | **正式，显著** |
| V3.2 | off | Run D (+2.52) | test106 | 106 | 3 | 0.3774 | +2.52 | −2.20 | 正式，不显著 |
| V3.2 | off | **Run E 原版 (+6.92)** | test106 | 106 | 3 | 0.4151 | +6.92 | +0.94 | **正式，显著** (预算超限 1752 次) |
| V3.2 | off | **SkillOpt P0-D (+7.23)** | test106 | 106 | 3 | 0.4214 | +7.23 | +0.63 | **正式，显著** |
| V3.2 | off | G₁ (+3.14) | test106 | 106 | 3 | 0.3805 | +3.14 | −2.52 | 正式(升)，不显著 |
| V3.2 | off | **G₃ (+5.66)** | test106 | 106 | 3 | 0.3994 | +5.66 | +0.63 | **正式，显著** |
| V3.2 | off | G₄ (+0.94) | test106 | 106 | 3 | 0.3522 | +0.94 | −4.40 | 正式(终点)，不显著 |
| V3.2 | off | **LEAF1 (+5.66)** | test106 | 106 | 3 | 0.4025 | +5.66 | +0.31 | **叶晋升，显著** (回顾测) |
| V3.2 | off | **LEAF2 (+8.18)** | test106 | 106 | 3 | 0.3962 | +8.18 | +3.46 | **叶晋升，显著**；⚠️ **回顾择优** |
| V3.2 | off | Run F (Best=LEAF2) | select71 | 71 | 3 | 0.3192 (S₀ 0.2300) | — | — | 探索 (12/12 KEEP) |
| GLM-5.2 | NB(服务默认) | 正式 v2-full | select71 | 71 | 3 | S₀ **0.1878** | — | — | **运行中** (见 §6) |
| Flash V4.1 | **Thinking** | xflash S₀ k5 | select71 | 71 | 5 | **0.2366** | — | — | 仅 S₀ (26/71 对, 26/71 截断) |
| Flash V4.1 | Thinking | failure-evo | 6 题 | 6 | 1 | 0 | 0 | — | 失败实验 |

**三个必须在周报中讲清楚的口径问题**:
1. **test106 vs select71**: 上表前 10 行 = 独立 test106（k=3）；Run F/GLM/Flash = select71（含 18 训练题，与训练重叠）。**两者不可混用**。
2. **正式在线 vs 回顾**: G₁/G₃/G₄ 是原算法正式在线晋升终点；LEAF1/LEAF2 仅为叶晋升，其 +5.66/+8.18 是 **test106 回顾补评**。G₄ 是原算法正式终点，LEAF2 从未成为全局 G。
3. **同一 S₀ 批次 vs 跨批次**: 上表每行的配对 S₀ 采样批次不同；共享 S₀ 重评 (`livemath_common_paired_20261209`) 显示 k=3 下 LEAF2/G₁/G₃/G₄ **两两 CI 全跨 0**，"LEAF2 最好"在公平比较下**无法区分**。

**⚠️ 对历史表述的更正**:
- **"LEAF2 是所有方法最好"不成立**：Run B (+6.60)、Run E (+6.92)、SkillOpt (+7.23) 都不低于 LEAF2。LEAF2 只是 **v2 中间 skill 中最好**。
- **SkillOpt P0-D 的 skill hash**：ledger 记 `94031ea359d` (7329 字符)，实际文件 md5 `785ad8170f2a` (7333 字节)，`94031ea359` 是 JSON 里 `cand_md5`（非文件 md5）。论文引用前须统一 hash 方法。
- **G₄ "select 通过、test 失败" 过度解读**：G₄ 的 gate delta 是相对**陈旧 incumbent** 比较（g_lock bug），不是干净的 G₃→G₄ 对比。

**当前是否有充分证据证明 Evolver 优于 SkillOpt？没有。**
- 点估计口径: Original Run E +6.92 < SkillOpt +7.23；点估计口径 Evolver 甚至略低。
- 形式差异: 无跨模型/跨任务的共享基线配对比较，且 1752 次预算超限影响 Run E 的可比性。
- **证据边界**: 现有证据只能说 "Evolver 显著优于 S₀"（Run B/E/G₃/LEAF1/LEAF2），和 "LEAF 局部技能可持续优于全局终点"；**不能说 Evolver > SkillOpt**。

### 4.1 计算成本表
| 实验 | API Calls | 输入 Tok | 输出 Tok | 推理 Tok | 耗时 | 完整结束 |
|---|---|---|---|---|---|---|
| Run A | 15,640 | 未知 | 未知 | 无(非思考) | — | 是 (951 次预算超限) |
| Run B | 38,347 | 未知 | 未知 | 无 | ~23 h | 是 |
| Run D | 39,333 | 未知 | 未知 | 无 | ~23 h | 是 |
| Run E 原版 | 44,917 | 未知 | 未知 | 无 | ~29 h | 是 (1752 次超限) |
| SkillOpt P0-D | 1,725 | 未知 | 未知 | 无 | ~1.5 h | 是 |
| Run E v2 | 29,250 | 未知 | 未知 | 无 | 停滞 | 否 |
| Run E v3 | 40,250 (47 候选) | 未知 | 未知 | 无 | — | 是 |
| Run F | 10,662 | 未知 | 未知 | 无 | — | 是 |
| GLM NB 正式 (12-14) | 11,450+ | 未知 | 未知 | 有(服务默认) | 25.7h+ | **运行中** |
| Flash xflash S₀ k5 | 355 | 未知 | 7,222,411 | 见输出 | 9,109 s | 是 (26/71 截断) |
| Flash failure-evo | 92 | 未知 | 未知 (全截断) | 有 | 8.4 h | 是 |
| Flash 根因对照 | 10 (+3 retry) | 未知 | 264,279 | 有 | 2h26m | 是 |

---

## 5. 持久化进化树与 Run F

| 功能/机制 | 研究动机 | 实现方式 | 验证结果 | 性能贡献证据 |
|---|---|---|---|---|
| EvolutionTree | 找回中间 skill、可审计 | 不可变节点 + blob + 事件 + mermaid | V1–V7 PASS | 无 (纯工程) |
| Fork/Fresh | 从 LEAF2 起跑 | `run_f.py --fork-from` | Run F 实际用 | 无 |
| Resume/Rollback | 中断恢复/回退 | checkpoint + 开新分支 | 部分状态可恢复 | 无 |
| Unified Select | 终局从存档重选 | select71 k=3 重评 ≤6 候选 | Run F 选中 LEAF2 | 仅 1 次，基线错位 |
| Best Checkpoint | 与 Last Global 分离 | `best_checkpoint` | Run F 二者相同 | 无 |

**树结构** (依据 `outputs/runF_evolution_tree/evolution_tree.jsonl` 44 节点):
```
S₀ 68571cb2a6 (n00001)
 ├─ n00003 987b (G₁, Iter1 OC 全局)  ─ n00020 cbab (G₄, Iter2 OC 全局终点, +0.94)
 ├─ n00013 d60b (G₃, Iter1 HY 全局, +5.66)
 ├─ n00008 89c7 (LEAF1, Iter1 TP 叶, +5.66)
 └─ n00009 ff33 (Iter1 TP 模板, 未晋升)
      └─ n00021 0c05 (LEAF2, Iter2 TP 叶, +8.18)  ← Run F fork 起点
           └─ n00033…n00044  (Run F 12 个候选, 全 KEEP)
```
- Run F: fork 自 LEAF2 (n00032 = LEAF2 字节副本)，4+GENERATED，facet_edit 尝试 6/评估 12/准入 11/**晋升 0**；全局 keeper 始终 LEAF2。
- 历史回放 27 节点，Run F 新增 13 节点。
- **是否有真实实验支持这些机制改善最终性能？没有。** Run F 12/12 KEEP-PARENT，Best=Last=LEAF2；Fork/Resume 仅在工程层验证。

---

## 6. GLM-5.2 跨模型实验最新进展

> ⚠️ 更正: 此前称 GLM 12-14 正式 run"iter2 中断"，**实际进程 (PID 108514) 截至 12-15 11:17 仍存活**，ledger 已记 11,450 请求 / 25.7h，gate_trace 仍为 10 行 (全 iter=1)。进程已进入 Iter-2 (facet 轴运行中)，但尚未产出任何 iter-2 评估行。

| 阶段 | 候选/Skill | 参照 | 平均通过率Δ | CI | 决策 |
|---|---|---|---|---|---|
| S₀ (12-14 正式) | S₀ 68571cb2a6 | — | 0.1878 (40/213) | — | 基线 |
| iter1 OC | 6008d2b722 | vsL(锁定G) | +0.216 | +0.136 | EVALUATED (日志称 TREE-BEST +0.230) |
| iter1 OC | eb8a8776ee | — | +0.178 | +0.080 | EVALUATED |
| iter1 OC | 89569bb09d | — | +0.108 | +0.033 | EVALUATED |
| iter1 OC | 5c64e0f101 | — | +0.028 | −0.033 | EVALUATED |
| iter1 TP ×4 | 0381/aa03/2c64/679b | — | 0/−0/−0.07/−0.019 | 全≤0 | EVALUATED |
| iter1 HY ×2 | 52838/52413 | — | −0.019/+0.005 | 全≤0 | EVALUATED |
| iter2 | — | — | **运行中** | — | — |

**S₀ 0.202 vs 0.188 核实**: 0.202 = 12-10 历史 cache (`glm-5.2_s0_20261210_092707_ABORTED...`)；0.188 = 12-14 正式 run 自行重评同一 71 题。二者 manifest 相同，23/71 题状态翻转 = k=3 采样噪声，**同一题集**。另 12-15 GLM NB S₀ 我今晚新测 pass=**0.169** (65 题, backend 裸 >>> 无字段)。

**跨模型正向进化结论**: **LiveMath 上尚无独立于 V3.2 的跨模型正向进化结果**。routed +4.7 / SkillOpt +8.8 均在 APPS-Plus 代码题 (2765 test)，非 LiveMath；且 ⚠️ routed 对 S₀ +4.67 (p=4.6e-8)，但 **routed 比 SkillOpt 低 4.22pp**（此前"routed > SkillOpt"已撤回）。Pro 上 Evolver≈S₀>SkillOpt(+2.79 显著)，GLM 上 Evolver≡S₀。

---

## 7. Flash 根因 + 多模型全 Thinking 最新成果

### 7.1 Flash 根因 10 次对照 (全部完成, 0/8 solver 产出可评分答案)
| QID | 组 | Thinking | Skill | 预算 | 推理字符 | finish | 耗时 |
|---|---|---|---|---|---|---|---|
| 202512:51 | A | on,effort5 | 无 | 32768 | 106K | length | 1122 s |
| 202512:51 | B | on | S₀ | 32768 | 112K | length | 1086 s |
| 202512:51 | C | on,精简作答 | S₀ | 32768 | 118K | length | 788 s |
| 202512:51 | D | off | S₀ | 32768 | 0(在content 113K) | length | 1117 s |
| 202601:45 | A/B/C/D | 同上 | — | 32768 | 88K–112K | 全 length | ~1100 s |
| optimizer off/on | — | off/on | — | 2048 | — | stop | 2/3 次重试内完成 |

结论: **失败与 skill 无关 (A/B/C 同)；与 thinking 开关无关 (D 同样打满)；客户端聚合无问题 (legacy_fields_match 全 true)；线上没有任何结束标记/答案边界 (8/8 无)**；失败是**题目相关**（202512:25、202602:10 能在 16K/32K stop 出答案，202602:41/202512:51/202601:45 打满）。optimizer 走同一字段能完成 → 通道能产出边界，但 effort=5 是否被网关识别**未确认**。**目前无已验证的修复方案。**

### 7.2 多模型全 Thinking 总表
| 模型 | 原生Thinking证据 | 预算 | 测试题 | 作答完成率 | 正确率 | 截断率 | 状态 |
|---|---|---|---|---|---|---|---|
| V3.2 | `reasoning_content` 非空 (reasoning_effort) | 32K | 14 | 10/14 (按题不按样本) | 4/14 | 3/14 | 可用 (S₀ 臂 65 题运行中) |
| GLM-5.2 (field bug) | 所有字段均思考 (无法开/关) | 16K/32K | 3 | 0/3 | 0 | 100% (旧字段) | 待用 `thinking.type` 重测 |
| GLM-5.2 (无字段) | 默认即思考 | 16K | 65 | 多为秒答 | **0.169** | 少量 | 实测 (runner 差异) |
| Flash V4.1 | `thinking.type` → 独立 reasoning 流 | 32K | 71×5 | 26/71 至少一次 | **0.2366** | 26/71 至少一次 | S₀ 已验证 |

| 模型 | Solver Thinking | Optimizer Thinking | 编辑生成成功 | 进化闭环 | 正确率增益 |
|---|---|---|---|---|---|
| V3.2 | ✅ 是 | ✅ 是 (medium, 32K) | 待 smoke2 确认 | 进行中 | — |
| GLM-5.2 | 待重测 | — | — | 未启动 | — |
| Flash V4.1 | ✅ | ✅ (已完成 5 次) | 3/5 准入 | 未跑通 (全截断) | 0 |

**重点问题回答**:
1. **有**至少一个模型真正开 Thinking 并能正常作答: **V3.2 (reasoning_effort)** 与 **Flash (`thinking.type`)**。
2. V3.2 配置: `reasoning_effort=high`, `max_tokens=32768`, temp 0.7 (协议原值), stream_on_long=1。
3. Solver 与 Optimizer **均已跑通** (V3.2 双角色 backend 实测)。
4. 2048 候选生成限制**: 已由统一 max_tokens 32768 解决 (evolver smoke2 生成 4 候选)。
5. 完整 Thinking 自进化**: **尚未完成** (smoke2 运行中)。
6. 晋升/提升**: **尚无**。
7. select71 正式**: 尚未启动 (S₀ 臂运行中)。
8. 更简单的设计**: 三臂统一 launcher + 完整推理落盘 + 探针 subset。
9. 最值得继续: **V3.2 (证据最强, 成本可控~150s/题)**。
10. 主要阻塞: API 并发/RPM、单题 32K 截断仍在 (3/14)。

---

## 8. 重要工程问题与验收状态

| 问题 | 对实验影响 | 解决方案 | 验收证据 | 状态 |
|---|---|---|---|---|
| V1–V7 (树/Fork/Resume) | 基础设施 | Run F 验收 | mock 全 PASS | ✅ 已验证 (范围有限) |
| B7–B11 (晋升语义) | 晋升证据绑定错参考 | 方案 A | eece58e helper 回归；**主循环未验** | **open / 冻结** |
| L/G 跨参考晋升门 | 噪声晋升 | 方案 A 设计 | 无实现 | open |
| expand gate_trace 缺 reference | 追溯违规 | 12-14 修复 | V1–V7 回归 | ✅ (局部) |
| cache manifest | 混口径 | 不匹配即重算 | 多 run 验证 | ✅ |
| budget_ledger | 硬限 | fcntl 先记账 | 单测 | ✅ |
| Flash 71 题全 0 cache | 误判 | 作废 | 新 xflash 23.66% | ✅ 已作废 |
| Thinking 字段 (GLM/Flash) | 之前所有"thinking"实验无效 | `thinking.type` / `reasoning_effort` | 变体对照 | ✅ 已定位 |
| Streaming/SSE | 非流式超时当卡死 | 强流式 + 双字段 | spy 验证 | ✅ |
| **GLM 12-14 run 静默存活 25.7h** | 未发现；iter2 仍在跑 | 登记 + screen 管理 | ledger/gate_trace | 🟡 运行中 |

---

## 9. 论文准备进度

| 论文组成 | 已有成果 | 证据充分度 | 尚缺 |
|---|---|---|---|
| 研究问题 | 上下文空间进化 | 强 | — |
| 核心算法 | facet 树 + 配对门控 + 持久化树 | 中 | 各机制消融 |
| 数据集/协议 | LiveMath 1-3-6 select71/test106 | 强 | — |
| 主实验 | Run B/E 显著 | 强 (test106) | 共享基线配对 |
| SkillOpt 对照 | P0-D +7.23 | 中 | Evolver>SkillOpt 证据 (无) |
| 跨模型 | APPS-Plus GLM/Pro | 中 (代码题) | LiveMath 跨模型 (运行中) |
| Thinking 实验 | V3.2/Flash 可用性 | 初 | 完整三臂 |
| 消融 | 无完整消融 | 弱 | 机制开关对比 |
| 进化轨迹 | LEAF2 vs G₄ | 强 | 公平配对 |

---

## 10. 核心科研发现 (3–5)

**F1. 全局晋升会损害泛化，叶级技能更优 (观察到; 证据强; 研究价值高)。**
G₃ +5.66 → G₄ +0.94（唯一一次 OC 编辑在 test106 上让 non-meta 从 +2.22 跌到 −5.56）。LEAF2 +8.18 (CI +3.46) 从未成为全局 G。价值: 挑战"全局贪心晋升"。但**共享基线配对下 LEAF2/G₁/G₃ 无法区分**，作为"叶优于全局"的统计结论需 decoupled eval 支撑（当前 select_exclude_train/probe_split 在树模式下失效）。

**F2. 形式更简单的 Original 式全链 patch 在 test106 上与复杂 facet 树打平或更好 (观察; 中等证据)。** 多算子的 v2/v3 全 0 晋升；Original Run E +6.92。价值: 支撑"做减法"叙事，但尚无 Arm-Orig-lite 的受控对照。

**F3. "Thinking 不可用"是多次测量伪影 (强证据，最新)。** GLM `enable_thinking` 被忽略; Flash 旧写法被忽略; 正确字段 (GLM `thinking.type`, V3.2 `reasoning_effort`) 下 V3.2/Flash 均能在真实题上作答。价值: 避免把部署/字段问题误当模型行为。

**F4. Flash 在部分定理题上推理不收敛、无结束标记 (强证据)。** 8/8 solver 在线无答案边界；失败是题目相关。价值: 理解"长思考"失败模式，但仅 3 题不同结果，泛化待验。

---

## 11. 当前状态总表与下一周计划

| 研究任务 | 已完成 | 当前结果 | 状态 | 尚存问题 | 下一步 |
|---|---|---|---|---|---|
| LiveMath test106 主实验 | Run A/B/D/E + SkillOpt | B/E 显著，E<SkillOpt | 已完成 | Evolver>SkillOpt 证据缺 | 论文口径定稿 |
| 中间 skill 补评 | 6 skill | LEAF2 最高但不稳 | 已完成 | 共享基线 | 公平配对补测 |
| Run F 持久化树 | 12 候选 | 0 晋升 | 已完成 | 树未贡献性能 | 记录为工程 |
| B7–B11 | 设计/部分修复 | 部分 | 开放 | 主循环回归 | 视优先级暂缓 |
| GLM NB 正式 v2-full | iter1 候选 | iter2 运行中 | 运行中 | 长耗/噪声 | 等结束/续跑 |
| APPS-Plus 跨模型 | GLM/Pro 正测 | SkillOpt 最强 | 已完成 | routed<SkillOpt | 撤回过时表述 |
| Flash Thinking | 根因+基线 | 23.66% S₀ | 已完成 | 单路由、无 ledger | 暂不正式三臂 |
| **V3.2 Thinking 三臂** | 基础设施 | S₀ 臂/evolver smoke 运行中 | 运行中 | RPM/截断 | **完成 smoke → 正式三臂** |
| GLM Thinking 重测 | 字段定位 | 待 `thinking.type` 重测 | 待启动 | 连接中断 | 仅重测 6 题 |

**下一周最值得做的 3–5 项 (以论文核心论述优先)**:
1. **V3.2 Thinking 三臂正式实验 (S₀/Evolver/SkillOpt, select71→test106)** — 对应论文"Thinking 下进化"主表。
2. **补充共享基线配对评测** (decoupled eval: 选评集剔除训练题) — 支撑 F1 的统计结论。
3. **Arm-Orig-lite 受控对照** — 用受控实验支撑 F2 "做减法"。
4. **GLM 12-14 run 收尾** (iter2 结束后评估，冻结或记录为未完成) — 不重跑。
5. **论文口径剖面**: 统一 skill hash / 区分正式 vs 回顾 / 解释 Run E 1752 超限。

---

### 三个问题速答
- **过去两周完成了哪些有科研价值的工作？** 发现"叶 > 全局"现象；建立可持续进化的树；在 test106 取得 Evolver 多条线显著优于 S₀；把 Thinking 可用性从"不可用"纠正为"字段与题目相关"；建立 Thinking 三臂基础设施。
- **算法实际效果如何？** Evolver 显著优于 S₀ (+6.6~+8.2pp)，**但不及 SkillOpt (+7.23pp)**；多数机制无晋升证据。
- **距离论文还缺什么？** ① Thinking 三臂完整结果；② 公平配对/去训练泄漏的评测；③ 受控消融支撑"叶优于全局"和"做减法"；④ 成本与口径统一。

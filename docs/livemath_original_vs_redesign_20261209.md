# LiveMath: Original vs Full Redesign 算法对比 + 下一阶段核心研究假设 (2026-12-09, 0 API)

> 目的: 在正式结束 Run E v2→v3 后，基于**实际历史源码/配置/产物**重新理解 Original 与 Full Redesign 的算法差异，并提出一个最值得做的平行对照。
> 不以新规范做 bug 清单；不预设 B7–B11 变更都必要；不删除或覆盖任何历史算法。
> 关联: `for_review/versions/livemath_runE/PROVENANCE.md`, `memory/run-e-v3-recovery-20261208.md`
> 成绩（L2, test106）: Original Run E **+6.92pp** / SkillOpt P0d **+7.23pp** / 修后 v3 (G₄) **+0.94pp** (CI −4.40, medium)

---

## 0. 一句话观察

Original 与 Full Redesign(v3) 的**门控主判据几乎相同**（都要 `delta>best` 且 `CI_lower>0`）；
真正被 redesign 改变、且与收益差距同步的，是 **fitness 的语义与候���生成/编辑方式**：
Original 是「以**当前已提交 G** 为配对参考、对**整段 skill 做局部小 patch**、终点综合」；v3 是「以**本轮开头锁定的 G** 为配对参考、**分 facet 轴**生成、每候选独立参赛」。前者与 SkillOpt 同构（也拿到 +6.9/+7.2），后者 +0.94。这构成一个可检验的假设（见 §5），但目前**未被证明**是唯一原因。

---

## 1. 两算法机制对照（按研究要点）

### 1.1 统一 fitness vs 动态 L/G 竞争
| | Original | Full Redesign v3 |
|---|---|---|
| 选择依据 | 每轮产生 K 个 patch 候选，按 `delta > best_delta 且 ci>0` 改进判定 | **L（局部 delta vs parent）+ G（全局 delta vs S₀）+ paired** 多路；主判据最终仍是 best/CI |
| 参考基准 | **current skill（上一轮接受的 G）**，逐步走 (stepping stone) | **`best_val_delta` 基��� + `_incumbent_locked_skill`（本轮开头锁定 G）** |
| 候选相对谁比 | 与 current 自身比（对当前 delta 累加） | 每候选同时与 leaf、L、S₀ 三方比（`eval_paired` 三参考） |
| 实跑配置 | `eval_net` 链 net=rescue−regress；CI>0 + LOST 监控 | paired_rescore=True, global_inherit=True, subset_admit / facet_group_admit=True |
| 效果 | 单链累积，逐步推进 | 分轴并行，每轴独立 KEEP-PARENT → 不累积到同一 G |

**本质差异**：L/G 双路**并没有放松门控**（ci>0 依然），它加的是**信息源**（与 S₀ 比、与 leaf 比、与锁定的 G 比）。在 n=71 / k=3 下，三路参考里"任一路过 ci>0"仍极难，而**多路相对比较反而更容易产生相互抵消**——v3 的 49 候选 22 个 Δ>0，但 0 个 ci≥0，正是"有正向点估计、但每候选都并不过它的锁定参考"的形态。
> 结论：**统一 fitness（Original）与动态 L/G（v3）不是"简单 vs 复杂"的优劣，而是"单链累积 vs 多参考并行"两种搜索形态。** v3 没有让晋升更容易，只是把比较对象变多了。

### 1.2 候选生成空间与编辑约束
| | Original | Full Redesign v3 |
|---|---|---|
| 候选单元 | **整段 skill 的局部 patch**（PATCH_TEMPLATE，锚定当前 skill 仍失败的题，add/replace 小改；可选 modify 删除） | **按 facet 轴（OC / 定理精度 / 假设 / Meta Strategy）** 的 slot edit + expand + overlay + crossover |
| 输出样式 | "具体决策程序"，非通用 checklist；可加小节 | 局部段替换 + new facet expand；overlay 拼接 |
| 覆盖/负例 | 显式 `POSITIVE_SECTION`（从成功解蒸馏）/ META_CONTRAST / 覆盖 bundle | 无对等正例通道 |
| 多样性 | 角度提示池（minimal / bolder / 覆盖） | n_parallel=4 + bootstrap 子集 + facet 轴划分 |
| 结构增长 | 慢更新/结构候选以重组为主 | expand 可新增独立功能模块（被 spec 认定为 E 的核心能力） |

**本质差异**：Original 的**编辑空间是从当前 skill 出发的「补丁」**，天然保留已接受的累积改动；v3 的**编辑被 facet 轴切开**，某轴候选只改该轴 → 需要 `global_inherit` 把非目标轴从 best_node 拉回来（否则退 S₀），而这又引入 §1.4 的"复合最佳"问题。

### 1.3 叶节点与全局 skill 的选择策略
| | Original | v3 |
|---|---|---|
| 晋升判定 | `winner delta>best 且 ci>0 且 hash 改变` | 每轴 `ci_pos` 非空 + `delta>leaf.val_delta` → PROMOTE/TREE-BEST；否则 KEEP-PARENT（全部 ci≤0） |
| 累积方式 | 单链：新的 G 取代旧的 | 每轴活跃叶 + archive，**跨轮需要 global_inherit 缝合** |
| LOST 保护 | 有（pass 掉 > base−0.06 → REJECT） | 由子集 / veto / pool_filter 代偿 |

**本质差异**：Original **只有一个"当前 skill"在动**，每次改动都叠加其上，所以迭代路径是可读的"G→G′→G″"。v3 **每轮重新从 G₄ + 各轴累**，不同轴的结果靠 global_inherit 汇合，**路径不再是一条链，而是一种周期间同步**——这也解释了为什么 v3 连续 3 轮、41 archive 节点全是 KEEP-PARENT，却没有一点内容被真正累积。

### 1.4 Archive 准入与知识积累
| | Original | v3 |
|---|---|---|
| 入 archive | survivors 过 pool_filter + keep-losers | survivors 过 pool_filter + keep-losers |
| donor 资格 | **`val_ci > 0`**（只有显著为正的节点才能当 donor） | 同左 + `xo_multiparent=0` → 多父路径被跳过 |
| 面数 | 每轴 archive 汇总 | 同左 |
| 效果 | archive 持续增长备选 | 41 节点**全部 `val_ci ≤ 0`** → 无合法 donor → **crossover 从未触发** |

**共同事实**（两个版本都有）：由于 n=71 时即便真效应 0.05 也只有约 ~95% 的候选 ci≤0，**archive 几乎不可能出现 `val_ci>0` 节点**，crossover 在 **两个版本** 上都事实上被 donor 约束封死。v3 的 `xo_multiparent=0` 让此问题更彻底。
> 换言之，**+6.92pp 的 Original 也不是靠 crossover 拿到的**（它同样没触发）。这是判断"知识积累各机制是否不可替代"的关键证据。

### 1.5 Inherit / Expand / Overlay / Crossover 的真实作用
| 机制 | 现状（证据） | 对收益的贡献（只能说不确定） |
|---|---|---|
| **Inherit** | 仅 v3 `global_inherit=True` 启用；作用是把非目标轴拉回 best_node，**用于缝合分轴** | 不产生新内容，只防止轴隔离导致回退；不直接加收益 |
| **Expand** | 两版均有；v3 每轮 attempt 2、iter3 内均 expand 失败（delta≈−0.009~−0.03、ci≤−0.028） | 证据：本实验周期里 expand 没有一次被采纳，**贡献为 0** |
| **Overlay** | 两版均有；v3 两次 attempt 均 `INVALID_NOOP(cand==comparator)` 或未评 | 本周期**贡献为 0** |
| **Crossover** | 两版都因 donor `val_ci>0` 不满足而 0 次 | **贡献为 0** |
| **Patch (facet_edit)** | 两版主产出；v3 本周期 47 个 evaluated 全为 facet_edit | 是唯一被真正评估的算子；但全部 KEEP-PARENT |
| **慢更新/结构重组** | 仅 Original（full） | 是 Original 与 SkillOpt 同构的关键一环：**在原本已累积的 G 上做全局重组** |

> 在这些产物里，只有 patch(facet_edit) 在产生被评估的候选；expand/overlay/crossover 在本周期**一次都没被采纳**（overlay 还是 no-op）。这说明"复杂机制"本身**不是收益来源**，甚至可能是复杂度负担；而 Original 的收益**可能**来自"在累积 G 上做局部补丁"这一条单链。

### 1.6 重复评估与计算成本来源
- 固定成本：每候选 `71 × k=3 = 213` calls，再加每轴 diag 诊断（24 题）+ 每轮 paired 参考重算。
- 实测：v3 共 **40,250 calls / 47 个被评估候选 ≈ 856 calls/候选**（v3 有 4 轴 × 3 轮，每轮 K=4，外加诊断/参考/expand 的无效开销）。
- Original 每轮大约 K=4 patch + 1 slow-update，**跨约 36 轮** 才 25k calls（≈ 单轮数 patch 的评估）。
- 结论：**v3 的"多候选×多轴"在候选少时单候选成本高，且大量开销花在 0 采纳的 expand/overlay/diag 上**。这是"算法成本远高于 SkillOpt、但性能无优势"的直接算术来源。

---

## 2. 区分三类差异（不混为一谈）

| 类别 | 项 | 处理 |
|---|---|---|
| **真正的工程错误** | (a) 源码只有 `/tmp` worktree 可恢复 → 已 tag+树内副本; (b) v3 无树状态持久化 → 不能无损续跑; (c) `_incumbent_locked_skill` 跨 batch 未同步（v2 run-e-v2-final 记录） | 修——但已不影响本轮结论 |
| **证据/统计一致性错误** | gate_trace 不记录 `ci_global`；`parent_hash` 定义混用；paired 参考 vs S₀ 语义未统一 | 修——影响可解释性，不直接判算法好坏 |
| **算法设计选择**（由实验裁决，不预设谁对） | 统一 fitness vs L/G；局部 patch vs facet 切轴；单链累积 vs global_inherit 缝合；archive donor 门槛；expand/overlay/crossover 是否保留 | **只做受控对照**，不默认新版更优 |

> 关键澄清：v3 的 `ci≤0 全 KEEP` 不是 bug。它是在 **n=71、真效应约 0.05、k=3** 下对 paired bootstrap CI 的**正确执行**——门控没有问题，问题在**样本分辨率**和**候选相对谁比较**。Original 也没过 ci>0，但它**每轮与当前 G 比**，小步推进使其能累积多次"局部大于当前"，从而在 36 轮内把累积 G 推到 +6.9pp。这是**搜索形态**差异，不是门控松紧差异。

---

## 3. 候选生成层面：如何发现真正有价值的综合策略（研究问题①）

现有两种生成都不是"综合"：
- Original：**从当前 G 连续小幅扩展**，靠累积而非综合。
- v3：**按 facet 轴并行改**，多轴结果靠 inherit 缝合，但从未真正"一次性把多个互补策略合成一个候选"（这正是 crossover 的设计意图，而它被 donor 约束封死）。

**可研究的方向**（不是立即实现）：把"综合"从 archive 交叉，改为**有证据约束的"多策略合并补丁"**——在同一次 LLM 调用中注入：(i) 已通过 CI 的 leaf 策略集合（或当前 G），(ii) 失败诊断，产出**一个更短的合成候选**。判断是否突破"永远 KEEP-PARENT"的关键，不在生成本身，而在带它进入一次**同批配对评估**去判有无真实增量。

---

## 4. 知识积累层面：各机制是否不可替代（研究问题③）

按现有证据，**没有一条正向证据**表明 Inherit/Expand/Overlay/Crossover 在 LiveMath 本周期贡献了收益：
- Inherit 是"缝合"而非"增长"；
- Expand：3 轮中每次都 ci<0 / 不采纳；
- Overlay：落地为 no-op；
- Crossover：donor 条件在 n=71 下天然封死（两版都 0 次）。
- **唯一在动的算子 facet_edit 也从未晋升。**

所以"保留所有历史机制"是对历史成果的尊重，但**当前任务不需要全部启用**。可先只保留 **patch(facet_edit) + 慢更新** 这条与 Original/SkillOpt 同构的路径做对照——这正是 §5 建议。

---

## 5. 最值得研究的平行对照（核心建议）

**假设 H（可检验，但不预设成立）**：
> 在 LiveMath 上，**单链逐步累积（当前 G 为参考、整段局部 patch、慢更新综合）** 比 **分 facet 轴 + 多参考(leaf/G/S₀) L/G 竞争 + global_inherit 缝合** 更可能产生正收益；后者在 n=71 下因多参考相互抵消而难以剪枝。

**对照设计（A/B，受控，同模型/同数据/同协议）**：
| | Arm-Orig-lite（建议） | Arm-v3（现有） |
|---|---|---|
| 起点 | S₀（或 G₄ 记另一 seed） | S₀ / G₄ |
| 生成 | **整段 skill 局部 patch，锚定当前 skill**（K 候选） | 分 facet 轴 edit + expand + overlay |
| 参考 | **当前 G 配对** | L/G 三参考 + paired |
| 累积 | 单链，**保留已接受** | 各轴活跃叶 + inherit |
| 慢更新 | **开**（每 N 轮综合/去冗余） | merge_prune（v3 已开） |
| 关闭 | expand/overlay/crossover（只保留 patch） | 保持原配置 |
| 评估 | test106，k=3，seed=0，paired CI | 同左 |
| 终点判据 | Δ + CI_lower | 同左 |
| 预算 | 按 §1.6 估：K=4 × 若干轮 + 1 次终局 L2（**~千级 calls，远低于 v3**） | — |

**相对原算法的实质差异**：把"搜索形态"从**分轴并行 + 多参考**收回成**单链累积 + 当前 G 参考**；把候选生成从**facet slot 映射**回收成**整段增量补丁**；保留可选的结构重组（慢更新）。**不引入新门控、不改 CI、不加新机制**。

**预期价值**：
1. 若 Arm-Orig-lite 在**小预算**（远低于 70k）达到明显 > v3(+0.94) 且接近 +6.9，则**证实单链累积是关键**，并为论文给出"为什么修后算法更差"的机制解释；
2. 若两者都 ≈ v3，则说明问题不在搜索形态，而在**候选质量/评估样本量**，下一阶段应转向"更大代评判 / 更小 test set 上的效应量"；
3. 无论结果如何，都**不依赖** expand/overlay/crossover 去贡献——这直接回答"这些机制是否不可替代"。

---

## 6. 本阶段边界与不删旧
- 本阶段只离线分析，0 API；**不**启动 Global Edit、不调 CI、不加 Crossover、不全面修复、不同时设计多个实验。
- **不删除/不覆盖**任何历史版本：Original(main)、Full Redesign(protect/livemath-v3-56e4602)、v2、SkillOpt 均保留；旧机制代码完整在 git history。
- 下一步：与用户共同确认 §5 的 Arm 设计后才考虑启动；启动前先给出 manifest（commit/hash/config/预算/终局协议）。

---

## 7. 一句话交付

> 修的版本更复杂、更慢、更贵，而收益更低；对照指向一个**廉价、单链、以当前 G 为参考的局部补丁 Arm**作为下一阶段最值得验证的假设——但先把它当作假设，而不是结论。

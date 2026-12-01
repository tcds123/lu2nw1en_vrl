# Run B 三瓶颈真实 API 证据 (2026-11-28)

## 背景

Run B (n_parallel=4, 6 iter) 真实 API 数据 (iter1-2 完成, iter3 进行中) **直接证实 spec 定义的三个瓶颈**。
这是 E 修复的 paper-grade 证据: 不是推测, 是真实 run 的 gate_trace + evolver_log.

数据源: `rl/train/verl1/outputs/livemath_runB_v32_20261127_135244/run_20261127_135246/`

## 瓶颈1: Search Breadth (n_parallel, Run B 自身参数)

n_parallel=4 候选的 delta 真实分布 (iter1-2, 6 个 facet 批次):

| iter | facet | survivors_delta | spread | 结论 |
|------|-------|-----------------|--------|------|
| 1 | Option Comparison | [+0.075, +0.009, -0.009, -0.023] | 0.098 | 1 晋升 |
| 1 | Theorem-Level Precision | [+0.019, -0.009, -0.023, -0.042] | 0.061 | 0 晋升 |
| 1 | Hypotheses | [+0.038, +0.033, +0.009, +0.005] | 0.033 | 0 晋升 (全 CI<0) |
| 2 | Option Comparison | [+0.089, +0.009, +0.005, -0.023] | 0.112 | 1 晋升 |
| 2 | Theorem-Level Precision | [+0.009, -0.005, -0.009, -0.033] | 0.042 | 0 晋升 |
| 2 | Hypotheses | [+0.038, -0.005, -0.033, -0.038] | 0.076 | 0 晋升 |

观察: 6 批 24 候选仅 2 晋升 (8.3%). spread 0.03-0.11, 多数候选 delta<0. **搜索宽度不足以稳定探索** — 但这是 B 自身参数, E 不改.

## 瓶颈2: Skill Accumulation (global_inherit, Run D 主攻) — overlay 结构锁定

overlay 两轮都 **n_axes=1**, 即只用唯一 CI>0 的 facet (Option Comparison) 做 donor, 无法组合多轴:

| iter | n_axes | delta | CI | admitted | not-meta_ci |
|------|--------|-------|-----|----------|-------------|
| 1 | 1 | -0.009 | -0.075 | N | -0.167 |
| 2 | 1 | +0.047 | -0.005 | N | -0.133 |

根因: 只有 1 个 facet (Option Comparison) 能过 CI>0 → overlay 只能从 1 轴组装. **组合能力被搜索宽度锁死** — 多轴组合从未触发 (n_axes 始终=1). not-meta_ci 两轮都 <0 (-0.167, -0.133) 说明非 OC 轴整体负收益, 进一步压制组合.

这是 D (global_inherit) 的主攻点, 但 B 已显示 overlay 因 donor 池太窄而失效.

## 瓶颈3: Strategy Capacity (structure growth, Run E 主攻) — expand 饿死 + 结构不增长

### expand 攻击错误目标 (I06 真实证据)

iter1-2 的 OC diag 失败类型分布 (同一子集 n=24):

| iter | facet | 失败总数 | meta-options | Quantifier | expand 攻击 | expand 结果 |
|------|-------|---------|-------------|-----------|-----------|------------|
| 1 | OC | 16 | 8 (50%) | 1 (6%) | **Quantifier** | delta=+0.028 CI=**-0.019** 拒 |
| 2 | OC | 16 | 8 (50%) | 1 (6%) | **Quantifier** | delta=-0.056 CI=**-0.117** 拒 |
| 1 | TLP | 18 | 8 (44%) | — | — | — |
| 2 | TLP | 18 | 8 (44%) | — | — | — |
| 1 | Hyp | 14 | 7 (50%) | 1 (7%) | — | — |
| 2 | Hyp | 14 | 7 (50%) | 1 (7%) | — | — |

**核心发现**: meta-options 占失败 **44-50%** (8/16, 7/14, 8/18), 但 expand 两轮都攻击 **Quantifier (1/16=6%)** — 最小失败类别. 原因: `find_uncovered_type_for_expand` L760-764 无条件 `if lbl==meta_lbl: continue` (I06). 即使 Quantifier 已有覆盖 (expand 段名含 "Quantifier"), 算子仍因 meta-skip 选了次高的 Quantifier.

→ expand 两轮 CI<0 全被拒, **结构从未增长** (best_n_sec 始终=4).

### 结构不增长 (archive 段数分布)

| archive | nodes | 段数分布 |
|---------|-------|---------|
| iter1 | 13 | {4: 13} (全 4 段) |
| iter2 | 21 | {4: 21} (全 4 段) |

**所有 34 个 archive 节点都是 4 段** — skill 结构从未超过 S₀ 的 4 段. expand 失败 → 无新段晋升 → dynamic_registry 无对象可继承 → 跨轴编辑回退 S₀. 这是 E (W04+W05) 的主攻点.

## E 修复映射

| 瓶颈 | B 真实证据 | E 修复 | 验收 |
|------|-----------|-------|------|
| 瓶颈3 结构不增长 | expand 攻 1/16 类别, CI<0 全拒, 34 节点全 4 段 | W05 解除 meta-skip (I06): expand 默认攻最大未覆盖类 (meta) | Mock T01 ✅ |
| 瓶颈2 组合锁定 | overlay n_axes=1 两轮, not-meta_ci<0 | W04 dynamic_registry: 新段进可继承全局 (I03), 但需 donor 池够宽 | Mock T06 ✅ |
| 瓶颈1 搜索宽度 | 24 候选仅 2 晋升 (8.3%) | E 不改 n_parallel (B/D 自身参数) | — |

## E 预期 (基于 B 证据)

E 解除 meta-skip 后, expand 将攻 meta-options (8/16 失败). 若 expand meta 段 CI>0 晋升:
1. 结构 4→5 段 (打破 34 节点全 4 段)
2. dynamic_registry 继承新段 → 跨轴编辑不再回退 S₀
3. overlay donor 池加宽 → n_axes 有望 >1
4. 但: 若 meta expand 仍 CI<0 (S₀ meta pass 仅 8.6%, 难度高), 则需 facet_adaptive (W06) 转向其他覆盖缺口

**关键不确定性**: meta-options 是 LiveMath 最难类别 (pass 8.6%), expand 攻它可能如 v1 退步. E 的防护: paired/CI/veto/pool_filter 拒负收益候选 (非类别预禁), 负候选进 archive 作交叉素材但不夺 best.

## 状态

- B: iter3/6 进行中 (13400 calls, 8.2h), 预计完成 11/28 ~13:30 (6 iter × ~3.8h)
- E: 代码完成 (W04-W08), Mock 50/50, 待 B 释放 API → W10 smoke → W11 full
- 本证据直接支撑论文 "三瓶颈" 论证 + E 设计动机

**关联**: [[mathline-weekend-execution-20261128]] (账本) / [[runB-iter1-analysis-20261128]] / [[design-drift-audit-final-20261127]]

## 算子触发轨迹 (operator_counts, iter1-2)

| 算子 | iter1 attempted/evaluated/admitted/promoted | iter2 | 观察 |
|------|---------------------------------------------|-------|------|
| facet_edit | 3/12/10/1 | 3/12/8/1 | 主力, 仅 OC 晋升 |
| crossover | 0/0/0/0 | 0/0/0/0 | **从未尝试 (饿死)** |
| overlay | 1/1/0/0 | 1/1/0/0 | n_axes=1, 未准入 |
| expand | 1/1/0/0 | 1/1/0/0 | 攻 Quantifier, 未准入 |
| strengthen | 0/0/0/0 | 0/0/0/0 | **从未尝试 (饿死)** |

**额外发现**: crossover 和 strengthen 两轮均 attempted=0. 这是调度逻辑问题 — 这些算子可能需要先有 expand 段或特定条件, 但因 expand 饿死 → 连锁饿死. 进一步证实"链式锁死" (审计终稿): expand 跳 meta → 饿死 → overlay 无新段 → strengthen/crossover 无素材.

## pool_filter 门控统计 (B 优势机制验证)

| iter | quality pass/reject | spike pass/reject | diverse pass/reject |
|------|---------------------|-------------------|---------------------|
| 1 | 10/2 | 3/7 | 7/0 |
| 2 | 8/4 | 3/7→1/7 | 7/0 |

**spike gate 高拒绝率** (iter1 7/10, iter2 7/8): 多数候选 delta 是噪声尖峰非真信号. pool_filter 正确过滤 → B 的统计门控优势在真实 API 上有效工作. E 保留此机制.

## 调度风险 (11/27 23:01 确认)

- B wall 硬停: 11/29 01:52 (36h from 11/27 13:52 启动)
- B 预计完成: 11/28 13:06 (6 iter × 3.8h) — 仅余 12h wall buffer
- **风险**: 若 iter 慢于 3.8h, B 可能在 iter5/iter6 被硬停
- **缓解**: B 被 wall 硬停时, 已完成的 iter 产物 (best_skill_iterN.md, archive, tree) 仍可用 → E 不受影响, 可立即启动
- E 时间线: smoke ~13:30→15:30, full ~16:00→11/30 04:00, weekend 前完成 ✓

## W13 深入: meta 内容 vs meta 结构 (11/27 23:54)

**关键区分**: facet_edit 候选 *提及* meta (52% 候选含 meta 相关词), 但都挤在 Option Comparison 段内, 从未长出 meta 专段.

- archive_iter2 的 21 节点: 含 meta 词 52%, 含 quantifier 词 100%, 结构全 4 段
- best_node: Option Comparison 段 (1332 chars) 含 meta 内容, 但 TLP/Hyp/Final Answer 段无 meta
- 对比 SkillOpt v0002: 长出独立 `## Meta‑Option Decision Procedure` + `## Meta‑Option Strategy` 专段

**机制解释**:
1. facet_edit 只能改已有段内容 (LLM 在 Option Comparison 段里加 meta 提示) — 但 meta 提示被淹没在通用选项比较规则中
2. expand 是唯一能长新段的算子, 但被 meta-skip 阻 → 永远不会有 meta 专段
3. → meta 内容 "有但分散" vs SkillOpt "有且结构化" — 后者对模型行为引导更强

**对 E 的预期**: E 解除 meta-skip 后, expand 应长出 meta 专段 (类似 SkillOpt), 使 meta 处理从"分散提及"变为"结构化专段". 这是 E 相对 B 的核心结构优势, 也是 paired/CI 门控要验证的: 结构化 meta 段是否比分散提及带来更高 pass rate.

**失败诊断稳定性 (iter1-3)**: meta 占失败 48-50% 跨 3 iter 稳定 (非噪声), 确认 meta 是 LiveMath 的结构性覆盖率缺口.

## W13: B 饱和趋势 (iter1-3, 11/28 00:45)

| facet | iter1 delta | iter2 delta | iter3 delta | 趋势 |
|-------|-------------|-------------|-------------|------|
| Option Comparison | +0.075 ✅PROMOTE | +0.089 ✅PROMOTE | +0.038 ❌KEEP | **回落** (未超 iter2) |
| Theorem-Level Precision | +0.019 | +0.009 | +0.000 | **趋零** |
| Hypotheses | +0.038 | +0.038 | 进行中 | 持平 |

**B 饱和迹象**:
- OC (唯一晋升 facet) iter3 回落到 +0.038, 无法超越 iter2 的 +0.089
- TLP 三轮 delta 持续下降至 0 — 该 facet 搜索空间已耗尽
- → B 的 best 可能锁定在 iter2 (delta=+0.089, CI=+0.033)
- → 纯搜索宽度 (n_parallel=4 重复 facet_edit) 在 iter3 已饱和

**对 E 的论证价值**: B 用 6 iter × 4 候选 = 24 次 facet_edit 搜索, 在 iter3 即饱和. 这证明"仅靠搜索宽度"无法突破 — 必须通过结构生长 (expand 新段) 开辟新搜索空间. E 的 W05 (解除 meta-skip) 正是要让 expand 攻 meta, 长出新段, 打破 facet_edit 的饱和.

**wall 安全 (11/28 00:45)**: 硬停剩余 25.1h, 完成需 ~15h (4 iter) → 无硬停风险 ✓ (上轮担心的 12h buffer 实测足够)

## W13: iter3 expand 仍在攻 Quantifier (11/28 01:39, 决定性证据)

**iter3 完整算子轨迹** (gate_trace 确认):
- facet_edit×3 (OC/TLP/Hyp 各4候选=12): 全 KEEP, 0 PROMOTE (饱和确认)
- overlay: n_axes=1, delta=+0.009, CI=-0.042, admitted=N (第3次 n_axes=1)
- expand: **正在进行** (overlay 后触发, API 调用中 01:19→01:39, gate_trace 未落)

**iter3 overlay 新信号**: not-meta_ci 从 -0.167→-0.133→**+0.000** (iter1→2→3). 非 meta 轴 CI 从负到零 — OC 强化在非 meta 子集上逐渐见效, 但仍非正 → 无法组合 (n_axes 仍=1).

**expand 第三次攻 Quantifier (根因确认)**:
- iter1 expand: Quantifier, CI=-0.019, 拒
- iter2 expand: Quantifier, CI=-0.117, 拒
- iter3 expand: Quantifier (进行中, 因 expand 候选未晋升 → best_node 仍 S0 4段 → Quantifier 仍未"覆盖" → find_uncovered 又选 Quantifier)
- **meta (8/14=57% 失败) 三轮全被 meta-skip 跳过**

**这就是 I06 的完整闭环**:
1. expand 跳 meta → 只能选次高未覆盖类型 (Quantifier, 1/14=7%)
2. Quantifier expand 候选 CI<0 → 不晋升 → best_node 不长新段
3. 下一轮 best_node 仍 S0 → Quantifier 仍"未覆盖" → expand 又选 Quantifier
4. → expand 陷入"反复攻同一低频类型且不晋升"的死循环
5. → 结构永远 4 段, meta (最大空间) 永不触及

**E 的 W05 修复效果预测** (基于此闭环):
- E 解除 meta-skip → iter1 expand 选 meta (8/14, 最大空间)
- 若 meta expand CI>0 → 晋升 → best_node 4→5段 (含 meta 段)
- 下一轮 meta 已"覆盖" → expand 选次高未覆盖 (Quantifier 或其他) → 结构继续生长
- 若 meta expand CI<0 → 不晋升, 但 E 的 paired/veto 门控会拒负候选, 负候选进 archive 作交叉素材 (非类别预禁) → 下轮 expand 仍选 meta (因未晋升仍未覆盖) → 多次尝试不同 meta 段内容
- **关键差异**: E 至少会 *尝试* 攻 meta (50%失败), legacy 永远只攻 Quantifier (7%)



## W13 修正: iter3 expand 攻 Implication 非 Quantifier (11/28 02:27)

**修正上文**: iter3 expand 实际 target = "Implication vs biconditional" (CI=-0.052, n_sec=5), **非 Quantifier**.

**修正后的 expand 攻击轨迹**:
| iter | target | freq | delta | CI | 结果 |
|------|--------|------|-------|-----|------|
| 1 | Quantifier | 1/16 | +0.028 | -0.019 | 拒 |
| 2 | Quantifier | 1/16 | -0.056 | -0.117 | 拒 |
| 3 | **Implication** | 3/14 | +0.014 | -0.052 | 拒 |

**机制修正**: expand 不是"死循环攻同一类型", 而是"动态选最高频未覆盖非meta类型":
- iter1-2: Quantifier 是唯一未覆盖非meta (counts 主导: meta:8 + Quantifier:1)
- iter3: all_failures 含更多类型, Implication(freq3) > Quantifier(freq1) → 转向 Implication
- 但 **meta(8) 始终被跳过**, 尽管它是最高频 (8 vs 3 vs 1, 2-3倍于其他)

**I06 核心论据不变 (反而更强)**:
- legacy expand 能动态转向不同非meta类型 (iter3 转向 Implication) — 说明目标选择逻辑正常
- 但它 **永远跳过最大缺口 meta(57%失败)**, 去攻 3%-7% 的小缺口
- 不是"死循环", 而是"系统性忽视最大优化空间" — 这是更精确的描述
- 3 轮 expand 攻了 2 个不同的小缺口 (Quantifier, Implication), 全 CI<0 拒绝, 结构仍 4 段

**对 E**: E 解除 meta-skip 后, iter1 即选 meta(8, 最高频), 与 legacy 在 iter1 分叉. E 攻的是 57% 失败, legacy 攻 7%/3% 失败 — 优化空间量级差异.

**n_sec=5 信号**: iter3 expand 候选成功生成了 5 段 (新段 "Implication vs Biconditional"), 但 CI<0 未晋升 → 结构回退 4 段. 证明 expand 的"生成"能力正常, 问题在"目标选择跳 meta" + "CI 门控拒绝" 双重作用.

**算子顺序发现**: B 的 iter 算子顺序是 facet_edit → overlay → expand (overlay 在 expand 前). iter3 在 overlay 后进 expand API 调用 (01:19→01:39+, 20min+).

## W13 终证: B 结构锁定 byte-level 确认 (11/28 02:27)

**best_skill 字节级一致**:
- best_skill_iter2.md == best_skill_iter3.md (md5=`f5bbaffe2c5e08cfe2096d27538d2c31` 完全相同)
- → iter3 产出与 iter2 **零差异**, B 自 iter2 起停滞

**archive 段数终证**:
| archive | nodes | 段数分布 |
|---------|-------|---------|
| iter1 | 13 | {4:13} |
| iter2 | 21 | {4:21} |
| iter3 | 32 | {4:32} |
- **66 个 archive 节点, 全部 4 段** — expand 候选 (含 iter3 的 Implication 5段候选) 未进 archive 或被剥离
- 结构生长能力 = 0, 跨 3 iter 66 候选无一突破 4 段

**B 最终画像 (iter1-3)**:
- 唯一晋升: iter1 OC (+0.075), iter2 OC (+0.089) — 同一 facet 两次强化
- iter3: 0 晋升, best 与 iter2 字节相同
- expand: 3 轮攻 2 个小缺口 (Quantifier, Implication), 全 CI<0, 结构不增长
- overlay: 3 轮 n_axes=1, 组合从未触发
- meta (57%失败): 3 轮全被跳过 (I06)
- → B 已饱和, 后续 iter4-6 预期不再有新晋升 (best 锁定 iter2)

**E 对照预期**: E 解除 meta-skip → iter1 攻 meta(8次) 而非 Quantifier(1次). 若 meta expand CI>0 → 结构 4→5, 打破 B 的 66节点全4段锁. 这是 E 相对 B 的核心差异验证点.

## W13: iter4 完整 — expand 4 轮全 CI<0, I06 终证 (11/28 05:50)

**expand 4 轮完整轨迹**:
| iter | target | freq | delta | CI | n_sec | 晋升 |
|------|--------|------|-------|-----|-------|------|
| 1 | Quantifier | 1/16 | +0.028 | -0.019 | 5 | ❌ |
| 2 | Quantifier | 1/16 | -0.056 | -0.117 | 5 | ❌ |
| 3 | Implication | 3/14 | +0.014 | -0.052 | 5 | ❌ |
| 4 | **Quantifier** | 1/14 | +0.005 | -0.056 | 5 | ❌ |

**I06 终证**:
- 4 轮 expand, 全 CI<0, 全未晋升, 结构全 4 段 (n_sec=5 是候选, 未进 archive)
- expand 在 Quantifier(1次)/Implication(3次) 间交替, **meta(8次) 4 轮全跳**
- base_pass: iter1=0.282 → iter4=0.291 (微升, 但 best 仍 iter2 的 +0.089)

**overlay 4 轮完整轨迹**:
| iter | n_axes | delta | CI | admitted | not-meta_ci |
|------|--------|-------|-----|----------|-------------|
| 1 | 1 | -0.009 | -0.075 | N | -0.167 |
| 2 | 1 | +0.047 | -0.005 | N | -0.133 |
| 3 | 1 | +0.009 | -0.042 | N | +0.000 |
| 4 | 1 | +0.009 | -0.042 | N | -0.100 |

- n_axes 全程=1 (4轮组合从未触发), not-meta_ci 振荡 (-0.167→-0.133→+0.000→-0.100) 始终非正

**iter4 checkpoint 已保存** → checkpoint_iter4 (spec 要求 ✓)

**B 最终状态 (iter4 完成, iter5 进行中)**:
- 总晋升: 2 (iter1 OC +0.075, iter2 OC +0.089)
- best 锁定: iter2 (delta=+0.089, CI=+0.033), iter3/4 best_skill 与 iter2 byte-identical
- 88 archive 节点 (iter1-4: 13+21+32+22), 全 4 段
- 16 facet_edit 候选/iter × 4 = 64 facet_edit, 仅 2 晋升 (3.1%)
- 4 expand 全拒, 4 overlay 全拒
- → B 已完全饱和, iter5-6 预期无新晋升

## W13: 5轮完整证据 — B 最终画像 (11/28 09:23, iter5完成)

### expand 5轮完整轨迹 (I06 决定性证据)
| iter | target | freq(占失败) | delta | CI | n_sec | 晋升 |
|------|--------|-------------|-------|-----|-------|------|
| 1 | Quantifier | 1/16 (6%) | +0.028 | -0.019 | 5 | ❌ |
| 2 | Quantifier | 1/16 (6%) | -0.056 | -0.117 | 5 | ❌ |
| 3 | Implication | 3/14 (21%) | +0.014 | -0.052 | 5 | ❌ |
| 4 | Quantifier | 1/14 (7%) | +0.005 | -0.056 | 5 | ❌ |
| 5 | Implication | 3/14 (21%) | -0.019 | -0.075 | 5 | ❌ |

→ 5轮交替攻 2个低频非meta类型 (Quantifier 1次, Implication 3次), **meta(8次, 50-57%) 5轮全跳**. 全CI<0, 全未晋升, 结构全4段.

### overlay 5轮完整轨迹
| iter | n_axes | delta | CI | not-meta_ci |
|------|--------|-------|-----|-------------|
| 1 | 1 | -0.009 | -0.075 | -0.167 |
| 2 | 1 | +0.047 | -0.005 | -0.133 |
| 3 | 1 | +0.009 | -0.042 | +0.000 |
| 4 | 1 | +0.009 | -0.042 | -0.100 |
| 5 | 1 | -0.033 | -0.089 | -0.200 |

→ 5轮 n_axes 全=1 (组合从未触发). iter5 overlay 最差 (delta=-0.033, not-meta_ci=-0.200) — B 末段不仅饱和, overlay 开始退步.

### best_skill 字节级锁定 (终证)
best_skill iter2/3/4/5 md5 全 = `f5bbaffe2c5e08cfe2096d27538d2c31` (完全相同).
→ B 自 iter2 起连续 3 iter (iter3/4/5) best 零变化. **B 的优化在 iter2 即终止**.

### B 最终统计 (iter1-5)
- 总晋升: 2 (iter1 OC +0.075, iter2 OC +0.089) — 5 iter 80 facet_edit 候选仅 2 晋升 (2.5%)
- best: iter2 OC delta=+0.089 CI=+0.033 (唯一 CI>0 的两次之一)
- 结构: best_n_sec 全程=4, archive 节点全 4 段
- expand: 5轮全 CI<0, 交替攻 Quantifier/Implication, meta全跳
- overlay: 5轮全 n_axes=1, 全未准入
- iter6 (最后一轮) 进行中, 预期无新晋升 (B 已完全饱和+退步)

## W13: iter6 突发 — TLP 首次 PROMOTE, overlay 可能 n_axes=2 (11/28 11:31)

**重大事件**: iter6 TLP 首次过 CI>0 (delta=+0.061, CI=+0.005, PROMOTE).
- iter1-5 TLP 全 CI<0 (delta: +0.019→+0.009→+0.000→+0.038→+0.033, 全负CI)
- iter6 TLP delta=+0.061 CI=+0.005 — **B 在最后一轮才让 TLP 突破 CI>0**

**对 best 的影响**:
- TLP delta=+0.061 < best_val_delta=+0.089 (iter2 OC) → **不夺 TREE-BEST**
- best_skill 仍 = iter2 OC 版 (TLP 晋升仅进 archive + 更新 leaf, 但 leaf 在 iter6 后不再用)
- → best_skill_iter6 预期仍 = iter2 (byte-identical), 待确认

**关键悬念: iter6 overlay 是否首次 n_axes=2?**
- iter1-5 overlay 全 n_axes=1 (只有 OC 一个 CI>0 donor)
- iter6: OC(CI>0, iter2) + TLP(CI>0, iter6) = **2 个 CI>0 donors 可用**
- → iter6 overlay 有机会首次组合 OC+TLP → n_axes=2!
- 若 n_axes=2 且 CI>0 → B 可能产出 OC+TLP 组合 best (与 iter2 不同)
- 这是 B 6 iter 中 overlay 唯一有机会组合多轴的时刻

**意义**: 若 iter6 overlay n_axes=2 且晋升 → B 的"组合从未触发"结论需修正 (最后一轮触发). 若仍 n_axes=1 或 CI<0 → 确认组合在整个 run 从未成功.

## W13: iter6 overlay n_axes=2 决定性结果 (11/28 12:38)

**最终结论修正 — B 组合确实触发, 但 CI<0 未过门**:

iter6 (最后一轮) 因 TLP 首次 PROMOTE → archive 有 2 个 CI>0 节点 (OC iter2 + TLP iter6), 触发了 B 全 run 唯一一次组合尝试:
- **crossover iter6**: OC×TLP 重组, delta=+0.042, CI=-0.019, admitted=N (ci<=0)
- **overlay iter6**: **n_donors=2 (n_axes=2!)**, delta=-0.005, CI=-0.066, admitted=N (ci<=0, lost=False)

**修正三瓶颈证据**:
- 旧结论: "overlay n_axes=1 两轮, 组合从未触发"
- **新结论 (准确)**: "overlay iter1-5 全 n_axes=1; iter6 (TLP 突破后) overlay 首次 n_axes=2, 但 CI=-0.066 < 0 → 组合触发但未过门. crossover 同轮 OC×TLP 重组 CI=-0.019 也未过门."

**意义**:
1. B 的组合能力**可达** (n_axes=2 overlay + crossover 都触发了), 不是机制死锁
2. 但组合**未产生可信增益** (CI<0): OC+TLP 组合的 paired delta=-0.005 ≈ 0, CI<0 说明组合不仅没改善, 在 val 上还轻微退步 (相对 best_skill iter2 OC)
3. 原因: best_skill (iter2 OC, delta+0.089) 已是强基线, OC+TLP 组合 (delta-0.005) 不如它 — **TLP 的改进与 OC 不协同**, 简单叠加无增益
4. **这对 E 的启示**: E 的累积 (global_inherit + dynamic_registry) 不能只是简单叠加段, 需要组合后重新评估 (paired_rescore) — E 有这个门控, 但 E 的优势在于结构生长 (新段) 而非段叠加

**论文叙事修正**: B 不是"组合从未触发", 而是"组合在 iter6 唯一一次 n_axes=2 尝试中 CI<0 未过门 — 说明固定 4 段结构内的段重组增益枯竭, 需 E 的结构生长开辟新空间".

## B 最终完成 (11/28 12:54, exit 0)

**最终状态**:
- best_skill_evolved.md = iter2 OC 版 (md5 f5bbaffe, byte-identical iter2-6)
- 最终 best val delta = +0.089 (CI=+0.033), init = -0.033
- budget: 37711 calls (62.9%), 23.0h wall
- 摘要日志: "RF §6 Step 3 — operator(s) active but 0 promoted all run: crossover(attempted=1, promoted=0), overlay(attempted=6, promoted=0), expand(attempted=6, promoted=0)"
- 仅 facet_edit 晋升 3 次 (iter1 OC, iter2 OC, iter6 TLP), 其中仅 iter2 OC 成为全局 best

**B 完整画像 (6 iter)**:
| 指标 | iter1 | iter2 | iter3 | iter4 | iter5 | iter6 |
|------|-------|-------|-------|-------|-------|-------|
| OC delta | +0.075✅ | +0.089✅ | — | — | — | +0.033 |
| TLP delta | +0.019 | +0.009 | 0.000 | +0.038 | +0.033 | +0.061✅ |
| Hyp delta | +0.038 | +0.038 | +0.038 | +0.033 | +0.038 | +0.033 |
| overlay n_axes | 1 | 1 | 1 | 1 | 1 | **2** |
| expand target | Quantifier | Quantifier | Implication | Quantifier | Implication | (待查) |
| best delta | +0.075 | **+0.089** | +0.089 | +0.089 | +0.089 | +0.089 |
| best md5 | diff | **f5bbaffe** | f5bbaffe | f5bbaffe | f5bbaffe | f5bbaffe |

**核心结论 (B 三瓶颈, 最终)**:
1. **搜索宽度**: 6 iter 共 ~90 facet_edit 候选 + 6 overlay + 6 expand + 1 crossover = ~100 候选, 仅 3 晋升 (3%), 仅 iter2 OC 成为 best → 宽度搜索快速饱和 (iter2 锁定)
2. **累积**: overlay iter1-5 n_axes=1, iter6 n_axes=2 (OC+TLP), 但 CI=-0.066 < 0 未过门; crossover OC×TLP CI=-0.019 也未过门 → **组合触发但增益枯竭** (修正: 非"从未触发")
3. **结构容量**: expand 6 iter 全 CI<0, best_n_sec 全程=4 (66+ archive 节点全 4 段) → **结构从未生长** (meta-skip I06 使 expand 永远不攻 50% 失败的 meta)

**下一步**: B L2 test=106 评估 (eval_test_multiseed.py --skills s0,evolver --evolver_best <best_skill_evolved.md> --eval_k 3 --seeds 2)

## W13: B 完整 6-iter 证据矩阵 (从 evolver_log, 11/28 13:00)

**best_n_sec 轨迹**: [4,4,4,4,4,4] — 全程锁死 4 段 (从未生长)
**best_val_delta 轨迹**: [0.075, 0.089, 0.089, 0.089, 0.089, 0.089] — iter2 后零变化
**archive 增长**: [13,21,32,43,53,63] — archive 累积但全 4 段, 无新段

**expand 6-iter 轨迹 (target_type → delta/CI/admitted)**:
| iter | target | delta | CI | admitted |
|------|--------|-------|-----|----------|
| 1 | Quantifier | +0.028 | -0.019 | N |
| 2 | Quantifier | -0.056 | -0.117 | N |
| 3 | Implication | +0.014 | -0.052 | N |
| 4 | Quantifier | +0.005 | -0.056 | N |
| 5 | Implication | -0.019 | -0.075 | N |
| 6 | Quantifier | +0.009 | -0.047 | N |
→ **6 iter 全 CI<0, 全攻非meta(Quantifier 4次/Implication 2次), meta(50%失败)6轮全跳**

**overlay 6-iter 轨迹 (delta/CI/n_axes/admitted)**:
| iter | delta | CI | n_axes | admitted |
|------|-------|-----|--------|----------|
| 1 | -0.009 | -0.075 | 1 | N |
| 2 | +0.047 | -0.005 | 1 | N |
| 3 | +0.009 | -0.042 | 1 | N |
| 4 | +0.009 | -0.042 | 1 | N |
| 5 | -0.033 | -0.089 | 1 | N |
| 6 | -0.005 | -0.066 | **2** | N |
→ **iter1-5 n_axes=1, iter6 首次 n_axes=2 (OC+TLP), 全 CI<0 未过门**

**crossover 轨迹**: iter1-5 未触发(archive 不足2个CI>0跨分支), iter6 首次 OC×TLP CI=-0.019 未过门

**facet_edit 晋升轨迹 (promoted)**: [1,1,0,0,0,0] — 仅 iter1 OC + iter2 OC 晋升为 best (TLP iter6 PROMOTE 但不夺 best)

**pool_filter spike gate 拒绝率**: iter1 70%, iter2 88%, iter3 82%, iter4 73%, iter5 91%, iter6 80% — spike gate 稳定拒 70-91% (尖峰信号过滤)

**最终 archive**: 63 节点, 全 4 段, 段名仅 {Option Comparison, Theorem-Level Precision, Hypotheses, Final Answer} — 无任何新段名

**B 三瓶颈证据链完整闭环** (供论文):
1. 搜索宽度饱和: iter2 锁定 best, iter3-6 零新 best
2. 累积增益枯竭: overlay iter6 n_axes=2 + crossover OC×TLP, 均 CI<0 — 组合可达但不增益
3. 结构从不生长: best_n_sec 全程=4, expand 6 轮全 CI<0 全攻非meta — meta-skip(I06)锁死结构

## W13: B 六轮候选拒绝原因深度分析 (11/28 16:30)

**总候选 90, PROMOTE 仅 3 (3.3%)**. 拒绝原因分布:
- delta>0 但 CI<=0 (正向点估计但 CI 跨零): **40 (44.4%)** ← 占比最高
- delta<=0 且 CI<=0 (真无增益): 47 (52.2%)
- PROMOTE (CI>0+delta>0): 3 (3.3%)

**facet_edit 71 候选细分**:
- delta>0 但 CI<=0: 32/71 (45%) — delta mean=+0.024, CI mean=-0.031
  - Hypotheses: 15 (最多, Hyp delta=+0.038 三轮一致但 CI 恒<0)
  - Option Comparison: 12
  - Theorem-Level Precision: 5
- PROMOTE: 3 (iter1 OC +0.075, iter2 OC +0.089, iter6 TLP +0.061)

**⚠️ 措辞修正 (2026-11-28 16:55, 用户反馈)**:
之前将 "delta>0 但 CI<=0" 描述为 "正信号被小样本 CI 误杀" / "CI 门控过严误拒" — 这是过度归因。
正向点估计被拒绝 ≠ 证明门控错误拒绝了有效候选。Hyp delta=+0.038 三轮一致是"候选效果不确定、统计功效可能不足"的证据，但不足以证明该候选确有真实增益、门控误拒。

**记录为待验证假设**:
- **潜在第四瓶颈: 候选选择的统计功效不足 (待验证)** — 在 n=71(或子集 n=23-24) 下, 正向点估计的候选 CI 频繁跨零, 既可能是真无效应(点估计的正只是采样噪声), 也可能是真有效应但样本不足检出。
- 验证方法: (a) 增大 eval_k / 样本量重评这些候选, 看 delta 是否稳定为正且 CI>0; (b) 比较放宽门控(如 delta>0 + LCB>eps)的 L2 泛化是否优于严格 CI>0 — 若放宽后 L2 反而下降, 则说明被拒候选多为假阳性, 当前门控是正确的保守。
- **当前不修改 E 门控** (E 沿用 CI>0), 等验证结论再定。

**对论文意义 (修正后)**:
- 报告为观察现象 + 待验证假设, 不下"门控误杀"定论。
- "三瓶颈"叙事暂不追加第四维度, 待统计功效验证有结论再定。
- E 沿用 CI>0 门控; E 的优势定位在结构生长(新段搜索空间), 而非救回 delta>0/CI<=0 候选。

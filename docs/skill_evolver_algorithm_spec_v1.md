# Skill Evolver 原始设计算法级规范 v1

- 版本：v1，冻结于 2026-11-28
- 依据：`docs/skill_evolver_algorithm_spec_weekend_20261128-29.md`（任务书）+ `memory/design-drift-audit-final-20261127.md`（审计终稿）+ `docs/facet_tree_skill_evolution_design.md`（原始设计 2026-08-25）
- 性质：原始设计要求的**完整能力**的算法级规范。以后每次代码修改，不仅要检查性能是否提升，还要检查是否保留了完整算法应有的能力。Run E = 此规范的候选实现（恢复被削弱能力 + 补全从未实现能力）。

> 本规范区分"原始设计要求的能力"与"当前实现的状态"。能力编号 O01–O10；不变量 I01–I10；验收 T01–T08。代码映射基于 `skill_evolver_math.py` 冻结版 hash `ad6e21c0`。

---

## 1. 研究目标

在固定目标模型参数（DeepSeek-V3.2，单次生成，无工具/无迭代）的条件下，通过训练数据中的失败反馈，自动发现新的失败模式、生成多个不同策略、评价候选、组合并累积有效经验，使 **Skill 内容、策略模块与搜索结构均可持续进化**。

- 论文主目标：training-free Skill 自动进化带来的任务性能提升（LiveMathBench）。
- Meta-option 是 LiveMath 合法任务组成；自主发现的有效 meta 策略可正常优化，**不设置额外排除门槛**（直接否定当前 `find_uncovered_type_for_expand` L760-764 的无条件 meta-skip）。
- 不人工指定最终应出现哪一种数学解题规则；不向 S₀ 或生成器注入 SkillOpt 的已知成功策略。
- 历史测试数据可辅助诊断，但不进入当前搜索数据。

---

## 2. 状态表示

### 2.1 四类状态对象

| 对象 | 职责 | 必备属性 | 当前实现映射 |
|---|---|---|---|
| S₀ | 固定初始 Skill | 内容 hash、来源、评估协议 | `init_skill` (initial.md)，`root_slots` = S₀ 解析出的 4 段 |
| Global Incumbent | 当前整体竞争下保留的最佳 Skill | 完整模块集合、版本、评估基准、血缘 | `best_skill` / `best_node` / `best_val_delta` / `best_val_ci` |
| Archive | 保存有价值候选与不同搜索路径 | 不可变快照、父节点、候选证据、admission 状态 | `archive: list[_ArchiveNode]` (keep-losers，只增不删) |
| Adaptive Facet Tree | 组织搜索方向及资源分配 | 动态轴、关联失败模式、模块关联、活跃/停用 | `branch_axes` = **固定 4 段**（原始设计要求 adaptive，当前硬编码） |

### 2.2 必须区分的两个概念

- **Facet emergence**：创建、细分、合并、停用搜索方向（轴）。
- **Module expansion**：创建可执行的新 Skill 策略模块（section）。

两者可相关但**不强制一一对应**。一个 facet 可涉及多个模块，一个模块可服务多个搜索方向。新 module 晋升 ≠ 已实现 facet emergence。

> 当前实现将 facet 与 section 绑定（每 leaf.facet_label = 一个段名），E 需解耦：facet = 搜索方向（可动态），module = 可继承的 Skill 文本块（由 Dynamic Slot Registry 管理）。

### 2.3 Dynamic Slot Registry（E 新增，当前无）

当前 `_ArchiveNode.slots` = `{section_name: section_text}` 字典，身份 = 段名。问题：
- 段名重命名 = 身份丢失；标题冲突无确定处理。
- 跨节点继承靠"段名匹配"，叶隔离下 B-axis leaf.slots[A] 永远 = S₀（L2900 `dict(root_slots)`），A 轴晋升不传播。

**E 的 Registry 要求**（O05）：
- 以**稳定模块 ID**（非显示标题/段落位置）管理模块版本、文本、顺序、父代、所属/关联 facet、晋升与继承记录。
- archive 节点可保存不同完整模块集合；global incumbent 必须引用自己完整、可重建的集合。
- 新 section 晋升后进入 registry，后续候选默认保留（解决 Q5 回退问题）。

### 2.4 生成父代与全局竞争基准（血缘记录，O04/I02/I04）

生成父代可来自 archive（非永远 global best），保留探索多样性。但必须分别记录：

| 记录字段 | 含义 | 当前实现 |
|---|---|---|
| `leaf_source_hash` | 搜索轴/leaf 来源 | 部分有（`leaf.facet_label`） |
| `generation_parent_hash` | 实际生成父代（多父为列表） | `sampled_parent` / overlay donor parents |
| `incumbent_locked_hash` | 本次竞争锁定的 global incumbent | L3075 `_incumbent_locked_hash`（已实现 ✅） |
| `paired_parent_hash` | 实际参与配对评估的基准 | L3128 `paired_parent_hash`（已实现 ✅） |
| `candidate_hash` | 完整候选 Skill | `cand_hash`（已实现 ✅） |
| `module_lineage` | 每个模块的来源、版本、变化 | **缺失**（E 需补） |

> 从旧 archive 节点生成候选时，可在 global incumbent 上合成其局部变更，也可作为整体替换候选评估；**不能把旧父代中缺少的已晋升模块当作无意的默认丢失**（I03）。

---

## 3. 失败模式发现与动态搜索组织

### 3.1 发现流程（O01/O02，T01/T02）

1. 在允许的优化数据（train/select）上收集失败、成功及当前 Skill 覆盖情况。
2. 诊断失败的**共享机制**，而非仅 theorem_type 名称。
3. 判断现有模块是否覆盖该机制；区分"已有策略但执行不佳"与"缺少适当策略"。
4. 为有依据的共享失败模式生成多个策略假设。
5. 自主选择 refine / expand / compose / 创建新 facet 搜索方向。
6. 据真实候选反馈调整后续搜索投入。

**覆盖驱动 discovery 作为 E 首选实现**。不重新强制使用已证伪的 theorem_type 聚类键（`memory/emergence-structural-null-20260831.md` 判决：91% 题多 type，K=3 门控永不触发）；若覆盖驱动仍无法有效发现模式，可采用另一种由训练失败证据驱动的实现。

> 当前 `find_uncovered_type_for_expand`（L747-768）是覆盖驱动的雏形，但被 meta-skip 削弱。E：解除 meta-skip，让它对**所有合法失败类型**（含 meta）判定"现有段是否覆盖"，未覆盖 → 生成新模块候选。

### 3.2 动态 facet 管理（O03，T08）

| 操作 | 条件 | 当前实现 |
|---|---|---|
| 新轴候选 | 有可追溯的共享失败证据 + 独立可探索策略方向 | **未实现**（branch_axes 固定 4） |
| 轴激活 | 明确搜索职责 + 可执行候选生成路径；可先进探索池 | 未实现 |
| 轴合并 | 两轴实际解决高度重叠的失败机制 | **未实现** |
| 轴停用 | 长期缺乏边际贡献/重复搜索/机会耗尽；可重新激活 | 未实现 |
| 模块删除 ≠ 轴停用 | 已晋升模块即使对应轴停用也必须保留，除非有经整体竞争评估的删除/替换候选 | 未实现 |

> **关键纠正（审计终稿区分3）**：自主涌现**从未完成**（非曾完成后关闭）。E 需补全，但可走 9 月验证的"覆盖驱动 expand 涌现"路径——9 月 run_20260904 证明 expand 自主发现未覆盖失败类型（Quantifier/Implication Direction）并开新段 = 涌现的可行替代路径。涌现 = 自主发现结构缺口并创建模块，不限于聚类键方法。

### 3.3 搜索政策（O07，I06，T03）

- `n_parallel` 必须真正作用于候选生成路径。至少保留多个角度探索；**不能以仅改随机 seed 却输出相同策略假装广度**。
- 为结构扩展和组合提供**独立探索机会**，避免局部 refine 占满全部搜索资源。具体候选数是实验超参，不写死为算法公理。
- **不得将某合法失败类别永久排除**（I06）。过去某类别候选负收益可作为反馈或资源调度信号，但不能取代对新策略的实际评估。

> 当前 expand 无独立搜索预算（expand_every=1, expand_candidates=1），且 facet_edit 占满每轮。E：为 expand/overlay 设独立多候选机会。

---

## 4. 搜索算子规范

| 算子 | 职责 | 约束 | 当前状态 |
|---|---|---|---|
| Refine / facet_edit | 改进指定模块/slot | 保留单 slot guard，其他内容从**正确父代**继承 | guard 保留 ✅；父代语义待修正（叶隔离 slots 全 S₀） |
| Expand | 自主新增独立功能策略模块 | **不硬编码禁止 meta 或其他合法类别** | L760-764 无条件 meta-skip ❌ |
| Overlay / Compose | 组合互补策略模块 | 记录 donor、组合内容、冲突、来源 | 构造性按段拼接 ✅，但被 expand 饿死间接锁死 |
| Crossover | archive 路径间交换/重组模块 | 完整候选须重新评估 | 已实现 ✅ |
| Joint edit（可选） | 协同修改相互依赖模块 | 明确变化范围，不绕过全局竞争 | 未实现 |
| Merge / Prune | 合并/删除/简化冗余策略 | 区分搜索轴管理与 Skill 文本修改；后者经评估 | **未实现** ❌ |

### 4.1 E 必做修改

1. **移除 expand 无条件 meta-skip**（L760-764 `if lbl==meta_lbl: continue`）。旧行为保留为显式 `--legacy_meta_skip` ablation 开关。保留 paired/CI/veto 质量门控替代硬编码排除（I06）。
2. **建立动态模块注册、序列化、继承与恢复**（Dynamic Slot Registry，O05）。新 section 晋升后能真正进入下一轮候选。
3. **恢复可生成新 facet 的失败驱动路径**（O03），不能仅将创建 section 改名为 emergence。
4. **支持搜索轴合并/停用**；支持经评估的 Skill 模块合并/删除候选（O06，T08）。
5. 保留多候选探索、archive 多样性及整体 incumbent 竞争。
6. 验证 overlay 能读取新增模块 donor，可组合、保存、再次使用（O07，T07）。暂不预设重写 overlay；发现具体不兼容才针对性修复。

### 4.2 暂不做的修改

- 不因历史 Skill 长就盲目放宽 max_tokens；只有实际截断/容量证据才调整。
- 不为促成 E 首个晋升而降低 CI 门槛。
- 不把 SkillOpt/theo_iter6 的具体已知规则植入候选生成。
- 不将 Skill 变长/模块增加/facet 增加本身作为性能成功。
- 不在正在运行的 B 或冻结 D 中混入 E 行为变更（I10）。

---

## 5. 评估、晋升与实验协议

### 5.1 全局竞争（I04/I09，T04）

保留 paired_rescore / CI / veto / pool_filter。确认各路径比较基准和适用语义：

- `delta_incremental = score(candidate) − score(locked_incumbent)`，决定全局晋升。
- `delta_global = score(candidate) − score(S₀)`，记录整体优化效果。两者不混用。
- 同批候选使用锁定 incumbent。批内更新 incumbent → 重新比较或按批末固定规则处理，**不能沿用旧基准 CI 直接晋升**（跨能力测试项）。
- Archive admission 与 global promotion **分开**（I09）：局部有价值的历史候选 ≠ 允许替换当前全局最优。
- 不直接累加不同轮次含噪增量充当最终收益。
- 题级配对 bootstrap：题内 rollout 聚合后按题重采样，不把 k 次采样当 k 个独立题目。
- 各算子全局晋升标准**一致**；基于候选类型的初筛必须明确记录，不得变成某合法失败类型的永久禁令（I06）。
- 保留每题原始结果、pass rate、delta、CI、基准 hash、拒绝原因、实际调用量。

### 5.2 统一实验数据

| 层级 | 题集 | 用途 |
|---|---|---|
| 训练/诊断 | 冻结 manifest 允许的优化数据 | 搜索 |
| L1 | select=71 | 探索与候选选择 |
| L2 | test=106 | 冻结最终 Skill 后总体评估 |
| L3 | test 的 meta46/not_meta60 | 辅助诊断 |

共同模型 = 当前 DeepSeek-V3.2、同 endpoint/路由、冻结评估配置；k=3。记录实际时间、provider、模型 ID、代码版本。

**L2 强成功**：总体 Δ > 0 且 95% CI 下界 > 0。L3 非新主判据。**在读 L2 前冻结最终 Skill hash 和选择规则**；不据 L2 挑中途最佳、调整 E 或改主指标。

### 5.3 实验矩阵

| Run | 搜索宽度 | 跨轴累积 | 自适应结构 | 定位 |
|---|---:|---|---|---|
| A | 1 | 叶隔离 | 受限 | 已完成参考组 |
| B | 4 | 叶隔离 | 受限 | 宽度恢复对照（运行中） |
| C | 1 | 全局继承 | 受限 | 累积机制对照 |
| D | 4 | 全局继承 | 受限 | 宽度+累积对照 |
| **E** | **初始宽度4** | **动态 registry/全局竞争** | **完整恢复+补全** | **论文完整方法候选** |

E 初始建议：6 轮、k=3、宽度 4，expand 设独立多候选机会（数量据 smoke 实测调用量定）。**探索阶段不用 L2 结果决定参数**。

### 5.4 SkillOpt 强基线

- 不重新运行 SkillOpt 优化。
- 冻结 Skill：`/data/zhuldz/skillopt/outputs/optize_ep4/skills/skill_v0002.md`（待核 hash）。
- 空档仅重评冻结 Skill（~636 calls）。评估前核查 SkillOpt 原优化集与 test=106 交叉关系；若暴露，不包装成双方均未见过该测试集的独立确认。
- 完成→计算 E−SkillOpt 题级配对差和 CI。

---

## 6. 完整算法流程

### 6.1 进化流程

```text
S₀ (固定)
  → Global Incumbent + Archive + Dynamic Slot Registry
    → 训练/选择数据收集失败与成功反馈
      → 自主发现共享失败模式、分析现有策略覆盖
        → 动态搜索组织 (已有 facet 继续 / 新 facet 涌现 / 重复 facet 合并 / 低潜力 facet 停用)
          → 多策略候选生成 (Refine / Expand / Overlay+Crossover / Joint edit / Merge+Prune)
            → 合法性检查 / 去重 / 初筛
              → Paired Evaluation against Locked Incumbent
                → 未通过: 保留反馈存档, incumbent 不变
                → 通过: 更新 global Skill + registry + 血缘 → 新模块成可继承/可编辑/可组合对象 → 下一轮
结束: 冻结最终 Skill → L2/L3 → 逐题统计与报告
```

### 6.2 伪代码（语义约束，不要求同名接口）

```python
S0 = load_frozen_initial_skill()
G = initial_incumbent(S0)
A = initialize_archive(S0)
R = initialize_module_registry(S0)   # E 新增
F = initialize_search_facets()

for iteration in planned_iterations:
    evidence = diagnose(G, optimization_data_only)
    gaps = discover_shared_failure_patterns(evidence, R, F)   # O01, 覆盖驱动
    F = manage_search_facets(F, gaps, history=A)              # O03, 涌现/合并/停用
    jobs = allocate_search_jobs(F, gaps, operator_budgets)    # expand 独立预算

    for batch in make_batches(jobs):
        locked = snapshot(G)
        proposals = generate_candidates(batch, archive=A, incumbent=locked, registry=R)
        candidates = validate_materialize_and_deduplicate(proposals)   # O02
        reports = []
        for candidate in candidates:
            report = paired_evaluate(candidate, locked, select_data)   # I04
            log_candidate(candidate, report, locked)                   # I02 血缘
            update_archive_if_eligible(A, candidate, report)           # I09 admission≠promotion
            reports.append(report)
        winner = select_eligible_global_winner(reports, locked)        # T04
        if winner is not None:
            assert G.hash == locked.hash
            G, R = commit_complete_candidate(winner)                  # O05 注册
            update_lineage_and_search_feedback(F, A, R, G)
    checkpoint(G, A, R, F, budget, iteration)                         # I08 可恢复

final = freeze(G)
evaluate_L2_L3_once(final, S0, frozen_test_manifest)
```

---

## 7. 不变量与验收

### 7.1 每次代码变更必须满足的不变量

| ID | 不变量 |
|---|---|
| I01 | S₀、模型与数据协议在同一冻结实验内不被静默修改 |
| I02 | 每个候选能重建完整 Skill 及模块血缘 |
| I03 | 无关局部编辑不得意外丢失已晋升模块；有意删除/替换必须作为完整候选记录并竞争 |
| I04 | 所有全局晋升基于正确的 incumbent 及其配对评估结果 |
| I05 | 结构扩展、新轴涌现、局部编辑、搜索轴停用、模块删除具有不同状态转换 |
| I06 | 合法失败类别不会仅因历史一次负收益被硬编码永久禁用 |
| I07 | 搜索反馈只来自允许的优化数据；test 结果不回流当前运行 |
| I08 | 真实运行可恢复、可审计；缺失历史信息必须明示，不补造 |
| I09 | 归档不同父代保持搜索多样性，不能通过局部 admission 绕过全局 promotion |
| I10 | 关闭 E 新增行为时应通过 B/D 对照回归检查；不影响运行中冻结实验 |

### 7.2 八项算法级验收（T01–T08）

| ID | 能力 | Mock/确定性验收 | 真实 API 验收 |
|---|---|---|---|
| T01 | 自主发现 | 未预设名称的共享失败簇可进入 discovery | 从实际优化失败中提出有证据的策略缺口 |
| T02 | 候选生成 | 能生成并解析新增 module，而非仅改单 slot | 自主生成有效格式的新策略模块候选 |
| T03 | 多策略竞争 | 宽度参数生效，去重和角度分配正确 | 候选存在可核实的策略差异 |
| T04 | 正确晋升 | 正/负/边界候选、陈旧基准、不同算子均按规则处理 | 按真实数据记录接受或拒绝；不强迫出现晋升 |
| T05 | 动态注册 | 新模块晋升后进入 registry，checkpoint 可恢复 | 若真实新模块晋升，记录其注册证据 |
| T06 | 跨轴继承 | 下一次无关编辑保留全部已晋升内容 | 若有晋升模块，验证真实后续候选保留情况 |
| T07 | 组合与再优化 | 新模块能作为 donor、被组合及再次编辑 | 观察真实组合尝试及其结果 |
| T08 | 合并与淘汰 | 轴合并/停用不误删模块，删模块需竞争 | 记录实际触发或未触发；无条件不得编造成功案例 |

### 7.3 跨能力测试清单

- [ ] B/D 旧模式和 E 模式的独立回归测试
- [ ] 新 module 包含第五段或更多段时，后续编辑与序列化不得静默丢失
- [ ] archive 旧父代、global incumbent 和实际 paired baseline 不相同时，血缘仍正确
- [ ] incumbent 在竞争批次间变化时，陈旧 CI 不可用于新晋升
- [ ] 多父 overlay 可读取新增 module，重复 module ID 和标题冲突有确定处理
- [ ] 负收益 expand 被拒后，其他合法候选仍可探索该失败模式
- [ ] 轴停用/合并后有效 module 仍可被全局 Skill 继承
- [ ] 中断与 resume 后模型、manifest、候选状态和调用账本保持一致
- [ ] 结构扩展在实际算子调度中可达；不能仅存在一个从未调用的函数
- [ ] 所有运行产物包含有效配置、hash、数据 manifest、实际调用量

### 7.4 验收判据

**Mock 证明系统具备能力与正确状态转换；真实 API 证明实际生成行为及效果。** 若真实实验没有出现新模块晋升，只能说该能力的工程路径已验证、真实性能证据不足，**不得把 Mock 结果宣称为自主发现成功**。

---

## 8. 当前能力状态速查（审计映射）

| 能力 | 编号 | 当前状态 | E 动作 |
|---|---|---|---|
| 多候选探索 | O07 | n_parallel 已恢复 (Run B) | 保留 |
| 自主发现失败模式 | O01 | 预设 classify_failure_type | 覆盖驱动发现 |
| Facet 轴自主涌现 | O03 | 从未完成 (emergence OFF, EFL 未适配) | 补全 (非聚类路径) |
| Skill 新模块生长 | O02 | expand 跳 meta (L760-764) | 解除 meta-skip + 保留门控 |
| 跨模块经验累积 | O05 | 叶隔离 slots 全 S₀ | 动态 registry |
| 策略组合 | O07b | overlay 饿死 (上游不足) | 解上游后自然恢复 |
| 搜索分支合并淘汰 | O06 | 从未实现 | 补全 |
| 统计评估防退化 | — | paired/CI/veto/pool_filter | 保留 (优势) |

---

**本规范冻结后，Run E 的实现目标是让上述 O01–O07 能力全部可达并通过 T01–T08 验收。代码映射详情待 Explore agent 补全后附于 `docs/run_e_implementation_design_20261127.md`。**

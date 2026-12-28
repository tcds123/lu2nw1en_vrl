# A0fix 经验池与知识积累分析（P0-4，2026-12-25，0 API）

数据：`outputs/stage5_a2_main_v1/A0fix/journal.sqlite`（R1/R2）+ `outputs/stage5_a2_ext_v1/A0fix/journal.sqlite`（R3/R4，运行中）。
脚本：`scripts/stage5_agent_a/pool_evolution.py` → `experience_pool_evolution.csv` / `pool_evolution.json`。

## 1. A0fix 实现复核（对应任务书五个问题）

| 问题 | 实现事实 | 证据 |
|---|---|---|
| 每题最多提取多少条经验？ | **3 条**：`_a0fix_distill_user(..., num_exp=3)` + 模板 "Extract exactly 3 structured skills"；模型可返回更少 | `scripts/stage5_a2_run.py:585`、R1 70 题共 210 条 = 3×70 |
| 经验池实际容量？ | 模板 `CROSS_PROBLEM_MERGE_TEMPLATE` "output at most 12 skills"（`max_experiences=opts.pool_max=12`），**a0fix 分支无程序截断**（仅 operational 分支有 `merged[:pool_max]`）→ R1=12 条、**R2=13 条**（模型多输出 1 条） | `rounds[1]['pool']` 13 个 `[G#]`；`pool_evolution.csv` |
| 重复/相关经验如何处理？ | merge 模板要求 "**Merge** semantically identical skills into the best single version"、"Reject problem-specific"；模型自行判断合并，无程序去重 | `experience/templates.py` CROSS_PROBLEM_MERGE_TEMPLATE |
| 淘汰条件和顺序？ | merge 模板 "ordered by importance/impact" + "output at most 12"；无独立 selection 调用（与 A1 的 F3 不同） | 同上 |
| 被拒绝候选的经验是否继续保留？ | **是**：`pool, best = row['pool'], row['best']` 无条件更新；R2 被拒 but R2 pool（19301 字符）是 R3 的 `prev_pool` | `scripts/stage5_a2_run.py:660`；`resume_state_audit.md` |
| 池 → 全局 Skill 如何传递？ | `compose_global_skill(parent.render(), pool_text, v2=False)`：把父本（当前 incumbent）当作 "INITIAL SYSTEM PROMPT"，模型全文重写（不保留结构化条款） | `merge_meta`/`compose_meta`；`compose_meta.mode=legacy-v2` |

**旧版「每题最多 3 条、池容量 12」仍存在**（3 条在 a0fix 模板；12 条在 merge 模板；R2 实际 13 条是模板软约束溢出）。

## 2. 各轮统计（R1–R4，completed 12-25 14:54）

| 轮 | 训练题 | 新题 | 重复题 | 有救回槽的题 | 救回槽数 | 原始经验条数 | 轮初池 | 轮末池 | 池 SHA | 新增标题 | 删除标题 | 候选长度 | 接受 | net/best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| R1 | 70 | 70 | 0 | 31 | 80 | 210 | 空 | 12 | ebd82673c483 | 12 | 0 | 3555 | ✅ | +16/16 |
| R2 | 70 | 70 | 0 | 45 | 113 | 210 | 12 | 13 | 2b22ce9089c5 | 3 | 2 | 4522 | ❌ | +5/16 |
| **R3** | 70 | 70 | 0 | 42 | 111 | 210 | 13 | 13 | 9d8effb63fd9 | 0 | 0 | 4514 | ✅ | **+23/23** |
| **R4** | 70 | 70 | 0 | 34 | 81 | 210 | 13 | 13 | 7d6aef91b842 | 0 | 0 | 4518 | ❌ | +19/23 |

- 训练题：R1/R2 的 140 个 qid 无重复（`training_order` 四轮 280 unique，两两不交）。
- 每题成功变体分布（R1）：parent_hard=1 的 14 题 / parent_hard=0 的 56 题；有救回槽 33 题。

## 3. 池变化（R1→R2）与语义/文本区分

- 完全相同的 `[G#]` 标题行：R1 12 条中 8 条在 R2 原样保留（文本完全相同）。
- 新增 3 条：`Explicit Execution Interface and I/O Contract`、`Explicit Graph and Spatial Model Verification`、`Multi-Objective and State-Space Expansion Constraints`。
- 删除 2 条：`Explicit Byte-Level I/O Handling for Fast Parsing`、`Explicit Execution Interface Specification (Class vs. stdin/stdout)`（被合并进新标题 `Explicit Execution Interface and I/O Contract` 的语义腹地 → 语义保留但文本不同，**待分析**）。
- 文本长度：pool 16319 → 19097 字符（+17%）。
- 候选 skill 长度：3555（R1）→ 4522（R2），但 R2 被拒，committed 仍为 R1 的 3555 字符（dafd3d69779d）。

## 4. 机制判断（基于 R1/R2）

- **合并趋同**：两轮 210 条原始经验都压缩为 ~12 条同标题的通用质量条；同标题文本多轮保留（8/12 原样），说明 merge 的池趋于稳定定式（与 A0 观察到的 "R1=R2 逐字节相同" 相似但 A0fix 至少发生了 3 增/2 删）。
- **有限容量下的替换**：R1→R2 明确删除 2 条（I/O 相关两条被合并为一条），容量已满（12→13，溢出）。
- **知识未进入 Skill**：R2 的新增 3 条（含 `Explicit Graph and Spatial Model Verification`）从未进入任何 committed skill（R2 被拒）。
- **持续积累**：R1 接受后，R2 未再接受（net 5 < best 16）→ 在 R1/R2 上没有「持续提升」。



## 5. R3/R4 补充观察（2026-12-25 14:54）

- **R3 接受（net +23, rescue 45/regress 22, committed 66cf45fa4042, 4514 字符）**：R3 的 pool 与 R2 几乎一致（13 条，标题 0 增 0 删，文本相似 0.995），但 R3 的**全文重写 compose** 把 R2 池里的 3 条新增内容（class-method 接口优先、Graph & Spatial Model Verification、Multi-Objective tuple 比较）写进了技能（R1 的 3555→4514）→ net 提升。即 `R2 的新知识在 R3 经由 compose 才生效`（不是池规模变化）。
- **R4 未接受（net +19, rescue 50/regress 31, 4518 字符）**：R4 pool 与 R3 仍 99.5% 同（0 增 0 删），compose 输出与 R3 只差 ~4 字符；net 低于 best 23 → 拒绝。最终 committed = R3 技能。
- **池饱和**：R2 之后 pool 标题 0 增 0 删（3 轮池基本定式）；持续积累停滞在 13 条通用质量条目上，未再产生新知识。
- **compose 方差**：R1/R2/R3/R4 的候选技能都从同一个父本/近似同一池全文重写，net 序列 16/5/23/19（同池不同 compose 的波动 ~±9）→ gate 337 上的噪声不可忽略。
- R3 的 gate 参照：S0 hard 207；候选通过 230/337（R1 223、R4 ？）。最终技能经 Mini559 评估（进行中）。

## 6. 持续积累机制判断（R1–R4）

| 观察 | 证据 |
|---|---|
| 每轮 210 条原始经验 → 12–13 条池条目（merge 约 94% 压缩） | `experience_pool_evolution.csv` |
| R1 后池已饱和：R2 +3/−2、R3 0/0、R4 0/0 | `pool_evolution.json` |
| 池变化≠技能变化：R2 池有新内容但 R2 candidate 被拒；R3 同池重写就 +23 | 见 §5 |
| 泛化质量条目占主导（池里全都是 "Explicit …" 通用条） | R1–R4 标题同构 |
| 4 轮结束仍无算法操作条目进入池 | R3/R4 skill 无 algorithmic patterns 小节 |

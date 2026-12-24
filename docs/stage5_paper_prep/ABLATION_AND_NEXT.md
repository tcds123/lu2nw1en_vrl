# 表 5 消融方案 + 下一版创新思路（0-API 准备，Test 后不违规调整主版本）

## 1. 最小消融（仅验证机制贡献：证据锚定 / 局部更新 / 知识容量控制）

每组 1 轮 × 70 题 Train + 337 Val gate（约 70×9 + 337 ≈ 967 调用/组；3 组 ≈ 2,900 调用）：

| 组 | 证据锚定 | 局部更新 | 容量控制 |
|---|---|---|---|
| E1 无分支：A1 流程 + 整段重写（不写 patch） | ✓ | ✗ | ✓ |
| E2 无分支：随机/全局知识 + 局部 patch | ✗（证据不锚定 current_fail） | ✓ | ✓ |
| E3 无分支：无容量控制（retained 不设 12 上限） | ✓ | ✓ | ✗ |

判据（与主分析同口径）：337 Val 上相对 S₀ 的 net；配对 restricted-McNemar；bootstrap CI。报告机制的边际贡献（如 E1→A1 的 Δ）。不对 Test 做任何消融；不新增数据集/工程模块。

## 2. 下一版创新思路（机制，不是工程）

**观察（v3 训练题行为）**：
- A1 R1 在 130 个 S₀-fail 的 Val 上救回 45 个，同时回归 29 个；A0 救回 50 回归 29。两臂回归数相同，说明“新增条款”的同时会挤占/改变既有正确行为。
- A1 R2（在 R1 父本上再做知识）net +9 反而低于 R1 的 +16；候选条款 topic（Complexity & Closed-Form Formulas、Algorithm Design Pitfalls）是通用型，可能对 S₀-pass 题产生干扰。
- A1 的 clause 使用 evidence 的 trigger/scope 做锚定，但 Compose 生成的条款未显式记录“适用条件”，Solver 读 Skill 无法知道何时该用/不该用。

**方向 A：情境适用性（Conditional Knowledge）**
- 在 Clause 中强制包含 `When:` 与 `Do NOT:` 两个字段（从 evidence.trigger/scope 派生），在 Compose 时由程序校验 clause 结构。
- 门控/评估时把 Skill 的每个条款映射到题目域（qid 的 difficulty/domain），监控“跨域回归”。（成本：0；改 schema）

**方向 B：全局行为干扰检测（Interference-aware gating）**
- 目前 gate 只看 net（rescue-regress），不区分“新增条款带来的救回”与“重写共同导致回归”。建议 Compose 只允许 add（不动 S₀ clause）到某个上限，且门控报告 regress 来源（是否由已存在条款改写导致）。
- 在 Val 上固定 S₀-pass 抽样 30 题做“干扰探针”：新增条款若令这些题从通过变失败，命中则拒绝该 patch（pre-commit guard，不触碰 Test）。
- 实测数据：v3 A1 R1 的 regress=29，其中多数来自 S₀-pass 题；分析这 29 题的失败原因与新增条款的关联是下一步 0-API 工作。

**方向 C：知识容量与选择（Capacity & Selection）**
- 目前固定 12 条上限 + 一次 selection（cap 1024）。可对比“容量 = 12 vs 6 vs 无上限”的净收益曲线（即 E3 消融），以及 selection 淘汰样本的语义特征（重复、低迁移）。

## 3. 可视化模板（matplotlib，待数据）
- Fig1: 两臂在 337 Val 上 net 轨迹（R1→R2，accepted/拒绝标记）。
- Fig2: 配对 2x2：A1 vs A0（b/c/discordant 热图 + McNemar p 标注）。
- Fig3: 知识累积计数：evidence occurrences → retained（12）→ patch clause（2）→ committed（R1/R2）。
- Fig4: Test 后：4 臂准确率 + 95% CI 误差条 + 推理 token 成本对比（双轴）。

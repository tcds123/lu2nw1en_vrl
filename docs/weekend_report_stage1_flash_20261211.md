# 周末报告 · 阶段一：Flash Thinking Failure-driven Evolution 完整结果 (2026-12-11)

> **12-14 离线复核（0 API，以此为准）**：92 次请求、8.4h、最终 S₀ 未变成立。`launch.log` 共 87 条 `length + empty content`，其中 82 条长推理、5 条短推理；后者与 2048-token 优化调用位置吻合，不能把 87 条全算成 32K 作答。`evolver_log.json` 确认 **5 次算子尝试、3 个候选实际入评**：2 个 facet edit + 1 个全局 expand；Hypotheses 编辑未过护栏，第二个 expand 未通过单段检查。分支标签是题面关键词启发式（**5 条 Meta-options 标签、1 条 iff 标签**），不是推理行为归因。运行目录未保留逐调用完整 reasoning/usage，无法证明「模型没执行策略」或「Meta-options 导致截断」。能确定的是：在这 6 题与该协议下，三份受评候选均未给出可评分答案，端到端 Δ 与配对 CI 下界均为 0，没有可供晋升的信号。下文保留原报告，冲突口径以本注为准。详见 `docs/phase2_issues.md` 对应条目。

## 0. 结论速览 (情况 C：所有候选仍零作答)

V4.1-Flash (Thinking, 32K) 在 6 道 LiveMath select 定理题上，**Skill Evolver 三分支全部候选 (3 facet_edit + 2 expand = 5 个候选评估, 含 3 个独立 skill) 均 delta=+0.000, 0 晋升**，最终 best skill = S₀ 本身（hash 68571cb2a6 未变）。**87 次 32K 采样 100% length 截断、content 全空**。

**核心发现**：Evolver **找对了失败方向**（诊断 Meta-options 失败模式，expand 候选自主生成 6 步决策程序直击症结），但 32K 预算下模型**根本无法执行任何策略就已被截断**——策略正确性与"能否改变模型行为"是两回事。

## 1. 实验配置 (冻结)
| 项 | 值 |
|---|---|
| 模型 | volcengine-deepseek-v4.1-flash (Thinking, effort=5) |
| 预算 | max_tokens=32768, 128K ctx, 强制流式 |
| 题目 | 6 道固定 select: 202601:45, 202602:12, 202512:51, 202511:19, 202512:38, 202512:2 |
| 搜索 | v2 facet_tree 3 分支, iters=1, n_parallel=2, eval_k=1, expand_candidates=2, crossover/overlay=OFF, paired_rescore=ON |
| 并发 | workers=4, 无累计硬限 |
| 诊断 | TF_CAPTURE_REASONING=1 (截断时 reasoning 头+尾摘录进入诊断) |

## 2. S₀ 基线
6/6 题 pass_rate=0.0 (全 length 截断, content 空)。S₀ skill 1017c, hash 68571cb2a6。

## 3. 三分支结果

| 分支 | facet | 诊断失败模式 | 候选 hash | op | 候选字符 | Δ vs S₀ | 决策 | 核心策略 |
|---|---|---|---|---|---|---|---|---|
| 1 | Option Comparison | Meta-options (2/2) | 7852686b43 | facet_edit | 1282c | +0.000 | KEEP-PARENT | 加"验证能否证更强结论" |
| 2 | Theorem-Level Precision | Meta-options (2/2) | fa32fb1ca3 | facet_edit | 1420c | +0.000 | KEEP-PARENT | 加"丢弃夸大/更弱选项" |
| 3 | Hypotheses | Meta-options(1)+`Implication vs biconditional`(1) | (见 expand) | expand | 2885c | +0.000 | KEEP-PARENT | 6 步 Meta-Option Strengthening Test |

注：展开候选 `23f9a6f031` 属 expand 算子（facet="expand:Meta-Option Strengthening Test"），技术上挂第 3 分支的 expand 产出。

### 3.1 特别分析：三分支失败模式与策略异同
- **失败模式**：Meta-options ("证明更强结论") 主导 (4/6 题)；分支 3 首次出现 `Implication vs biconditional (单方向 vs 当且仅当)` (1 题) → **evolver 能发现不同失败维度，非完全重复**。
- **策略差异**：三个候选编辑落在不同 facet、内容确有差异：
  - 候选1 (Option Comparison)：教"验证是否能证更强结论"——方向可疑（可能加剧过度证明）。
  - 候选2 (Theorem-Level Precision)：教"丢弃夸大/更弱选项，选精确保留结论者"——方向更正确。
  - expand 候选：6 步决策程序，明确"Count only what the theorem explicitly states"，**最直击症结**。
- **但全部 delta=0**：策略内容再正确，32K 预算下模型推理不完即截断，无法体现差异。

## 4. 每分支实际调用成本
- 总调用 = 92 次 (budget_snapshot: n_requests=92, n_attempts=92, n_budget_exceeded=0, wall_elapsed=30327s ≈ 8.4h)。
- 32K 采样 = 87 次 (S₀ 6 + 诊断 18 + 候选评估 63)，**全部 length 截断**。
- 平均单次 ~15-30 分钟 (32K thinking 打满)。

## 5. 截断 vs API 异常区分
- **全部 87 次均为正常 length 截断** (finish=reason=length, content 空)。
- **0 次 API 异常** (无 timeout/network/grader 错误进入数学计分)。
- budget_guard n_budget_exceeded=0。

## 6. 完成率 / 截断率 / 相对 S₀ 变化
- 完成率 (content 非空) = **0/87 = 0%**
- 截断率 = **87/87 = 100%**
- 正确率 Δ (每候选 vs S₀) = +0.000 (所有候选、所有 6 题逐题均 0)
- S₀ 绝对 pass = 0.0

## 7. 最佳候选与 Evolution Tree 节点
- **Best = S₀ (n00004_68571cb2a6 / hash 68571cb2a6)**，无晋升。
- 树 7 节点：n00001 根、n00002/3/4 三 fresh 分支头、n00005(候选1)/n00006(候选2)/n00007(expand候选) 三候选，均父=n00004。
- 候选全文已存 blobs (7852686b43/fa32fb1ca3/23f9a6f031)。

## 8. 情况判定与下一步建议
**情况 C：所有候选仍零作答** → 按用户规则：停止当前方向昂贵扩展，形成负向研究报告。

**负向结论（探索边界）**：
- V4.1-Flash Thinking 在 LiveMath 定理题上，**有限预算 (16/32/64K) 内模型持续推理不收敛**，无需证"发散"，但**预算内不切换作答**是确定事实。
- Skill 层面无法突破：即使 evolver 生成直击症结的决策程序，模型在 32K 内也来不及执行。
- **瓶颈不在 Skill 策略，在"模型推理长度 vs 预算"这一根本约束**。

**下一步建议（不自动执行，交用户决策）**：
- 不扩大至 64K/128K（用户已定）。
- 不重复相同候选生成方式。
- 值得探索的**新研究假设**（不同于 Meta-options）：
  1. **预算-收敛关系**：若强制模型"先给答案再推理"（如 system 层要求首段输出 label），能否在 32K 内至少产生非空 content？——需新机制，非当前 evolver。
  2. **该数据集是否不适合该模型**：V4.1-Flash 的推理风格与 LiveMath 定理选择题可能系统性不匹配；换模型 (GLM Non-thinking) 是否作答率显著更高，比继续在 Flash 上加 Skill 更有信息量。
- **建议**：Flash Thinking 方向本轮到此为止，转向 GLM LiveMath 跨模型（Stage 4，已就绪）——这与"不自动追加昂贵实验"一致。

## 9. 产物
- 架构/产出: `outputs/xmodel/evolution_tree_v41flash_think/` (7 节点 + 4 blobs)
- 运行目录: `outputs/xmodel/v41flash_failure_evo_20261211_103532/run_20261211_103534/` (gate_trace 4 行含 budget、s0_cache、tree_iter1、best_skill_evolved)
- 论文档案: `paper_results/flash_thinking_failure_evo/README.md`
- 过程日志: `docs/runF_flash_thinking_20261210.md`, `outputs/xmodel/_probe/`

# Flash V4.1 Thinking — Failure-driven Evolution 探索档案

> 独立于 `memory/` 与 select71/test106 历史档案。本目录专记录 **Flash V4.1-Flash (Thinking) 在 LiveMath 定理题上的失败驱动进化探索**。
> ⚠️ 口径：本目录所有数字属于 **探索性实验**（6 题小样本、32K 预算、Thinking），**不是**正式 select71/test106 结果，**不得与** LEAF2 历史 test106 +8.18pp、Run F select71 结果混用。最后更新 2026-12-11。

## 1. 背景与假设

- 目标模型：`volcengine-deepseek-v4.1-flash`，Thinking ON，reasoning_effort=5，max_tokens=32768。
- 现象：在 LiveMath `livemathematicianbench_1-3-6_seed42` 的真实 select 题上，V4.1-Flash **几乎必然把推理写满 32K/64K 预算、`finish=length`、content 为空、无最终答案**（可作答率≈0）。非 Thinking 对照同样长、同样答不出。
- 研究假设：**Skill Evolver 能否仅凭真实截断失败证据，自主发现让模型在有限预算内收敛作答的策略**（不预埋"先给答案/限长"规则）。

## 2. 实验配置（冻结）

| 项 | 值 |
|---|---|
| 模型 | volcengine-deepseek-v4.1-flash (Thinking, effort=5) |
| 路由 | aimp-glm/v1 + glm-5.2 key（V4.1-flash 唯一授权路由，实测与 GLM 按模型独立限流、不冲突） |
| 预算 | max_tokens=32768；128K ctx；强制流式 |
| 数据集 | LiveMath select 固定 6 题：202601:45, 202602:12, 202512:51, 202511:19, 202512:38, 202512:2（短/中/长混合） |
| 搜索 | v2 facet_tree 核心候选生成（3 分支），iters=1, n_parallel=2, eval_k=1, eval_k=1, crossover=OFF, overlay=OFF, paired_rescore=ON |
| 并发 | workers=4；无累计 calls/token/时间硬限 |
| 持久化 | Evolution Tree（`outputs/xmodel/evolution_tree_v41flash_think/`） |
| 失败诊断 | TF_CAPTURE_REASONING=1：截断时用 reasoning 头+尾摘录进入诊断（非空 content） |

## 3. 结果（已完成，12-14 离线复核）

5 次算子尝试，3 个候选进入评估（2 个 facet_edit + 1 个全局 expand），均 Δ=0、CI 下界=0、0 晋升；best 仍是 S₀（`68571cb2a6`）。Hypotheses 分支没有通过结构护栏的编辑。全局 expand `23f9a6f031` 生成 6 步 Meta-Option Strengthening Test；另一个 expand 未过单段护栏。92 次请求、8.4h；87 条 `length + empty content` 日志包括 82 条长推理与 5 条和短优化请求吻合的记录，不能视作 87 次 32K 作答。

### 3.1 S₀ 基线
6/6 题 pass_rate=0.0（全部 length 截断、content 空）。

### 3.2 分支结果

| 分支 | facet | 诊断失败模式 | 候选 | 候选 hash | Δ vs S₀ | 决策 | 核心策略 |
|---|---|---|---|---|---|---|---|
| 1 | Option Comparison | Meta-options "证明更强结论" (2/2) | 1 | 7852686b43 | +0.000 | KEEP-PARENT | 加"验证是否能证更强结论" |
| 2 | Theorem-Level Precision | Meta-options "证明更强结论" (2/2) | 1 | fa32fb1ca3 | +0.000 | KEEP-PARENT | 加"丢弃夸大/更弱选项，选精确保留结论者" |
| 3 | Hypotheses | Meta-options (1) + implication vs biconditional (1) | 0 | — | — | 编辑未过护栏 | — |
| 全局 | Expand | Meta-options | 1 | 23f9a6f031 | +0.000 | 未晋升 | 六步 Meta-Option Strengthening Test |

### 3.3 特别分析：三分支是否重复发现同一失败模式
- 分支 1、2 均诊断出 **同一系统性失败模式 Meta-options**（模型纠结于证明更强结论），但候选编辑落在**不同 facet、策略内容不同**。
- **分支 3 (Hypotheses) 首次出现第二类失败模式**: `Implication vs biconditional (one-way vs iff)` (单方向 vs 当且仅当) — 与 Meta-options 各 1 题。→ **打破"三分支完全重复"假设**: evolver 能发现不同失败维度。
- 三个诊断子集共 6 题，关键词标签为 Meta-options 5、implication vs biconditional 1。Meta-options 也可能来自默认回退，不能据此判定模型围绕更强结论反复推理或把它归为截断根因。两个入评的 facet 编辑与一个全局 expand 确实写出了不同策略，但均未提高有限预算内的作答率。

## 4. 产物位置
- Evolution Tree 节点/blobs：`outputs/xmodel/evolution_tree_v41flash_think/`
- 运行目录（gate_trace、s0_cache、budget_ledger）：`outputs/xmodel/v41flash_failure_evo_20261211_103532/run_20261211_103534/`
- 启动脚本：`scripts/runF_flash_thinking_failure_evo.sh`
- 完整过程日志/探针：`docs/runF_flash_thinking_20261210.md`、`outputs/xmodel/_probe/`

## 5. 基线口径严格声明 (2026-12-14 核实)

**Flash 无有效的 select71 k=3 全量 213 采样基线。** 论文引用时必须注明：

- **有效证据**：6 道 select 题、流式修复后（Issue #199 之后）、87 条采样（含 82 长推理 + 5 短优化请求），**全 length 截断、content 空**。这是**探索性小样本**，非全量基线。
- **作废数据**：`outputs/xmodel/v41flash_think_20261210_113123/` 有 71 题 k=3 全 0 cache，但该 run 在 **12-10 11:31 启动，早于 Issue #199 非流式 BUG 修复**，S₀ 全 0 系**非流式读超时假 0（INVALID）**，与"旧非流式全零 S₀ 作废"同源，**不得作为 Flash 全量基线**。
- 因此：**Flash 的"零作答"结论建立在小样本探索上**，不能声称"71 题全量验证 Flash 全 0"。若论文需要 Flash 全量基线，须用流式修复后的正确配置重新跑 select71 k=3（当前未做，非本周末授权范围）。

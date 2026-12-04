# Gemini 审查意见分析报告与修改建议

日期：2026-12-04。对象：`20261203_gemini/REVIEW.md`（与 `20261202_gemini/REVIEW.md` 对照参照）。

**使用说明**：本报告已拆分为两块完全独立的内容。第一部分 ▼ 是 APPS-Plus 线路（可直接复制到该线相关文档/回复中），第二部分 ▼ 是 LiveMath 线路（同样独立使用）。

---

---

# 第一部分：APPS-Plus 代码数据线 — Gemini 审查意见分析

> 此部分可独立复制使用。涵盖 Pro/Flash Evolver + SkillOpt 在 APPS-Plus 上的全部审查发现。

---

## A.0 背景与审查能力边界

### 实验概述

| 项 | 内容 |
|------|------|
| **实际运行的进化器** | `tf_skill_optimizer_appsplus.py`（经验蒸馏 → 合并 → LLM 全局重写） |
| **评测后端** | `appsplus_eval_v2.py` / `appsplus_eval_runner.py`（stdin / fncall 双路由) |
| **数据集** | APPS-Plus seed42：train 790 / val 395 / test 2765（全部 interview 难度） |
| **已跑实验** | Flash SkillOpt、Flash Evolver（Arm1）、Pro Evolver（Arm1） |
| **S₀ 基线** | Flash 72.44%、Pro 79.82% |

### 审查能力边界

⚠️ **APPS-Plus 真实运行的进化器源码 `tf_skill_optimizer_appsplus.py` 未纳入 `for_review/code/`**。Gemini 审查基于产物文件（JSON 日志、评测缓存、配对报告）进行统计一致性复算。所有关于代码机制的诊断均为**产物反推级推断**，不能直接作为源码行号级证据。修复前必须先将真实源码归档入库。

---

## A.1 Pro Arm1 −0.71pp 的统计复算

**审查方法**：从 `outputs/rq3_pro_arm1_analysis/` 下的 JSON 产物文件（`rq3c_paired_report.json`、`arm1_test_combined.json`、`arm1_test_summary.json`）进行零 API 四格表精确复算。

### 复算结果

| 指标 | 值 | 来源 | 说明 |
|------|------|------|------|
| 有效配对总数 | 2676 | `rq3c_paired_report.json` | 剔除无效后的共同题集 |
| 双过 (both pass) | 1951 | 同上 | S₀ 和 Arm1 都通过 |
| 双错 (both fail) | 374 | 同上 | 两臂都失败 |
| 救回 (rescue) | 166 | 同上 | S₀ 失败、Arm1 通过 |
| 回归 (regress) | 185 | 同上 | S₀ 通过、Arm1 失败 |
| **S₀ hard_rate** | **79.82%** | (1951+185)/2676 | 正确值 |
| **Arm1 hard_rate** | **79.11%** | (1951+166)/2676 | 正确值 |
| **净增益** | **−19 题 = −0.71pp** | 166−185 | — |
| **McNemar 双侧精确 p** | **0.3367** | exact binomial | 不显著 |
| **条件精确 95% CI** | [−2.11, +0.70]pp | 基于不一致题数 n=351 | — |

### README 记载的数字偏差

| README 表述 | README 值 | 实际值 | 偏差原因 |
|------|------|------|------|
| S₀ pass 数 | 2141/2689 | 2136/2676 | 混用了跨快照分子分母（早期 S₀ 快照缺 76 题） |
| Arm1 pass 数 | 2131/2707 | 2117/2676 | 同上 |
| Arm1 skill 长度 | 3494 chars | **3361 chars** | iter2/3 被拒后回滚至 iter1 |
| thinking mode | README 未提及不一致 | 脚本设 `false`，产物记 `server_default` | 配置前后不一 |

**修改建议**：论文中所有 Pro Arm1 数字统一使用上表复算值。

---

## A.2 val=0.6083 的精确代数重建 — 本次审查最硬核发现

**审查方法**：将 `val_s0_cache.json`（val100 前缀）与 `tf_run_log.json` 逐位对齐，精确还原 baseline_val.pass=0.6083 到小数点后 16 位。

### 代数分解

```
val_s0_cache.json 包含 100 题：
├── 96 道 agent_ok=True 有效题
│   └── hard 通过率 68/96 = 70.83%
│   └── soft pass_rate 之和 = 72.8333333333
│   └── 有效 soft 均值 = 75.87%
│
└── 4 道 agent_ok=False 题 (id: 4199, 4232, 5445, 7067)
    └── 每道 pass_rate 被写入哨兵值 -3.0
    └── 4 × (-3.0) = -12.0

代码未过滤 agent_ok，直接对全部 100 题求均值：
  baseline_val.pass = (72.8333333333 + (-12.0)) / 100 = 0.6083333333333333
  ✅ 与 tf_run_log.json 登录值精确匹配（16 位小数）
```

### 这个数字造成的叙事污染

0.6083 后来被拿去与 **test hard_rate 0.7982** 对比，从而虚构出 **"19pp val/test 分布鸿沟"**。Gemini 精确测算各成分贡献：

| gap 成分 | 贡献 | 性质 |
|------|------|------|
| 4 道 -3.0 哨兵污染 | 10~15pp | **纯算术假象** |
| soft vs hard 指标混用 | ~2pp | 指标口径不一致 |
| val[:100] 前缀抽中双倍 fn-call 题 (21% vs test 10.52%) | ~5pp | 小样本前缀偏差 |
| 剩余真正差距 | ≤4pp | 在有限样本 SE 范围内 |

**修改建议**：论文中**删除所有**基于 val 0.6083 与 test 0.7982 对比得出的 "分布鸿沟" 叙事。改用清洗后的可比口径（有效 hard rate 70.83% vs test 79.82%），并标注 n=96 的有限样本 SE。

---

## A.3 `eval_on_routed` 零退化盲区 — 门控缺陷根因

**审查方法**：基于产物数据和 README 描述的行为推断（源码未打包，无法直接审计该函数）。

### 机制还原

`eval_on_routed` 在 val100 上的实际行为：
1. **识别到 56 道 S₀ 已通过的 stdin 题 → 不测试候选在这些题上的表现 → 默认退化=0**
2. 仅在剩余 44 道题（S₀-fail 题 + fn-call 题）上跑候选 → 得到总分 78.833/100
3. 隐去的 56 道 S₀-pass 题：按 test 上 8.66% 退化率估算 → 实际约丢失 4.8pp
4. 在 val100 上：**无路由净收益预期已是约 −1.7pp**（与 test 的 −0.71pp 完全一致方向）

### 门控公式层面的诊断

门控优化的目标是单向 Oracle 路由上界：
$$E[\max(S_0, S_{new})]$$

即：只奖励救回、零惩罚回归。

但论文真正衡量的是独立部署净收益：
$$E[S_{new} - S_0]$$

在基线 $p_0 ≈ 80\\%$ 的强模型上，可退化基数（80%）≈ 可救回基数（20%）的 **4 倍**。任何只测救回、不测 S₀-pass 保持率的门控，都会在数学上选出 "激进取救回但净收益为负" 的候选。

### 为什么 val γ 上看到 +0.93 而 test 上拿到 −0.71pp？

这一反差在 Gemini 的还原下完全自洽——**它不是因为 val/test 异分布导致的门控过拟合，而是因为 val 上的门控计算方法本身就只计算了救回而不算退化代价。** 门控出错发生在更上游：它优化的目标函数与 test 考核的目标函数根本不是同一个。

**修改建议**：论文中明确说明当前门控的局限性（`eval_on_routed` 目标函数错配），作为 "方法需要改进的方向" 而非 "实验失败". G11 Step 4 给出具体修复方案（改为 Val395 全题配对净收益门控）。

---

## A.4 训练池分析：21 题不是方法的固有上限

**审查方法**：产物反推 + 数据集结构分析。

### 发现

| 项 | 值 | 说明 |
|------|------|------|
| `train_s0_cache.json` 题目数 | 80 题 | 取自 `train790` 的前 80 题（硬截断） |
| 其中 hard==0 题 | 21 题 | — |
| 含 infra (-3.0) 题 | 4 题 | 直接虚增 `train_mean_best_delta=25/21=1.19` |
| 有效合法失败 | **17 题** | agent_ok=True 且 hard==0 |
| 全量 train790 预估合法失败 | ~150 题 | 及物性远大于 17 题 |

### 判断

1. **21 题不是方法学上的固有天花板**——全量 train790 本身就有 790 道题，是历史脚本只截前 80 造成了小池。
2. **同题重采样不能替代扩池**——重采样只能滤除偶发手滑型假失败，不能增加错误类型的覆盖度。
3. **max_pool=12 的 20:1 强压缩**——将百余条单题经验强压成 12 条再一次性重写 ~3400 字全局提示词，会抹平细粒度接口条件（如 class Solution vs stdin 分支），造成跨题型规则串扰。

**修改建议**：
- 论文中标注：当前 Pro Arm1 的训练池（17 道有效失败）是实验配置选择（前 80 截断），非方法上限
- 下一步方案：扩至清洗后 train790 + 解除 max_pool=12 跨接口混压

---

## A.5 Flash 对照表缺失

**审查方法**：产物级全量复算，对照 `outputs/appsplus_static_s0_2765/run_summary.json` 与 `flash_audit.json`。

### 统一 2765 题口径对比

| 臂 | 通过数 | Hard Rate | vs S₀ Δ | p 值 |
|------|------|------|------|------|
| S₀ | 2003/2765 | 72.44% | — | — |
| SkillOpt (最优) | 1956/2765 | 70.74% | **−1.70pp** | ≈0.019 ⚠️ 显著退步 |
| Evolver Arm1 | 2077/2765 | 75.12% | **+2.68pp** | 8.0×10⁻⁴ ✅ 显著正向 |
| Evolver vs SkillOpt | — | — | +4.38pp | 3.3×10⁻⁸ |

### README 的表述偏差

README 第 50 行仅列 Flash SkillOpt 在 n=300 上的 +1.0pp(p=0.72)，隐去了**同一 SkillOpt 最优 skill 在全量 2765 题上显著退步 −1.70pp(p≈0.019)** 的关键信息。

更关键的是：**SkillOpt 同样是在 100 道选择集上从 0.58 选出 0.64 后在 2765 题上倒赔 −1.70pp**。这意味着 "100 题小选择集 + 激进全局重写 → 全量回归" 是跨方法普遍存在的风险，不是 Evolver 的特有缺陷。

### Flash Arm1 +2.68pp 的当前证据局限性

1. 历史响应未保存原始 `response`（仅存 `response_chars`），v2 评测器无法重判
2. 包内训练日志（11-18）与最终 skill 文本缺失
3. 不能直接把 Flash +2.68pp 与 Pro −0.71pp 做动量/模型强弱归因——两者混杂了基线高度、合法失败池规模和门控缓存污染程度

**修改建议**：
- 论文中报告统一 2765 题口径的完整 SkillOpt vs Evolver vs S₀ 三臂对比表
- Flash +2.68pp 标注为 "历史评测口径下的初步正向证据，待 v2 评测器全量复判"
- 不等样本跨模型对照表必须修正

---

## A.6 APPS-Plus 线修复优先级（MVF）

| 优先级 | 行动 | API 预算 | 说明 |
|------|------|------|------|
| 🔴 **P0** | 将真实运行的进化器源码 (`tf_skill_optimizer_appsplus.py`) + v2 评测器完整源码 + Pro/Flash 受测 frozen_skill.md 全文及 SHA256 归档入库 | 0 | **不完成此项，所有归因均不可靠** |
| 🔴 **P0** | 强制断言 `agent_ok is True`：严禁 -3.0 哨兵进入任何均值、max 比较或训练池构建 | 0 | 根治 A.2 的测量污染 |
| 🔴 **P0** | 门控改造：从 `eval_on_routed`（单向上界）改为 Val395 全题配对净收益门控（同时测 S₀-fail 救回与 S₀-pass 退化，仅当 net_delta>0 且 CI 下界达标时才接受候选） | 0 代码 + ~800 API 验证 | 根治 A.3 的门控错配 |
| 🟡 **P1** | 扩至清洗后 train790 合法失败池 + 按 stdin/fncall 分区经验池（解除 max_pool=12 跨接口混压） | ~400 API | 根治 A.4 的信号量瓶颈 |
| 🟡 **P1** | Flash + Pro 在**完全相同**的清洗协议与门控条件下各跑 1 次确认性对照，在独立确认集上报告完整四格表 | ~800 API | 论文最核心的确认性实验 |

---

## A.7 APPS-Plus 线论文叙事建议

**当前叙事（需废弃）**：
> "Pro 倒赔 −0.71pp 证明强模型上方法天花板效应 / Flash 只 work 在弱模型上"

**替代叙事**：
> "在 APPS-Plus 2676 道共同有效配对测试题上，当前进化器在 Pro 上取得 166 道救回与 185 道回归（净 −0.71pp，McNemar p=0.34），在 Flash 上取得 +2.68pp（p=8×10⁻⁴）。
>
> 二者差异可用统一收支方程 $Δ=(1-p₀)r − p₀q$ 自洽解释：Pro 的退化率 q=8.66% 实际上比 Flash 的 10.0% 更低，但因其基线 $p₀$ 更高，可退化基数（80%）是可救回基数（20%）的四倍，无回归门控的全局增补必然遭遇退化抵消。
>
> 实验中同时暴露出当前方法学的关键瓶颈：门控目标函数（Oracle 路由上界）与测试考核目标（独立部署净收益）不一致。修复该错配后，是否能在 Pro 上逆转净收益方向，是下一步实验的核心问题。"

---

---

# 第二部分：LiveMath 数学数据线 — Gemini 审查意见分析

> 此部分可独立复制使用。涵盖 LiveMath Run A–E + SkillOpt + AIME 的全部分审查发现。

---

## B.0 背景与审查能力

### 实验概述

| 项 | 内容 |
|------|------|
| **实际运行的进化器** | `skill_evolver_math.py` / `skill_evolver_math_e.py`（Facet-Tree 多算子进化器，**源码已完整在 `for_review/code/` 中**） |
| **评测后端** | `tf_global_v2_math.py`（LiveMath MCQ 评测，**源码已在 `code/` 中**） |
| **数据集** | LiveMath：177 道五选一单选定理题（强真 + 弱真推论 + 3 假命题） |
| **历史 split** | select 71 / test 106（177 题全集严格闭合，零重叠） |
| **包内打包 split** | train 35 / val 18 / test 124（2:1:7 种子切分，与历史 split **不同但无数据泄漏**，因为 test106 ⊂ test124 但 select71 与 train35/val18 零交集） |
| **已跑实验** | Run A、B、C、D、E + SkillOpt（LLM 文本优化基线） |
| **S₀ 基线** | 整体 33.6%~36.8%。注意 S₀ 在不同题类上表现截然相反：not_meta 题上 40.6%~46.9%（远超随机 20%），meta 题上仅 3.4%~8.6%（连随机 20% 都不到） |

### 审查能力

✅ **源码级完整审计**：所有数学线核心代码均在 `code/` 中，可以直接定位到具体行号。以下 B.4/B.5 的代码缺陷发现均为直接源码证据。

---

## B.1 LiveMath 并非 "全线 0 晋升"

**审查方法**：从全部 5 份 `L2_L3_test_results.json`（Run A/B/D/E + SkillOpt，含 Run C 的 0 晋升臂）进行逐题 Δ 精确复算。每题 1000 次 Bootstrap 计算 95% CI。

### 全量六臂对照表

| 实验臂 | 配置要点 | 晋升数 | 隐含 S₀ (%) | 总体 Δ (95% CI) | meta_46 Δ (95% CI) | not_meta_60 Δ (95% CI) | meta 对总体 Δ 贡献 |
|------|------|:---:|:---:|------|------|------|------|
| **Run A** | n_par=1, 叶隔离, meta-skip | 2 | 36.79 | +3.77 [−1.57, +8.49] | **+10.14** [+3.62, +17.39] | −1.11 [−8.33, +6.11] | +4.40pp |
| **Run B** | n_par=4, 叶隔离, meta-skip | 3 | 33.65 | **+6.60** **[+1.26, +12.58]** ✅ | **+13.04** [+7.25, +20.29] | +1.67 [−6.67, +10.00] | +5.66pp (85.7%) |
| **Run C** | n_par=1, global_inherit | 0 | (sel: 20.19) | 0.00 (best==S₀) | 0.00 | 0.00 | — |
| **Run D** | n_par=4, global_inherit | 1 | 35.22 | +2.52 [−2.20, +7.86] | **+10.87** [+3.62, +18.84] | −3.89 [−10.56, +2.78] | +4.72pp |
| **Run E** | n_par=4, 解禁meta-expand + 动态轴 | 1 (expand) | 34.59 | **+6.92** **[+0.94, +12.58]** ✅ | **+18.12** [+10.87, +26.09] | −1.67 [−8.89, +5.56] | +7.86pp |
| **SkillOpt** | LLM 文本优化 (v0002) | — | 35.85 | +1.26 [−4.40, +6.92] | **+11.59** [+4.35, +19.57] | −6.67 [−15.00, +1.67] | +5.03pp |

### 颠覆 README 的四个关键结论

1. **Run B (+6.60pp) 和 Run E (+6.92pp) 的总体 bootstrap CI 下界均 >0，统计显著为正。** 推翻了 README "LiveMath full run 仍未突破" 的片面叙事。

2. **但 100% 的正收益集中在 `meta_46` 捷径子集（+10.1~+18.1pp），`not_meta_60` 纯定理子集上全线跨零（−6.7~+1.7pp）。** 4 个负方向、1 个微正方向，CI 全部深跨零。

3. **Run C 的 0 晋升不是因为跨轴继承有害。** 代码行 `math.py:3029-3031` 的条件式 `_inherit_active = args.global_inherit and md5(best_node.skill) != md5(leaf.skill)` 在 Run C 的 `n_parallel=1` 下从未满足：因为采样太少，best_node 全程等于 S₀，`_inherit_active` 全程为 `False`。Run C 实质上只是 Run A 的另一次随机采样重复，完全没有激活跨轴继承机制。

4. **Run B 与 Run E 之所以总体显著，恰恰因为它们各自通过不同路径写出了显式 meta 规则。** 检查最终 skill 文本发现：Run B 在 Option Comparison 段塞入了针对 `"a stronger result can be proven"` 的判据，Run E 通过 expand 新增了独立的 `## Meta-Option Literal-Text Matching` 章节。一旦解除 meta-skip 限制，Run E 立即把 meta_46 推高到 +18.12pp（是 Run B 的 +13.04pp 的 1.4 倍），但 not_meta_60 仍然是 −1.67pp——**expand 只放大了捷径捕获效率，完全没有触及真数学推理。**

---

## B.2 题库物理根因分析：捷径在题目侧不在模型侧

**审查方法**：逐题解析 `data/livemath_raw/qa_202511~202602_final.json` 全部 177 道题的 `mcq` 原始字典结构。

### 题库构造机制（逐题验证）

每道题由 1 条原论文强真定理 + 1 条弱真推论（字段 `meta['weaker_true_label']`，177/177 全题存在） + 3 条假命题（`false_labels`）构成。

| 题型 | 数量 | 占全库 | 构造 |
|------|------|------|------|
| **meta 题** | 85 | 48.0% | 强真定理被替换为固定句 `"One of the remaining options is correct, but a stronger result can be proven."` |
| **not_meta 题** | 92 | 52.0% | 保留强真定理为选项 A，纯粹五选一抉择 |

### 捷径性质

- `"One of the remaining options is correct, but a stronger result can be proven."` 在 **85 道 meta 题中出现即 100%（85/85）为正确答案**
- **全库 0 道题将该句作为干扰项出现**

这是人工构造题时的**单向捷径**：识别该句 → 直接选它 → 得分 = 正确。

### S₀ 为什么在 meta 题上比随机还差？

| S₀ 表现 | meta 题 (85) | not_meta 题 (92) |
|------|------|------|
| S₀ 通过率 | **3.4%~8.6%** | **40.6%~46.9%** |
| 对比随机猜测 | 远低于 20% ❌ | 远超 20% 两倍以上 ✅ |

**物理原因**：

在 meta 题中，强真定理被隐藏，但剩下的 4 个具体数学选项里**的确有一条数学上完全正确的弱推论（`weaker_true_label`）**。模型按正常数学家思维——证明该弱推论为真 → 作答 → 被判 0 分。

**meta 题考的根本不是数学推理能力，而是"逆向揣测出题人有没有把更强定理藏起来"的考试博弈规则。** 一门心思做数学的模型在此类题上反而被惩罚到连随机都不如。

---

## B.3 AIME 泛化衰减

**审查方法**：基于 `docs/math_line_background_20261126.md:93-106` 的文档记录审计（AIME 原始实验产物未在本交付包中）。

### 关键数据

| 数据集 | Δ | CI | 性质 |
|------|------|------|------|
| **AIME24** | **+0.100** | CI>0 | **in-sample** (参与了进化选择过程) |
| **AIME25** | +0.019 | CI 跨零 | held-out (跨年独立) — 衰减 81% |
| **AIME26** | +0.026 | CI 跨零 | held-out (跨年独立) — 衰减 74% |

### 结论

"**不能单独引用 AIME +0.100 作为泛化准确率提升的证据。**" 必须在论文正文中并列报告 AIME24/25/26 三列数字及逐题救回/退化类别。

---

## B.4 源码级审计：5 个已确认代码缺陷

**审查方法**：对 `code/skill_evolver_math.py`、`code/skill_evolver_math_e.py`、`code/tf_global_v2_math.py` 做逐行静态分析（字符串匹配 + AST/grep 验证）。

### 发现的 5 个实质缺陷

| # | 严重度 | 缺陷 | 定位 | 后果 |
|------|------|------|------|------|
| 1 | 🔴 高 | **非配对路径回归 bug**：晋升判断用 `child.val_delta > 0` 而非 `> best_val_delta` | `math.py:3198`, `math_e.py:3363` | 一个仅略好于 S₀ 但远差于当前 G 的平庸候选，在 L==G 的分支上直接**覆盖 G** |
| 2 | 🔴 高 | **`BudgetExceeded` 覆盖 bug**：异常逃逸时局部变量 `best_skill` 停留在 `init_skill`(S₀)，外层直接写回最终产物 | `math_e.py:4737-4742` | 运行中已晋升到更好 skill 的成果在预算耗尽时**被静默丢弃**，产物文件被 S₀ 覆盖 |
| 3 | 🟡 中 | **`crossover`/`strengthen` 配对量纲错位**：即使在 `--paired_rescore` 下仍调 `eval_on(..., s0_cache)`（测 vs S₀），再与 `best_val_delta`（vs G）比较 | `math.py:3258, 3398` | 跨参考时量纲不统一，晋升决策失去可比性 |
| 4 | 🟡 中 | **`precompute_s0` 缓存污染**：硬写 `max(0.0, r["pass_rate"])`，API 全挂返回 -1 被**静默改写成数学零分**永久存储 | `tf_global_v2_math.py:770` | 后续所有基于该缓存的 delta 计算被污染 |
| 5 | 🟡 低 | **`--rescue_on_reject` 死标志**：在全文件 `math.py:4101` 处定义了 `add_argument`，但**全文件 0 处读取** | `math.py:4101` | README 称 "已实现但默认 OFF"，实际是死代码 |

### README 实现状态表更正

| 规格项 | README 当前声称 | Gemini 核实结果与证据 |
|------|------|------|
| **两路竞争 C vs L + C vs G** (B7/B8/B9) | ✅ 已实现 | **❌ 未实现**。`math.py:3102` 每次仅选单一参考做一次 `eval_paired`。`3172` 跨参考替换叶（证 C > G 但未证 C > L）。`3197` `_has_G_evidence` 在 `global_inherit=False` 时恒 False，多分支永久丧失夺 G 资格。 |
| **F0 `candidate_validity_gate`** | 已在 `skill_evolver_math.py` | **❌ 仅在 `math_e.py:408`** 定义。非 E 版 0 处匹配。E 版也只接入 overlay / expand 两处（crossover / facet_edit 未接），并硬编码 `skip_v2=True`。 |
| **`skill_evolver_math_e.py` 位置** | README 审点 3 表称 "不在 code/" | **❌ 实际已在 `code/skill_evolver_math_e.py`** (5095 行)，可直接读取 |
| **Prune** | 仅在 E 版 | **🟡 部分实现。** 仅 LIFO 删除最近 expand 段后配对评测，不含两段语义合并 (Merge) 和搜索轴停用 |
| **动态 facet 注册** | ❌ 不存在 | **🟡 E 版部分实现。** `--facet_adaptive` (`math_e.py:3070-3110`) 基于 8 个预设 `FAILURE_FOCI` 覆盖驱动新轴注册，Run E iter2 实际涌现出 `Meta Strategy` 轴，但不能跳出预设 8 类发现开放新轴 |
| **验收测试套件** | ❌ 无一实现 | **🟡 存在 `_self_test_facet()` 方法。** 但包内缺 `acceptance_test_e.py` 及真实 `_run_facet_tree` 主循环端到端竞争验收套件 |

---

## B.5 两路竞争缺陷的机制详解

**三个互相关联的逻辑漏洞，共同导致 "完整双路比较树搜索" 在设计上未在代码中执行：**

### 漏洞 ① 单次评估混用 (B7)

代码只在 L2858 附近每候选调用一次 `eval_paired`，参考目标是 `best_skill`（当 `_inherit_active=True` 时 = G）或 `leaf.skill`（当 `_inherit_active=False` 时 = L），**从未同时比 L 和 G**。

### 漏洞 ② 跨参考替换叶 (B8)

当 `_inherit_active=True`（参考=G）且候选 C 的 `val_delta>0` 时，行 3172 **直接凭 "C > G" 就把该分枝的叶节点 L 替换为 C**。但永远没有验证过 C 是否真的大于原来的 L——如果 G 已经很弱而 L 在它自己的分支上更好，用 C 替换 L 就是倒退。

### 漏洞 ③ 多分支丧失全局资格 (B9)

行 3197 `_has_G_evidence = (... and args.global_inherit)`：当 `global_inherit=False`（Run A/B 模式），`_has_G_evidence` 恒为 False。一旦某个分支率先晋升成为 G，它自己继续跑是对的，**但其余所有分支此后永远无法争夺全局最佳**——它们的候选只能替换自己的叶，不能取代 G。

---

## B.6 Overlay 空转分析

Run C 中 overlay 和 expand 均为 `evaluated=6, admitted=0`，原因：

`select_section_donors`（`math.py:2491`）硬卡 `val_ci > 0`。当 SourceZoo 中无任何 section 有正向 CI 证据时，overlay 拼出的就是 `best_skill` 本身的文本（无差异的 no-op 候选），但代码仍照常跑满 API 评估。

→ 白白消耗 ~426 次 API 调用 / 轮，测出纯 A/A 噪声。

---

## B.7 LiveMath 线处置裁决

基于 B.1-B.3 的全部证据，做出以下裁决：

### ✅ 保留且正面使用

| 项目 | 处置 |
|------|------|
| Run A–E + SkillOpt 全部历史产物 | **保留全部**（含 Run C 的阴性结果）。事后因某 run 为 0 或因捷径占比高就删数据 = 结果导向筛选，反而损失了极具说服力的正面诊断案例。 |
| Run B/E 的总体显著正结果 | 论文中**正面报告**总体 L2 数据，但必须同时并列 L3 meta_46 / not_meta_60 分层。 |
| 题库 meta 捷径之证 | 论文中作为 **"提示词优化压力被压倒性捷径吸纳"** 的方法学边界案例。 |

### ❌ 不建议继续投入的

| 项目 | 处置 | 原因 |
|------|------|------|
| 原版 LiveMath 上追加演化预算 | **停止** | 85/85 确定捷径在题目侧不在模型侧，继续烧预算只能反复确认 "不同方式抓到同样捷径" |
| 换 GLM-5.2 重跑原版 LiveMath | **不优先** | 捷径结构缺陷在题目侧，换后端只测量 "GLM-5.2 能不能学到吃 meta 捷径的规律"，性价比极低 |
| LiveMath-NoMeta 变体（删除 meta 选项后用 `weaker_true_label` 重标） | **optional** | 注意如果删 meta 选项后那 85 题会失去原 `correct_choice`，必须利用原 JSON 的 `weaker_true_label` 将正确标签重标（变 4 选 1 真假辨析），另立新协议名。但**现有的 `not_meta_60` 子集本身就是 0% meta 污染的五选一定理基准**，5 个方法在其上全部跨零已经提前给出答案 |

---

## B.8 LiveMath 线修复优先级（MVF）

| 优先级 | 行动 | API 预算 | 说明 |
|------|------|------|------|
| 🔴 **P0** | 修正 README/论文叙事：从 "全线 0 晋升仍未突破" 改为 "Run B +6.60pp / Run E +6.92pp 总体显著为正，但分层审计显示 100% 收益来自 meta 捷径子集，纯定理子集零增益" | 0 | 多个位置必须修正 |
| 🔴 **P0** | 论文中并列报告 Run A-E + SkillOpt 全表 + L3 meta_46 / not_meta_60 分层数据（见 B.1 表） | 0 | 学术诚信 |
| 🔴 **P0** | 修复 B.4 中的 5 个代码缺陷（特别是 #1 非配对回归 bug + #2 BudgetExceeded 覆盖） | 0 | 影响未来复用此代码的正确性 |
| 🔴 **P0** | 论文中修正 AIME 叙事：并列 AIME24 (selection) / AIME25 / AIME26 (held-out) 三列，不可单引 +0.100 | 0 | 文档工作即可 |
| 🟡 **P1** | 三臂同题交错评测：同一批 S₀ 采样下对 Run B、Run E、SkillOpt 三份冻结 skill 做交错评测，消除当前各文件中 S₀ 隐含通过率 33.6%~36.8% 的 3.1pp 批次波动 | ~954 calls | 如需在论文中严格排序三个候选的优劣，此项是必须的 |
| 🟢 **P2** | 方案 A/B 一致性校准：抽取 10 个真实候选（含 L≠G 的分支），做一次三臂同批采样（方案 B）vs 独立双配对（方案 A），验证候选排序一致率 | ~2130 calls | 可选，证明竞争语义正确性 |

---

## B.9 LiveMath 线论文叙事建议

**当前叙事（需废弃）**：
> "AIME 有效（+0.100）但跨 benchmark 移植到 LiveMath 全线 0 晋升 / 方法在 MCQ 数学选择题上完全不 work，考虑移除 meta-option 或换 GLM 补救"

**替代叙事**：
> "AIME 与 LiveMath 共同标定了训练免调优提示词进化的可泛化性边界。
>
> **当失败源于可跨题复用的表层规律时**（如 AIME 答案形式转换、LiveMath meta 选项的确定文本特征），进化器能稳定自主发现并结构化编码这些规律（LiveMath meta_46：+10.1~+18.1pp）。
>
> **当任务剩余错误由高度异质的单题数学构造或前沿领域定理知识主导时**（AIME 几何构造题跨年衰减 74%~81%、LiveMath 纯定理题 −6.7~+1.7pp 全线跨零），单条全局提示词在独立测试集上的净增益趋近于零——物理上限不取决于优化方法是否完备，而取决于失败模式中包含多少跨题同构的可迁移成分。
>
> 这一诊断同样适用 SkillOpt 等通用 LLM 文本优化基线（在 meta 题上 +11.6pp，在 not_meta 题上 −6.7pp），表明该边界是提示词优化方法族的结构属性，而非特定算法的缺陷。LiveMath 在此作为**负面诊断基准**的价值大于作为 '数学推理能力进化主证据' 的价值。"

---

---

## 附：审查档案清单

```
for_review/incoming/
├── 20261126_codex_mathline/
│   ├── codex_mathline_review.md          — Codex 数学线审查
│   └── AUDIT_RESPONSE_20261126.md        — 回复
├── 20261202_gemini/
│   ├── REVIEW.md                         — Gemini 第一轮审查
│   ├── source_manifest.json              — 132 个输入文件哈希
│   └── verification_summary.json         — 包完整性核验
├── 20261203_gemini/
│   ├── REVIEW.md                         — Gemini 第二轮审查（核心）
│   ├── verify_audit.py                   — 303 行零 API 核验脚本
│   ├── audit_verification.json           — 全量复算数据
│   └── ANALYSIS_RESPONSE.md              — 本文件
```

# Gemini 审查意见分析报告与修改建议

日期：2026-12-04。对象：`20261203_gemini/REVIEW.md`（与 `20261202_gemini/REVIEW.md` 对照参照）。

---

## 0. 审查概览与两线覆盖矩阵

### 项目实际存在两套独立的代码执行线

| 维度 | 线路 A：APPS-Plus 代码数据线 | 线路 B：LiveMath 数学数据线 |
|------|------|------|
| **实际运行的进化器** | `tf_skill_optimizer_appsplus.py`（经验蒸馏→合并→全局重写，**未打包入 `for_review/code/`**） | `skill_evolver_math.py` / `skill_evolver_math_e.py`（Facet-Tree 多算子进化器，**已在 `code/` 中**） |
| **评测后端** | `appsplus_eval_v2.py` / `appsplus_eval_runner.py`（APPS-Plus 专用，stdin/fncall 双路由） | `tf_global_v2_math.py`（LiveMath MCQ 评测，**已在 `code/` 中**） |
| **训练数据** | `appsplus_seed42/{train,val,test}`（790/395/2765） | `livemath_seed42/{train,val,test}`（35/18/124）+ 历史用 `select71/test106`（177题全集） |
| **已跑实验** | Flash SkillOpt, Flash Evolver, Pro Evolver | Run A/B/C/D/E + LiveMath SkillOpt |
| **S₀ 基线水平** | Flash 72.4%, Pro 79.8%（高基线） | 33.6%~36.8%（低基线，但含捷径污染） |

### Gemini 两轮审查对两条线的覆盖情况

| 审查轮次 | 线路 A (APPS-Plus) 覆盖 | 线路 B (LiveMath) 覆盖 | 代码审计 |
|------|------|------|------|
| **12-02 (R0-R12)** | ✅ Pro/Falsh 统计复算 + val gate 诊断 + train21 池分析 | ✅ Run C 0晋升 + meta捷径本质 + AIME衰减 | ✅ 数学线源码（`skill_evolver_math/e.py` + `tf_global_v2_math.py`）<br>❌ 未审计 APPS 线代码（未打包） |
| **12-03 (G0-G11)** | ✅ val=0.6083 哨兵精确还原 + Manski识别界修正 + `eval_on_routed`盲区<br>✅ Flash 2765题全量 vs SkillOpt对照 | ✅ 全量 Run A-E 分层分解（meta46 vs not_meta60）<br>✅ 题库 `weaker_true_label` 物理根因分析 | ✅ 数学线 5 缺陷发现<br>❌ APPS 线只能做产物反推（代码未打包） |

**关键结论**：Gemini 对**线路 B (LiveMath/数学线)** 可以做完整的源码级审计（代码已在 `code/` 中），对**线路 A (APPS-Plus)** 只能做产物统计一致性检查（核心代码 `tf_skill_optimizer_appsplus.py` 未打包）。这意味着：
- 线路 B 的缺陷发现（G9 的 5 个 bug）是**直接源码证据**
- 线路 A 的缺陷诊断（G2 的哨兵污染、`eval_on_routed` 零退化盲区）是**基于产物反向还原的推断**，需要源码验证

---

## 1. 线路 A：APPS-Plus 代码数据线 — 审查发现

此线路的实验（Flash/Pro Evolver + SkillOpt）是论文的核心实验线，但核心执行代码**不在交付包中**，Gemini 只能从产物进行反推。

### 1.1 Pro −0.71pp 的统计复算（G1, 12-02 R1）

**覆盖程度**：产物级完整复算。

Gemini 从 `rq3c_paired_report.json` 精确复算：
- 2676 共同配对：双过 1951 + 双错 374 + 救回 166 + 回归 185
- S₀ hard_rate = 0.798206, Arm1 hard_rate = 0.791106
- 净 −19 题 = −0.71pp, McNemar p=0.3367
- Arm1 受测 skill 实际 3361 chars（非 README 声称的 3494 chars）
- 训本脚本硬编码 `QWEN_CHAT_ENABLE_THINKING="false"` 但 test 产物记 `"thinking": "server_default"`

### 1.2 val=0.6083 哨兵值精确代数重建（G2, 12-02 R3）

**覆盖程度**：产物级完整还原——这是本次审查最硬核的发现。

Gemini 将 `val_s0_cache.json` 的 baseline_val.pass=0.6083 精确分解为：
- 96 道 `agent_ok=True` 有效题 soft 均值 75.87%（hard rate 70.83%）
- 4 道 `agent_ok=False` 题带 `-3.0` 哨兵值 → 合计 −12.0
- 公式：(72.833 − 12.0)/100 = 0.6083（验证通过）

**致命后果**：这个 0.6083 后来被拿去与 test hard_rate 0.7982 对比，虚构出 "19pp val/test 分布鸿沟"。Gemini 精确测算：
- `-3.0` 哨兵污染贡献了 10~15pp 的 gap
- 剩余 gap 来自 soft/hard 指标混用 + `val[:100]` 抽中双倍 fn-call 题（21% vs test 10.52%）
- 清洗后有效 hard rate 70.83% 与 test 79.82% 的差距在有限样本 SE 范围内

### 1.3 `eval_on_routed` 零退化盲区（G2, 12-02 R3 核心发现）

**覆盖程度**：基于产物和 README 描述的推断（源码未打包，无法直接审计该函数实现）。

`eval_on_routed` 的核心问题：
- 保留了 56 道 S₀ 已通过的 stdin 题不测候选（默认回归=0）
- 仅在剩余 44 题上跑候选拿到总分 78.83/100
- 未测的 56 道题按 test 上 8.66% 退化率 → 约丢失 4.8pp
- 因此即使在 val100 上，无路由净收益预期也约 −1.7pp

**注意**：由于 APPS 进化器源码未打包，这个发现是**基于产物的推断**，不能像数学线那样做到源码行号级别的确认。

### 1.4 训练池仅 21 题 ≠ 方法学致命缺陷（G3, 12-02 R4）

**覆盖程度**：产物反推 + 数据集结构分析。

- `train_s0_cache.json` 只取了 `train790` 的前 80 题（历史脚本硬截）
- 21 道 `hard==0` 中含 4 道 infra → 有效失败仅 17 道
- 全量 `train790` 应有 ~150 道真实失败，足以覆盖常见错误簇
- `merged_experiences` 的 `max_pool=12` 将百余条单题经验强压成 12 条

### 1.5 Flash 对照表缺失（G4, 12-02 R5）

**覆盖程度**：产物级复算。

- Flash SkillOpt 在 2765 题上实为 **−1.70pp**（1956→2003），显著退步(p≈0.019)
- README 仅列 n=300 上的 +1.0pp (p=0.72)
- Flash Arm1 +2.68pp 历史响应未落盘，v2 评测器无法重判
- **结论**：不等样本跨模型对照表必须修正

---

## 2. 线路 B：LiveMath 数学数据线 — 审查发现

此线路的实验（Run A-E + SkillOpt）有完整的源码在 `code/` 中，Gemini 可以做源码级审计。

### 2.1 LiveMath 并非 "全线 0 晋升"（G5, 12-02 R6）

**覆盖程度**：全量 6 臂产物复算（含 Run C 的 0 晋升臂）。

Gemini 从 5 份 `L2_L3_test_results.json` 精确复算出全表：

| 实验臂 | 总体 Δ (95% CI) | meta_46 Δ (95% CI) | not_meta_60 Δ (95% CI) | meta 对总体 Δ 贡献 |
|---|---|---|---|---|
| **Run A** | +3.77 [−1.57, +8.49] | **+10.14** [+3.62, +17.39] | −1.11 [−8.33, +6.11] | +4.40pp |
| **Run B** | **+6.60** **[+1.26, +12.58]** | **+13.04** [+7.25, +20.29] | +1.67 [−6.67, +10.00] | +5.66pp (85.7%) |
| **Run C** | 0.00 (best==S₀) | 0.00 | 0.00 | — |
| **Run D** | +2.52 [−2.20, +7.86] | **+10.87** [+3.62, +18.84] | −3.89 [−10.56, +2.78] | +4.72pp |
| **Run E** | **+6.92** **[+0.94, +12.58]** | **+18.12** [+10.87, +26.09] | −1.67 [−8.89, +5.56] | +7.86pp |
| **SkillOpt** | +1.26 [−4.40, +6.92] | **+11.59** [+4.35, +19.57] | −6.67 [−15.00, +1.67] | +5.03pp |

**关键机制发现**：
- Run B 和 Run E **总体 CI>0 显著为正**，推翻了 "全线 0 晋升" 的叙事
- 但 100% 的正收益集中在 `meta_46`（捷径子集），`not_meta_60`（纯定理）全线跨零
- Run C 的 0 晋升不是因为跨轴继承有害，而是 `n_parallel=1` 噪声下 `_inherit_active` 全程为 `False`

### 2.2 题库物理根因分析（G6, 12-02 R7/R8）

**覆盖程度**：原始题库逐个解析——这是无法辩驳的结构性发现。

Gemini 解析了全部 177 道题的 `mcq` 字典：
- **100% 单向捷径**：85 道 meta 题中 "stronger result can be proven" 出现即 100%（85/85）为正确答案
- **S₀ 在 meta 题上反而更低**：S₀ 在 meta_39 上仅 3.4%~8.6%（远低于随机 20%），因为模型正确选出真弱推论 `weaker_true_label` 却被判错
- **S₀ 在 not_meta 上高达 40.6%~46.9%**（远超随机 20%）
- **物理根因**：meta 题考的不是数学推理，而是"揣测出题人是否藏起了更强定理"的考试博弈

### 2.3 AIME 泛化衰减（G7, 12-02）

**覆盖程度**：基于 `docs/math_line_background_20261126.md` 记录的文档审计（原始产物未打包）。

- AIME24 `+0.100` 是 **in-sample**（参与进化选择的数据集）
- AIME25 held-out `+0.019`（衰减 81%, CI 跨零）
- AIME26 held-out `+0.026`（衰减 74%, CI 跨零）
- **结论**："AIME 有效" 不能在论文中单引用，须三列并列

---

## 3. 代码审计（基本只覆盖线路 B）

### 3.1 可审计的部分：数学线源码

Gemini 对 `code/skill_evolver_math.py`、`code/skill_evolver_math_e.py`、`code/tf_global_v2_math.py` 做了静态分析（G9）：

**5 个发现的实质缺陷**：

| # | 缺陷 | 定位 | 线路 |
|---|------|------|------|
| 1 | 非配对路径 `child.val_delta > 0` 而非 `> best_val_delta`，平庸候选可覆盖更优 G | `math.py:3198`, `math_e.py:3363` | B |
| 2 | `BudgetExceeded` 时 `best_skill` 回退 `init_skill`(S₀) 覆盖最终产物 | `math_e.py:4737-4742` | B |
| 3 | `crossover`/`strengthen` 在 paired 模式下仍调 `eval_on`（vs S₀），量纲错位 | `math.py:3258,3398` | B |
| 4 | `precompute_s0` 硬写 `max(0.0, r["pass_rate"])`，API 全挂的 `-1` 被静默写为 0.0 永久污染缓存 | `tf_global_v2_math.py:770` | B |
| 5 | `--rescue_on_reject` 全文件 0 处读取（死标志） | `math.py:4101` | B |

**README 实现状态表更正**：

| 规格项 | README 声称 | Gemini 核实 |
|------|------|------|
| 两路竞争 C vs L + C vs G | ✅ 已实现 | **❌ 未实现**（`math.py:3102` 单次评估，`3172` 跨参考替换叶，`3197` 多分支丧失全局资格） |
| F0 `candidate_validity_gate` | 已在 `skill_evolver_math.py` | **❌ 仅在 `math_e.py:408`**，非 E 版 0 处；E 版硬编码 `skip_v2=True` |
| `skill_evolver_math_e.py` | 不在 code/ | **❌ 实际上已在** `code/skill_evolver_math_e.py`（5095 行） |
| Prune | 仅在 E 版 | **🟡 仅 LIFO 删除最近 expand 段，不含语义 Merge 和轴停用** |
| 动态 facet 注册 | ❌ | **🟡 E 版 `--facet_adaptive` 实现 8 类预设覆盖驱动新轴注册** |

### 3.2 不可审计的部分：APPS-Plus 线

以下关键组件**不在交付包中**，Gemini 无法审计：
- `tf_skill_optimizer_appsplus.py`（Pro/Flash 实际运行的进化器）
- `appsplus_eval_v2.py` 完整源码
- Pro/Flash 受测 `frozen_skill.md` 原文（3361 chars）及 SHA256
- Pro `test_s0_cache.json`（仅存 token count，无逐题结果）
- 历史响应原始 `response`（仅存 `response_chars`）

→ **这意味着所有关于 "APPS 线代码缺陷" 的诊断都是产物级推断，不能作为源码行号级证据。**

---

## 4. 交叉审查：两线共同机制

### G8（12-02 R11）：统一公式 $Δ=(1-p₀)r − p₀q$

Gemini 将两线的观测统一到同一公式下：

| 参数 | Flash (线路A) | Pro (线路A) | LiveMath (线路B) |
|------|------|------|------|
| $p₀$ | 72.44% | 79.82% | 33.6%~36.8% (整体) / not_meta: 40.6%~46.9% |
| $1-p₀$ | 27.56% | 20.18% | 63.2%~66.4% (整体) |
| $r$ (救回率) | 275/762=36.1% | 166/540=30.7% | meta: 高 (~45%~78%), not_meta: ≤ 2.8% |
| $q$ (退化率) | 201/2003=10.0% | 185/2136=8.66% | meta: 低 (~0%), not_meta: ~11.1% (SkillOpt −6.67pp/60) |
| $(1-p₀)r$ | **+9.95pp** | **+6.20pp** | not_meta: **≤ +1.67pp** |
| $p₀q$ | **−7.27pp** | **−6.91pp** | not_meta: **≤ −6.67pp** (SkillOpt) |
| 净 $Δ$ | **+2.68pp** ✅ | **−0.71pp** ❌ | not_meta: **全线跨零** |

**公式的解释力**：
- Pro 的退化率 q=8.66% 其实比 Flash 的 10.0% **更低**，但 $p₀/(1-p₀)$ 从 2.63 升到 3.96 → 退化绝对量 **超过** 救回绝对量
- LiveMath 表面上有很大 $(1-p₀)$（~64%），但非捷径题的 $r$ 极低（≤2.8%）→ 有空间但无有效救回手段
- AIME 衰减（+0.100→+0.019）也可以用 "in-sample $r$ 高估了 held-out 同构可救空间" 来解释

### 两线之间的归因不能互相移植

| 归因 | 是否可以跨线使用 | 原因 |
|------|------|------|
| "Prune 缺失 → Pro −0.71pp" | ❌ **不行** | Pro 根本没跑含 Prune 的代码 |
| "双路竞争缺失 → Pro −0.71pp" | ❌ **不行** | Pro 的进化器是全局重写而非 facet_tree |
| "F0 未启用 → Pro/Flash 有噪音候选" | 🟡 **可能相关但需源码确认** | APPS 进化器可能也有类似问题，但源码未打包无法直接确认 |
| "$Δ=(1-p₀)r−p₀q$ 框架" | ✅ **跨线通用** | 是统计/方法论层面的规律，不依赖具体代码实现 |
| "'eval_on_routed 零退化盲区' 是病根" | 🟡 **对 APPS 线成立，对数学线不适用** | 数学线用的是 `eval_paired` 和 `eval_on`（不同机制） |

---

## 5. 线路 A vs 线路 B 的修复优先级

### 线路 A (APPS-Plus)：论文主证据线，但核心代码未打包

| 优先级 | 行动 | API | 状态 |
|------|------|------|------|
| 🔴 P0 | 将 `tf_skill_optimizer_appsplus.py` + v2 评测器 + 受测 skill 归档入库 | 0 | 源码缺失，一切归因都基于产物推断 |
| 🔴 P0 | 修复 `-3.0` 哨兵入分母（`agent_ok` 断言） | 0 | 致命测量污染 |
| 🔴 P0 | 修复门控：从 `eval_on_routed` 改为全题配对净收益门控 | 0 代码 + ~800 API 验证 | 当前门控数学上选出负收益候选 |
| 🟡 P1 | 扩至 Train790 合法失败池，分区池防串扰 | ~400 API | 需先跑通契约夹具 |
| 🟡 P1 | Flash + Pro 在相同清洗协议下做确认性对照 | ~800 API | 论文核心实验 |

### 线路 B (LiveMath/数学线)：源码已完整，但实验叙事需重塑

| 优先级 | 行动 | API | 状态 |
|------|------|------|------|
| 🔴 P0 | 修正 README/论文叙事：从 "全线 0 晋升" 改为 "Run B/E 总体显著，但 100% 收益在 meta" | 0 | README 多处必须修正 |
| 🔴 P0 | 在论文中并列报告 Run A-E + SkillOpt 全表 + L3 分层 | 0 | 学术诚信 |
| 🔴 P0 | 修复 G9 的 5 个代码缺陷（特别是非配对回归 bug + BudgetExceeded 覆盖） | 0 | 直接影响未来复用此代码的正确性 |
| 🟡 P1 | 确认性验证：三臂同题交错评测（消除 S₀ 批次波动） | ~954 | 可选，如需严格排序候选 |
| 🟢 P2 | AIME 章节：并列 AIME24/25/26 三列 | 0（文档工作） | 不可单引 +0.100 |
| 🟢 P2 | LiveMath-NoMeta 变体（`weaker_true_label` 重标, 4选1真假辨析） | ~1000 | optional，可根据 reviewer 反馈决定 |

---

## 6. 总结：两线的不同处置策略

| 维度 | 线路 A (APPS-Plus) | 线路 B (LiveMath) |
|------|------|------|
| **论文地位** | 核心实验证据 | 诊断基准 + 方法论边界 |
| **当前结论强度** | 待修复门控后重验（Pro 未证实净收益，Flash 正向但待 v2 复核） | 已确定：捷径 100% 可捕获，真定理 0 增益 |
| **最大风险** | 核心代码未打包 → 归因不可靠 → 必须先归档源码再修复 | 已公开源码有实质缺陷 → 修复后仍需确认 |
| **论文叙事** | 改为"收支平衡方程"，不宣称单方向结论 | 改为"捷径吸纳 vs 边界诊断"，不宣称全线失败 |
| **Gemini 审查覆盖** | 产物级反推（推断） | 源码级审计（事实） |

---

## 附录：审查文件清单

```
for_review/incoming/
├── 20261126_codex_mathline/
│   ├── codex_mathline_review.md          — Codex 数学线审查 (仅线路B代码)
│   └── AUDIT_RESPONSE_20261126.md        — 对Codex审查的回复
├── 20261202_gemini/
│   ├── REVIEW.md                         — Gemini 第一轮 (两线均覆盖, 源码+产物)
│   ├── source_manifest.json              — 132个输入文件哈希
│   └── verification_summary.json         — 包完整性核验摘要
├── 20261203_gemini/
│   ├── REVIEW.md                         — Gemini 第二轮深化 (统计复算+分层分解)
│   ├── verify_audit.py                   — 303行零API核验脚本
│   ├── audit_verification.json           — 全量复算结果 (点估计+CI+代码检查)
│   └── ANALYSIS_RESPONSE.md              — 本文件: 两线区分分析+修改建议
```

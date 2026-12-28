# APPS-Plus 最终机制与互补性研究（2026-12-28 离线研究，0 新 API 调用）

> 范围：GLM-5.2 (thinking OFF, T=0, K=1) 上的 A0fix-AR1 终版（冻结 sha `39bfe7c19d2e`），以及同一证据体系里的 S0 / A0 / A1 / P(A0fix R1) / A0fix-Ext / A2 / SkillOpt 历史资产。所有原始冻结成绩不变。
> 复现：`bash outputs/offline_20261228_appsplus/reproduce_all.sh`（约 4 分钟，无网络）。证据见 `EVIDENCE_INDEX.md`，数据见 `data/*.csv`，论文表见 `tables/*.tex`。
> 任务书原件 `Agent-A_APPS-Plus_Offline_20261227.md` 未在磁盘找到（E1），六个研究问题按用户在 2026-12-28 指令中的原文执行。**本版为 2026-12-28 复核修订版**（phi 公式修正、AR1−P 净增方向修正、等预算 Oracle 互补性、harness_v2 判题协议验证、Test2206/1965 与历史暴露审计、技能身份核验）；`APPSPLUS_CROSS_MODEL_WINNING_MECHANISM.md` 已改写为 APPS-Plus 版（旧数学版留作 `_v1_superseded`）。

## 0. 结论摘要（先读）

1. **Q1 AR1 的真实收益很薄且不可归因。** 全量 Test2765（hard pass@1）：AR1 1728/2765 = 62.50%，P 1705 = 61.66%，净 +23（+0.83pp，95% CI [−0.80, +2.46]，McNemar p=0.33，n.s.）。AR1 对 S0 +121（p=2.2e-7）、对 A0 +71（p=0.0026）显著——但这是从 S0→A0→P 一路累积出来的既有增益；AR1 相对 P 的边际收益**没有**落在 diagnosis 指认的 P0 类（class-Solution）上：该类 260 题 AR1 3/260 vs P 2/260（唯一一条翻转，p=1）。AR1 的收益只能描述为“P 基础上 331 个 S0-fail 救回 − 210 个 S0-pass 回退 中的净 +23”，且它在 S0-pass 区间的回退反而比 P 把 S0 通过的题弄丢的比例更低（AR1 210/1607 vs P 227/1607）。
2. **Q2/Q3 技能间互补性的真实大小与重复采样噪声同量级。** 同一技能在同 559 题上两次 K=1 采样（AR1 dev 361 vs 正式 352；P hist 347 vs 正式 351）之间、以及跨技能配对（AR1 vs P）之间，题目级一致率都约 83%，标准 phi ≈ +0.59~+0.67（Cohen κ 0.62–0.66；题级 PASS 的强相关主要由题目难度驱动，分层后 phi 仍为正，见 §2.1）；AR1 在 559 题上的 +14（dev 对 P hist）到正式只有 +1。**第一次 K=1 中“AR1 比 P 多救回的 54 题”里只有 10 题在第二次采样中复现**（40 题回归里只复现 8 题）。从“dev 局部优势”到“正式可复现优势”的衰减是结构性的：K=1 二值结果在 64% 难度附近单题方差 ≈ 0.23，n≈559 的标准误 ≈ 2pp，任何单次 <2pp 的差异都不可分辨。
3. **Q4 260 道 class-Solution 几乎全败主要是评测协议。** 官方评测器把题目里的类签名嵌套 list 参数以 `str(list)` 原样喂给 stdin，参考解自己也是 0/260 通过（fn_style 31 题参考解 0/31）。用修正后的 D5 语义函数调用 harness（`harness_v2.py`，正/负对照：手写正确解通过、错误解失败）离线重评已存回复：class-Solution 参考解 **249/260** 可解；4 个臂 **AR1 27/260、S0 5/260、P 3/260、SkillOpt 0/260**（模型大多只写 stdin 程序、不写 class Solution）；fn_style 参考解 29/31、S0 16、P 17、AR1 16、SkillOpt 6。另有 13 个参考解未过（10 class 参考解与 expected 不一致、3 个依赖 numpy/scipy），属数据质量问题，单列。**不再使用“65% 协议 / 35% 能力”的精确归因**：可确证的只是“官方协议下该题型成绩由协议决定；换协议后仍有大量失败”。
4. **Q5 跨模型（APPS-Plus 口径）：Flash/Pro 的历史胜出首先来自评测接口，不是技能质量。** Flash/Pro 用 D5 路由（class-Solution/函数签名题走 fn-call harness），GLM 正式用 stdin harness。Flash：S0 2003 / Arm1 2077 / SkillOpt 1956 于 2765；Arm1−S0 +2.68pp（p=8e-4）的 +74 题全部来自 class-Solution（+87 题）而 stdin 题 −13 题；Arm1−SkillOpt +4.38pp 主要来自 class-Solution +104 题；Flash S0−SkillOpt +1.70pp（p=.019）。Pro：三臂共同 2672 — S0 2130 / Evolved 2151 / SkillOpt 2080；Evolved−SkillOpt +2.66pp（两两 2689 +2.79pp, p=1.5e-4），其中 class-Solution 149 vs 119（+30 题）。六臂共同 2667：Pro Evolved 2149 ≈ S0 2128 > SkillOpt 2079；GLM S0 1632 < Routed 1754 < SkillOpt 1856（但 GLM 六臂用 12-06 crossmodel 批次，与 12-19 formal 不同）。GLM 的 SkillOpt 在 stdin 子集上的算法模板优势（+10.2pp over S0）在 D5 之下不是 Flash/Pro 的获胜因素。
5. **Q6 对统一 Skill-Evolver 的含义（修正版，未经验证，不得作为正式算法）**：(a) 先按题目 test_code 形态统一选择 harness（stdin 或 D5 fn-call 路由），同一基准的所有臂必须同一路由器——否则 Flash/Pro 与 GLM 的 class-Solution 分数不可比；(b) 在 D5 下，可判定的 I/O contract 规则（Flash Arm1 的 “class Solution 时 return 不 print” ）是直接杠杆；在 stdin 下（GLM）杠杆是算法模板（SkillOpt）与流程规则（Evolver）；(c) 统计上，K=1 单次 559 题差异 ≤2pp 在噪声内（重复采样翻转 16.3%，phi 0.64–0.67 且主要由 S0 难度分层解释），等预算 Oracle 分析未见技能互补优势（混合平均 400.5 vs 同技能 394/402，CI 跨零；第一轮优势回放 354 ≈ 随机 351.6）。

---

## 1. Q1：GLM 上 AR1 的真实收益来自哪里

### 1.1 全量 Test2765（hard pass@1）

| Arm | N | Hard | Rate | vs P | vs SkillOpt |
|---|---|---|---|---|---|
| S0 | 2765 | 1607 | 58.12% | −3.54pp (p=3.5e-5) | −10.20pp |
| A0 | 2765 | 1657 | 59.93% | −1.74pp (p=.044) | −8.36pp |
| A1 | 2765 | 1591 | 57.54% | −4.12pp (p=1.3e-6) | −10.75pp |
| **P (A0fix R1)** | 2765 | 1705 | 61.66% | — | −6.62pp (p=7e-15) |
| **AR1 (frozen)** | 2765 | 1728 | **62.50%** | **+0.83pp** [−0.80, +2.46] p=0.33 | **−5.82pp** (p=1.9e-12) |
| SkillOpt | 2764 | 1888 | 68.31% | +6.62pp | — |

来源：`data/test2765_arms.csv`，`results_glm.json → accuracy_full/pairs_full`；`tables/table1.tex`、`tables/table_pairs.tex`。

分层（按题目形态，`kind`）：
- stdin/stdout 2474 题：AR1 1725 vs P 1703 vs S0 1605 vs SkillOpt 1885（AR1−SkillOpt −6.51pp）。
- class-Solution 260 题：AR1 3 / P 2 / S0 2 / A0 2 / A1 3 / SkillOpt 3 —— 全部近零（见 Q4）。
- fn_style 31 题：全部 0 通过。

选择阶段的对照（用于说明“单次 K=1 净差”的噪声，见第 2 节）：Gate337（val 337 题）AR1 236/337（70.0%），net = rescue 54 − regression 25 = +29，高于 P 的 +16（P 参照来自 A0fix R1 记录）；559 formal-dev 上 AR1 dev 361 vs P hist 347（+14，p=0.18）。但在第二次采样的正式重评中这一领先缩为 +1（352 vs 351，p=1），全量 Test2765 上为 +23（p=0.33）。

### 1.1b 技能身份核对（P0 复核）

- 报告/周末档案中两个哈希指同一份父本文本：**`dafd3d69779d…` 是 `parse_skill` 的 clause 摘要（`scripts/stage5_run.py` 对 skill 分句后的规范哈希，7 个 clause）**；**`e532394be865…` 是该文件 `outputs/stage5_a2_main_v1/skills/A0fix_final.md` 的 SHA-256（3559 B / 3555 chars）**。两者对应同一份文本（`weekend_appsplus.skill_identity(A0fix_final.md)` 给出 text_sha256=e532394be865…、clause_sha256=dafd3d69779d…）。`preregistration.md` 中同时列了两个哈希，属同一对象的两种摘要。
- **有效 system prompt 一致性**：P 的注入 system = `SOLVER_SYSTEM_TEMPLATE.format(skill_section="## Skill\n"+text.strip()+"\n\n")`，sha `dd3cbf09fb17…`（3810 字符）；AR1（`freeze/final_skill.md`，file sha `39bfe7c19d2e…`，clause sha `66617bd4c359…`）的 system sha `38f485d8d154…`（5811 字符）。逐条核验所有 journal 的 `request.body.messages[0].content`：AR1 的 5 个 journal（gate337 / mini559 / mini241 / test1965 / test559rt）共 3,661 条全部等于 AR1 system；P 的 4 个 journal（verify241 / parent_control_1965 / parent_control_559rt / A0fix_dev hist）共 3,324 条全部等于 P system。→ **所有 P 评价用同一 Skill 文本与同一有效 system prompt；AR1 同。**（脚本见下；核对记录在 `identity_check.json`）

### 1.1c Test2206 与 Test1965 配对 + 历史暴露审计（P0 复核）

**Test2206 = Test2765 − Mini559 = 241(Mini241) + 1965(Test1965)**，即“训练/选版未用于选择（Mini559 是唯一用于选择 AR1 的开发集）”的 2206 题。注意这是一个事后定义的“非选择子集”，不是从未接触的盲测（Mini241 用于 AR1 冻结后的 verify）。

| 面板 | n | AR1 | P | AR1−P Δpp | 95% CI | McNemar p | AR1-only / P-only |
|---|---|---|---|---|---|---|---|
| **Test2206**（2765−Mini559） | 2206 | 1376 | 1354 | +1.00 | [−0.77, +2.81] | 0.301 | 217 / 195 |
| Test2206 ∩ SkillOpt valid | 2205 | 1375 | 1354 | +0.95 | [−0.82, +2.72] | 0.324 | 216 / 195 |
| **Test1965**（2765−Mini800） | 1965 | 1222 | 1211 | +0.56 | [−1.37, +2.44] | 0.604 | 191 / 180 |
| Test1965 ∩ SkillOpt valid | 1964 | 1221 | 1211 | +0.51 | [−1.43, +2.44] | 0.640 | 190 / 180 |
| Test2765（全量） | 2765 | 1728 | 1705 | +0.83 | [−0.72, +2.42] | 0.329 | 266 / 243 |

其他配对：Test2206 上 AR1−S0 +4.26pp (p=6.4e-6)，P−S0 +3.26pp (p=8.2e-4)；AR1−SkillOpt −5.67pp (n=2205, p=1.3e-9)。Test1965 上 AR1−S0 +4.07pp (p=4.3e-5)，AR1−SkillOpt −5.91pp (p=2.5e-9)（`results_test2206_1965.json`）。**三个面板上 AR1−P 都为正但均不显著（+0.6~+1.0pp, CI 跨零）**，与全量结论一致。

**历史暴露审计**（`results_test2206_1965.json → exposure`）：
- 训练：A0fix main/ext 的 round qids（140/280）与 A2（140）全部属于 Train785；与 Test2765 交集 0。
- Gate337：337 题全部属于 Val394；与 Test 交集 0。
- AR1 证据 24 题：来自 Train；与 Test 交集 0。
- Mini 设计候选 `mini_cand_N{200,300,400,500,800}` 是生成 Mini899 的候选池（未评测、未用于选择），与 Test2206 有重叠：N200 163、N300 246、N400 314、N500 390、N800 241；候选并集 ∩ Test2206 = 1062 题，剩余 1144 题从未进入候选池。**这些候选未用于训练/选择**，但严格说其题面曾参与抽样设计。
- Mini559（dev）= A0fix_dev（P 347 hist）+ AR1 dev 361；所以 Test2206 不含 Mini559，但 P 的 hist 开发集 (Mini559) 不在其中；AR1 的选择也未用 Test2206。
- **SkillOpt GLM（12-06 训练）** 用 `data/appsplus_seed42_boltonsplit` 的 train 785，不接触 Test；其 test 分数来自另一个运行批次（12-06 crossmodel）——与 12-19 formal 的 SkillOpt 数字不同批次。
- Mini241（verify）是 AR1 冻结**之后**的第一个正式切片，不参与选择；Test1965 在 AR1 之前从未被本窗口读取（只读一次正式评测）。
- 结论：Test2206/Test1965 不是“从未接触过”的盲测（class-Solution 的 D5 分析事后看了 Test；A1 journal 首条 system 与冻结文件不一致待核），但**没有发现 Test2206 被用于选择 AR1/P 的证据**；所有对比按“全量 Test2765”披露。

### 1.2 配对转移与“收益在哪”

AR1 vs P on Test2765：both 1462，neither 794，**AR1-only 266，P-only 243**（净 +23）。
- 其中 class-Solution：AR1-only 1，P-only 0；fn_style：0/0；其余 265/243 全在 stdin 题。
- 在 S0-fail 的 1158 题里 AR1 救回 331，P 救回 325（重叠 196）；在 S0-pass 的 1607 题里 AR1 回退 210，P 回退 227。
- 在 833 道 **S0 失败且 P 也失败**的题上，AR1 只多救回 135 题（P 0），这是 AR1 新增覆盖的“独立于 P 的救援”；这些题全部是 stdin 题。

**交换性检验**（`out/q1_decomposition.json → exchangeability_test`）：在 331 道 AR1 通过且 S0 失败的题上，P 通过 196/331（59.2%，与 P 全局 61.7% 不可区分，p=0.37）；在 210 道 AR1 失败且 S0 通过的题上，P 通过 136/210（64.8%，反而高于 P 全局 61.7%）。→ **AR1 的得分与 P 的得分由同一难度轴驱动**：AR1 的净 +23 是“救回比回退多 23 题”的差异，而非系统性不同的能力维度。

### 1.3 规则归因的局限（必须写进论文）

预注册的 Direct/逐规则消融未触发（Mini559 361 < 365）→ AR1 的 +23 无法逐条规则归因。唯一“可归因”的候选是 diagnosis 的 P0（LeetCode I/O 协议）：
- **AR1 诊断所依据的 4 个 P0 案例（train 1348/1430/1537/5729，均为 class Solution 骨架）的参考解在现行官方协议下同样 0/4 通过**（stdin 是 `['"0110111"']` 形如的原始 list 字符串）——即“算法正确但 I/O 猜测失败”的根因确实是评测协议，不是模型写错；诊断从 24 条训练证据中正确指认了这一点。
- 在现行官方协议下 class-Solution 260 题 AR1 3 vs P 2（无可行收益空间，上限 260 题里只通过 3 题）。
- 用修正后的 D5 语义 harness_v2 重评已存回复：AR1 **27/260** vs P 3、S0 5、SkillOpt 0（`results_harness_v2.json`）——该 P0 规则“在 fn-call harness 下有效，在当前 stdin 协议下被浪费”；注意模型回复本身大多只写 stdin 程序（不写 class Solution），所以即便换 harness，通过率也只有 10% 量级。
- 结论：AR1 的 +23 来自 stdout 题上的总体行为变化（更短的 reasoning→更少的 length 截断 + 若干边界规则），**不是**来自 P0 class-Solution 修复；但这部分变化与 P 不可区分（p=0.33），论文只能报告为“点估计方向一致但未达显著”。

### 1.4 Token / 截断（AR1 相对 P 的行为变化）

| arm | mean completion tokens | finish=length rate |
|---|---|---|
| P (1965 + 559rt + 241) | 1058 / 888 / 1159 | 1.7% / 0.4% / 1.7% |
| AR1 (1965 + 559rt + 241) | 869 / 785 / 987 | 1.3% / 0.7% / 2.1% |

AR1 的“Reasoning Budget + STOP Protocol”使平均输出缩短约 18%，截断率略降（但不能排除平台采样噪声，见 Q3）。`data/token_usage.csv`。

---

## 2. Q2/Q3：技能互补性 vs 同一技能重复采样；局部优势能否复现

### 2.1 同一技能重复采样的噪声底部（559 formal-dev 集，K=1 两次）

559 题（mini_dev）恰好被 AR1 与 P 各评了两次（dev 轮 vs 正式 Stage-6 重评），且是**同一模型、同一协议、同一 T=0**，仅两次调用之间服务端有轻微非确定性（见 2.3）。

| 配对（x−y） | n | 一致率 | x-only / y-only | φ（标准 phi） | Cohen κ | 净差 |
|---|---|---|---|---|---|---|
| AR1 dev − AR1 正式 | 559 | 83.7% | 50 / 41 | **+0.636** | 0.648 | +9 |
| P hist − P 正式 | 559 | 83.9% | 43 / 47 | **+0.671** | 0.657 | −4 |
| AR1 dev − P hist | 559 | 83.2% | 54 / 40 | **+0.626** | 0.638 | +14 |
| AR1 正式 − P 正式 | 559 | 82.6% | 49 / 48 | **+0.616** | 0.628 | **+1**（AR1 352 vs P 351） |
| AR1 dev − P 正式 | 559 | 82.5% | 54 / 44 | **+0.593** | 0.621 | +10 |
| AR1 正式 − P hist | 559 | 83.4% | 49 / 44 | **+0.649** | 0.645 | +5 |

> **更正（2026-12-28 复核）**：前一版此表的 φ 列是错误数值（−0.07～−0.14），原因有二：① 计算分子写成了 x-only×neither − y-only×both（应为 both×neither − x-only×y-only）；② 分母用了 y-only+neither 而不是 both+y-only。标准 phi 的正确定义 = (n11·n00 − n10·n01)/√(n1··n0··n·1·n·0)，结果两技能同题两次评价的 phi 为 **+0.636（AR1）/ +0.671（P）**（题级 PASS 的相关很强，主要由题目难度驱动——见下文 S0 分层条件 phi）。上一版表中「AR1 正式 vs P 正式」的 x-only/y-only 与净差方向写反了：AR1 正式 352 题、P 正式 351 题，净 **+1**（49/48）。

> **分层条件 phi**（按 S0 结果分层，`results_glm.json → conditional_phi_by_S0`）：S0 通过的 325 题内，AR1 两次 phi 仅 0.129、P 两次 0.133；S0 失败的 234 题内，AR1 两次 phi 0.887、P 两次 0.833。即全样本 phi≈0.64–0.67 的强相关几乎全由「S0 是否通过」这一难度分层解释；在 S0-fail 题内重复采样的一致性也很高，在 S0-pass 题内则接近独立。

要点（`results_glm.json → repeat_sampling`；`tables/table_repeat.tex`）：
- **同技能两次之间的“翻转率” ≈ 91/559（16.3%）**，跨技能 AR1/P 之间 94–98/559（17%）。也就是说 **T=0 下同技能重复采样造成的题目级翻转 ≈ 跨技能差异造成的翻转**。
- **局部优势复现率**：AR1 在 dev 上相对 P hist 的 54 个“救回”中，正式复现（AR1 过且 P 不过）只有 **10/54（18.5%）**；40 个“回退”中复现 8/40（20%）。若按难度分解，AR1 dev 过 → 正式过的概率 86.1%，不过 → 过的概率 20.7%；P 对应 87.6% / 22.2%——**两次采样在题级 PASS 上的相关几乎完全由题目难度解释（phi 为负，略低于难度条件独立）**。
- **559 集上的配对结论随采样批次漂移**：AR1 dev−P hist = +2.50pp (p=0.18)；AR1 正式−P 正式 = +0.18pp (p=1)。历史 P dev=347 是单次 K=1，不能当“真值”。
- **对论文的含义**：任何 ≤2pp 的单次 K=1 差异都在噪声带内；只有 ≥3pp（n≈500–600）或 ≥2.5pp（n≈2765）的差异才可能稳定（n=2765 时配对 SE ≈ 0.82pp → 95% CI 半宽 ≈ 1.6pp；n=559 时配对 SE ≈ 2.0pp）。

### 2.2 等预算互补性分析：Mini559 四组逐题结果（Oracle Pass@2）

数据：559 题上 P 与 AR1 各有两次独立 K=1 评测（P₁=dev/hist(A0fix_dev)，P₂=formal 559rt；A₁=AR1 dev，A₂=AR1 formal 559rt）。脚本 `analysis_oracle559.py`，结果 `results_oracle559.json`，表 `tables/table_oracle559.tex`。

| 两次评测的组合 | Oracle Pass@2 (/559) | 95% bootstrap CI | 类型 |
|---|---|---|---|
| P₁ + P₂（P ×2，同技能） | **394** | [373, 415] | same |
| A₁ + A₂（AR1 ×2，同技能） | **402** | [381, 423] | same |
| P₁ + A₁ | 401 | [380, 422] | mixed |
| P₁ + A₂ | 396 | [375, 417] | mixed |
| P₂ + A₁ | 405 | [384, 425] | mixed |
| P₂ + A₂ | 400 | [379, 421] | mixed |
| 四种混合的平均 | **400.5** | [381.5, 419.8] | mixed |

题级配对（bootstrap 10,000，seed 42）：AA−PP = +8（CI [−9,+25]）；混合平均−AA = −1.5（[−11,+8]）；混合平均−PP = +6.5（[−3,+16.5]）；AA−P₁A₁ = +1（[−11,+13]）；AA−P₁A₂ = +6；AA−P₂A₁ = −3；AA−P₂A₂ = +2。**全部 CI 跨零：混合组合与两个同技能组合没有可分辨差异。**

**3×3 状态转移矩阵**（行=第一次两题通过数 0/1/2，列=第二次 0/1/2）：`[[125,27,6],[27,31,36],[7,39,261]]`。两次都过 261 题、两次都不过 125 题；一次的“1/2 通过”状态向另一侧转移 27+27 题。

**3×3 优势状态转移**（行=第一次优势 P-only / A-only / both / none，列=第二次）：

| 第一轮 \ 第二轮 | P-only | A-only | both | none |
|---|---|---|---|---|
| P-only (40) | 8 | 6 | 16 | 10 |
| A-only (54) | 7 | 10 | 20 | 17 |
| both (307) | 19 | 20 | 261 | 7 |
| none (158) | 14 | 13 | 6 | 125 |

**第一次优势指导第二次选择（回放）**：若第一轮 P-only 则第二轮选 P，若 A-only 选 A，其余按 ties→P（或 ties→A / both→A,none→P / both→P,none→A 四种同义规则）→ 第二轮通过数 **353–355**（ties→P = 354，ties→A = 354）；回放只覆盖 94 道有明确优势的题（A 54、P 40），其余 465 题按 ties 规则补位。同技能全选 P₂ = 351、全选 A₂ = 352。**回放的 +2~+3 题处于噪声内**。
- **对照**：等 AR1 选择比例的 10,000 次随机选择（以第一轮 AR1 通过率 361/559 = 64.6% 每题独立选 AR1，否则选 P）：均值 **351.64**（sd 4.70），回放 354 的 p≈0.43；等数量（随机选 54 题用 AR1、其余 P）：均值 351.1（sd 2.9），p≈0.20。**第一次优势并不比随机选择带来可分辨增益**（优势持续性：P-only 40 题中第二轮 P 赢 8、A 赢 6；A-only 54 题中 A 赢 10、P 赢 7）。

**结论（Q2/Q3 修订）**：在等预算（每题两次独立评测）下，同技能两次 Oracle 394/559、402/559，四种混合平均 400.5/559；混合与同技能的差异 CI 全跨零；把第一轮的“谁更强”拿来指导第二轮选择，回放 354 只比平均 351 高约 3 题，和随机等比例选择的分布重叠。→ **不采用“技能互补超过重复采样”的结论；本题上未观察到互补性优势**。所有 Oracle 与“第一轮标签→第二轮选择”的回放都是**后验 oracle 分析**（用了两轮标签），不能作为实际可部署算法。

（附：其他面板的 oracle union 作参照——Test2765 P∪AR1 71.28% vs 单技能 62.50%（+8.79pp），S0/A0/P/SkillOpt 4 技能 78.88%，dev559 6 个 Evolver 技能 78.00%。这些 union 上界包含采样噪声，与上面同技能 2 次 Oracle 的可比性见 §2.1。）

### 2.3 两次 K=1 采样不是纯独立（协议审计发现）

- AR1 dev 与正式重评的 559 条回复中，39 条文本完全相同；P hist 与正式 32 条完全相同（`t=0` 的确定性在约 6–7% 的题目上恢复）。
- dev 与正式都记录了 `temperature=0.0`、`prompt_tokens_details.cached_tokens>0`（服务端前缀缓存），无 `seed` 字段；即**“第二次采样”实际是“同分布新采样 + 少量缓存命中”**，这是 2.1 中 83% 一致率的来源，不必解读为模型随机性。
- GLM journal 无逐题时间戳，但 39/559 的文本一致率足以说明两次并非同一批回复的重复评分（否则应 100% 一致）。

---

## 3. Q4：260 道 class-Solution 几乎全败——模型能力还是评价协议？（C0 判题协议验证修订）

> 2026-12-28 复核：第一版用的审计 harness 有明显缺陷（依赖注入缺失致 NameError、参数/期望值解码与 D5 语义不一致、代码提取与字符串引号处理粗糙），已重建为 `harness_v2.py`：与 Flash/Pro 历史上 D5 的判题语义对齐（`_d5_coerce_arg`：带引号字符串字面量→json.loads；`_d5_values_equal`：数值相等、bool 严格；stdout 单元素 list 拆包），在 chroot 隔离环境逐对子进程执行，注入完整标准名（typing/collections/heapq/math/...）。**下列数字以 harness_v2 为准**（`results_harness_v2.json`、`harness_v2_glm_rescore.csv`、`harness_v2/reference_validation.json`）。

### 3.1 判题器验证（正/负对照）

- **参考解**（`raw_solution`）在 harness_v2 下：class-Solution 260 → **249 通过**（9 失败）；fn_style 31 → **29 通过**（2 失败）。
- **对照程序**：手写正确解（1626 shortestPathAllKeys、6489 nthMagicalNumber）hard=1；故意错误解（return 0）hard=0；空程序 hard=0；非方法程序（不写 `class Solution`）被报 `no Solution class` → hard=0。
- **13 个参考解未通过**（`reference_validation` 记录）：**10 个 class 是“参考解返回值/类型与 expected 不一致或 expected 可疑”**（1213 wordBreak 返回 True 而 expected False；562 atMostNGivenDigitSet 返回 20 而 expected 84；4730 返回 int 1 而 expected bool True；3424 maxLength 返回 4 而 expected 0；529 minDeletionSize 返回 3 而 expected 4；5611 maximalRectangle 返回 0 而 expected 6；6539 maxScoreWords 返回 23 而 expected 0；3131 countBattleships 返回 2 而 expected 0；6939 isSolvable 返回 True 而 expected False；1123 findReplaceString 返回 'eeebffff' 而 expected 'abcd'），**3 个是参考解依赖 numpy/scipy**（class 2473 numpy；fn_style 2063/6341 scipy，沙箱无该库）。**结论：这 13 题在 datasets 层面就存在“参考解不满足 expected”或环境依赖缺失——属于数据质量问题，应单列**，不是 harness 问题，且不应计入接近 7% 的模型能力。

### 3.2 官方协议（GLM stage5 stdin harness）做了什么

- `scripts/stage5_os_sandbox.py:parse_test_pairs` 把 `test_code` 的 `stdin` 列表逐项 `str()` 后喂子进程 stdin；class-Solution 题的 `stdin[0]` 是嵌套 list 的 `str()`（如 `[[['"@.a.#"', '"###.#"', '"b.A.B"']]]`）。题面只给 LeetCode 式 `class Solution` 签名，不给 stdin/stdout 规范。
- 官方协议下参考解 0/260（0/291）通过（`raw_solution` 没有 `__main__`）；官方通过数：class-Solution 全臂 2–3/260，fn_style 全臂 0/31（`data/test2765_arms.csv`）。
- 官方通过的 3 题（AR1 的 1420/2985/3501）是 `extract_code` 抓到文档字符串内的代码片段而“偶然”输出正确中间值，不是真正的解法——属可复核的协议异常。

### 3.3 harness_v2 重评（0 API，用全部已存 GLM 回复）

| arm | class-Solution 官方 | **harness_v2 class** | harness_v2 class case 通过率 | fn_style 官方 | **harness_v2 fn_style** |
|---|---|---|---|---|---|
| S0 | 2/260 | **5/260** | 0.018 | 0/31 | **16/31** |
| P (A0fix R1) | 2/260 | **3/260** | 0.011 | 0/31 | **17/31** |
| AR1 | 3/260 | **27/260** | 0.116 | 0/31 | **16/31** |
| SkillOpt | 3/260 | **0/260** | 0.000 | 0/31 | **6/31** |

（`results_harness_v2.json → arms`；参考解 249/260 + 29/31 已含于上。）

**失败原因分类（class-Solution，harness_v2）**：绝大多数失败是 `no Solution class`——模型按 stdin 程序写（AR1 的 260 份回复里只有约 20–30 份写了 `class Solution`）；少量 timeout / IndexError / 期望不匹配。即：
- 在**现行官方 stdin 协议**下，class-Solution 的通过率上限近零（参考解 0/260），**官方成绩度量的是“模型能否猜中协议”而非算法能力**；
- 在 **fn-call（D5 式）harness** 下，参考解 249/260 可解，但模型的回复大多**不是** class Solution（skill 教它写 stdin 程序），所以 AR1 也只有 27/260、S0 5/260、P 3/260、SkillOpt 0/260；**即便换 harness，现行 skill 也没有教模型写 class Solution**（唯一例外：AR1 的 LeetCode-Style I/O Protocol 一节使 21–32 份回复写了 class Solution）。
- **不使用“65% 协议 / 35% 能力”的精确归因**：可确证的只有 (a) 官方协议下参考解 0/260 ⇒ 该题型的官方成绩主要由协议决定；(b) harness_v2 下参考解 249/260、AR1 27/260、S0 5/260 ⇒ 换协议后模型仍有大量失败（含 13 题参考解本身不通过的数据问题）。两者不足以把失败精确拆成“协议 vs 能力”的百分比。
- fn_style 31 题：官方 0/31；harness_v2 下 S0 16、P 17、AR1 16、SkillOpt 6 通过——该组在 fn-call 下可解，官方 0 是协议造成。
- **注意**：harness_v2 是审计用替代判题器（D5 语义），不能替换官方成绩；官方冻结分数保持不变。

## 4. Q5：Flash/Pro 为何能超过 SkillOpt，GLM 为何仍有差距（APPS-Plus 口径，2026-12-28 重写）

（完整版见 `APPSPLUS_CROSS_MODEL_WINNING_MECHANISM.md`；此处只列要点。）

- **首要因素是评测接口，而不是技能质量。** Flash/Pro 的历史 APPS-Plus 评测用 D5 路由：`stdin[0]` 能 `ast.literal_eval` 成 list 的题（260 道 class-Solution + 31 道 fn_style，恰好 291 题）走 fn-call harness 直接 `sol = Solution(); sol.method(...)`；GLM 的 12-19 正式评测是纯 stdin/stdout harness（参考解在该协议下 class 0/260、fn_style 0/31）。于是 class-Solution 在 Flash/Pro 上通过 45–149/260，在 GLM 上 2–3/260——这个差距主要是协议造成的。
- **Flash**（Test2765）：S0 2003 / Arm1 2077 / SkillOpt 1956。Arm1−S0 +2.68pp（p=8e-4）的 +74 题 = class-Solution +87、stdin −13；Arm1−SkillOpt +4.38pp（class +104、stdin +13、fn +4）；Flash S0−SkillOpt +1.70pp（p=.019，与 for_review 记录的“SkillOpt ≤ S0”一致：同题下 SkillOpt 略低）。Arm1 的关键规则在其 `## I/O Contract` 一节：“If a `class Solution` stub or value-comparison harness is implied, return the bare value — no `input()`/`print()`/`main`/`sys.stdin`”——即 **D5 判题下的接口规则**。
- **Pro**（_recover 三臂共同 2672）：S0 2130 / Evolved 2151 / SkillOpt 2080；Evolved−SkillOpt +2.66pp（两两 2689 +2.79pp, p=1.5e-4），其中 class-Solution 149 vs 119（+30 题）、stdin +1.8pp；Evolved−S0 +0.79pp（p=.28）。Pro 的 Evolved 技能 3525 字符/5 个 Phase，不含算法模板；class 149/260 来自它写方法签名（D5 可判）。
- **六臂共同 2667**：Pro Evolved 2149 ≈ S0 2128 > SkillOpt 2079；GLM S0 1632 < Routed 1754 < SkillOpt 1856（GLM 为 12-06 crossmodel 批次，与 12-19 formal 不同运行）。
- **GLM 的 SkillOpt 优势**（12-19 formal：SkillOpt 1888/2764=68.31% vs AR1 1728/2765=62.50%，−5.82pp）在 stdin 子集 2473 题上 −6.51pp；其 10 段代码模板（Union-Find/Bitmask DP/二分答案…）在 stdin 协议下有效；Evolver 系列 0 段代码、算法名词 1–2 次。A2（14.5KB 算法模式）306/559 最差，说明“写算法进 prompt”在 GLM 上也不自动生效。
- **结论**：Flash/Pro 的“超过 SkillOpt”和 GLM 的“落后 SkillOpt”不是同一把尺子量出来的——前者主要靠 D5 判题下的接口规则，后者是 stdin 判题下的算法模板覆盖率。跨模型比较必须先统一判题接口。

## 5. 方法/协议审计与证据缺口

1. **任务书缺失**（E1）：`Agent-A_APPS-Plus_Offline_20261227.md` 不在磁盘。本报告按用户消息中的六问与交付要求执行。
2. **harness 审计的边界**：`analysis_harness.py`（第一版）有缺陷已弃用；`harness_v2.py`（D5 语义 + 正负对照验证）是审计算法，不是官方评测；其 27/260 只能用于“协议敏感性”，不得替换官方 3/260。第一版数字（19/260、196/260）作废，保留在 `out/harness_rescore.csv` 仅作对照。
3. **AR1 增益不可逐规则归因**（E5）：Direct 消融未触发。
4. **两次 559 采样不完全独立**（见 2.3），83% 一致率应解读为“T=0 服务端确定性 + 题目难度”的混合。**phi 的更正**：标准 phi 0.636（AR1）/ 0.671（P）；上一版的 −0.089 / −0.129 是公式错误（分子/分母写错），已作废。旧版“AR1 正式 vs P 正式”净差 −1 方向写反，正确是 +1（49/48）。
4b. **13 题参考解不通过 harness_v2**（class 11 + fn_style 2：10 参考解与 expected 不一致、3 依赖 numpy/scipy；见 3.1 与 `harness_v2/reference_validation.json`）：数据质量问题（291 题中约 4.5%）。
5. **A1 的 journal 首条 system prompt 与冻结 A1 文件不一致**（线上记录的是 3987 字符、无冻结 A1 的“Placeholder”等条款，疑似 A1 冻结文件/日志版本差异）——未深究，列为待核（不影响 Q1–Q4）。
6. 无新 API 调用（0/0），未触碰数学线 Agent B 或其文件，所有原始冻结分数未改。

## 6. 统一算法状态（2026-12-28 复核后的停止规则）

- 上一版的 **Unified v1 未经验证，不作为正式算法采用**；本轮按总控指令不启动 C1、GLM K=3、AR2 或其他在线实验。
- 修正后的要点只有（供总控决定是否立项）：
  1. **判题接口先行**：同一基准的所有臂必须共享同一 harness（stdin 或 D5 型 fn-call 路由）；GLM 的 class-Solution 官方成绩（参考解 0/260）不能与 Flash/Pro 的 D5 class 分数同表比较（见报告 2）。
  2. **技能杠杆依赖 harness**：D5 下是 I/O contract 规则（Flash Arm1：class Solution 时 return 不 print）；stdin 下是算法模板（SkillOpt）与流程规则（Evolver）。
  3. **统计门控**：K=1 单次 559 题差异 ≤2pp 在噪声带内（重复采样翻转 16.3%，或按 S0 分层后的条件 phi 0.13 / 0.89）；选择需要两次评测同号或 K=3 多数，且 gate 的净差（Gate337 +29 vs +16）在正式集上缩到 +23（p=.33）。
  4. **互补性**：等预算 Oracle Pass@2 同技能 394 / 402，混合平均 400.5（CI 跨零）；第一轮优势回放 354 ≈ 随机 351.6，无增益证据。
- **不再把 C1 作为推荐**：C1 需要修改评测器（fn-call harness 正式重评 291 题 × 4 臂 ≈1164 次调用），而本轮已用 0 API 把 harness_v2 与 D5 语义对齐并在已存回复上完成离线重评；是否正式启动由总控决定。

## 7. 下一步（仅建议，未执行）

1. 由总控决定：是否用统一的 D5 型路由器对 GLM 的 2765 题做一次正式重评（291 非 stdin 题 × 4 臂 ≈1164 次 GLM K=1 调用，约 1.5h）；若同意，须与 Flash/Pro 历史 D5 分数同口径比较。
2. 若要判定 AR1 vs P：在 stdin 2474 题上做 K=3 多数投票（≈16.6k 调用）把 +0.89pp 的 CI 压到 ±1pp。
3. 数据质量：13 道参考答案不满足 expected 的题（11 class + 2 fn_style）建议在数据层复核/剔除，并在所有模型上统一重评。
4. A1 journal 首条 system prompt 与冻结 A1 文件不一致，待核（不影响 AR1/P 结论）。

---

## 8. C0 最终统计（2026-12-28 总控复核后补充；0 新 API；冻结分数不变）

> 脚本：`analysis_c0_final.py`（→ `results_c0_final.json`、`tables/table_c0.tex`）、`analysis_c0_sensitivity.py`（→ `results_c0_sensitivity.json`、`tables/table_c0_sensitivity.tex`）、`analysis_ref_audit.py`（→ `results_ref_audit.json`）。C0 = 官方官方 stdin 结果（2474 道 stdin 题）+ `harness_v2` fn-call 结果（291 道非 stdin 题：260 class-Solution + 31 fn_style）。**原协议冻结分数不改，C0 只作为协议敏感性口径并列报告。**

### 8.1 总表

| Arm | 原协议 Hard | C0 Hard | Δ（C0−原） | 说明 |
|---|---:|---:|---:|---|
| S0 | 1607/2765 | **1626/2765** | +19 | = 1607 − 2 − 0 + 5 + 16 ✓ 反算一致 |
| A0 | 1657/2765 | **1670/2765** | +13 | 1607 同法：class +1、fn +14，扣官方 class 2 |
| A1 | 1591/2765 | **1611/2765** | +20 | class +11、fn +12，扣 3 |
| **A0fix (P)** | 1705/2765 | **1723/2765** | +18 | = 1705 − 2 + 3 + 17 ✓ |
| **AR1 (frozen 39bfe7c19d2e)** | 1728/2765 | **1768/2765** | +40 | = 1728 − 3 + 27 + 16 ✓ |
| SkillOpt | 1888/2764 | **1891/2764** | +3 | = 1888 − 3 + 0 + 6 ✓ |

### 8.2 配对（4 格 + 双侧精确 McNemar + 10000 次 bootstrap seed42）

原协议：AR1−S0 +121（ao 331/bo 210，+4.38pp CI[+2.75,+5.97] p=2.2e-7）；AR1−A0 +71（307/236，+2.57pp [+0.94,+4.27] p=.0026）；AR1−A0fix +23（266/243，+0.83pp [−0.80,+2.46] p=.33）；AR1−SkillOpt −161（182/343，−5.82pp [−7.45,−4.23] p=2.0e-12）。与 §1.1 完全一致（复核）。

**C0**：

| 对照 | n | both | a_only | b_only | neither | Net | Δpp | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| AR1−S0 | 2765 | 1409 | 359 | 217 | 780 | **+142** | +5.14 | [+3.44,+6.80] | 3.6e-9 |
| AR1−A0 | 2765 | 1431 | 337 | 239 | 758 | **+98** | +3.54 | [+1.84,+5.24] | 5.1e-5 |
| AR1−A0fix | 2765 | 1472 | 296 | 251 | 746 | **+45** | +1.63 | [−0.04,+3.29] | 0.060 |
| AR1−SkillOpt | 2764 | 1546 | 221 | 345 | 652 | **−124** | −4.49 | [−6.15,−2.82] | 2.1e-7 |
| AR1−A1（补充） | 2765 | 1382 | 386 | 229 | 768 | +157 | +5.68 | [+3.94,+7.41] | 2.6e-10 |

C0 的 Test2206 / Test1965 与按题型分解：

| C0·子集 | 对照 | n | a_only | b_only | Net | Δpp | 95% CI | p |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Test2206 | AR1−S0 | 2206 | 283 | 171 | +112 | +5.08 | [+3.22,+6.98] | 1.7e-7 |
| Test2206 | AR1−A0fix | 2206 | 241 | 201 | +40 | +1.81 | [−0.05,+3.63] | 0.064 |
| Test2206 | AR1−SkillOpt | 2205 | 179 | 276 | −97 | −4.40 | [−6.30,−2.49] | 6.3e-6 |
| Test1965 | AR1−S0 | 1965 | 248 | 151 | +97 | +4.94 | [+2.90,+6.92] | 1.4e-6 |
| Test1965 | AR1−A0fix | 1965 | 212 | 185 | +27 | +1.37 | [−0.61,+3.36] | 0.19 |
| Test1965 | AR1−SkillOpt | 1964 | 158 | 249 | −91 | −4.63 | [−6.62,−2.60] | 7.5e-6 |
| class 260 | AR1−S0 | 260 | 25 | 3 | +22 | +8.46 | [+4.62,+12.31] | 2.7e-5 |
| class 260 | AR1−A0fix | 260 | 27 | 3 | +24 | +9.23 | [+5.38,+13.46] | 8.4e-6 |
| class 260 | AR1−SkillOpt | 260 | 27 | 0 | +27 | +10.38 | [+6.92,+14.23] | 1.5e-8 |
| fn 31 | AR1−A0fix | 31 | 4 | 5 | −1 | −3.23 | [−22.58,+16.13] | 1 |
| fn 31 | AR1−SkillOpt | 31 | 12 | 2 | +10 | +32.26 | [+12.90,+51.61] | 0.013 |
| stdin 2474 | AR1−A0fix | 2474 | 265 | 243 | +22 | +0.89 | [−0.89,+2.63] | 0.35 |
| stdin 2474 | AR1−SkillOpt | 2473 | 182 | 343 | −161 | −6.51 | [−8.33,−4.73] | 2.0e-12 |

**C0 新增净增 +22 的来源**：AR1−A0fix 从原协议 +23 变为 C0 +45（+22），按题型拆是 **class-Solution +24**（27 vs 3；原协议 +1）与 **fn_style −1**（16 vs 17），stdin 不变（+22，1725 vs 1703）。即 C0 下 AR1 相对父本的“多出来”的 +22 全部是 class-Solution 题型在 fn-call harness 下的表现，**stdin 上 AR1−P 仍只有 +22（+0.89pp，p=.35）**。

**敏感性**（排除已确认协议问题的题；完整 2765 口径保留）：排除 13 道参考解不通过题（n=2752）AR1−S0 +141（+5.12pp p=4.2e-9）、AR1−A0 +96、AR1−A0fix +43（+1.56pp p=.072）、AR1−SkillOpt −126（−4.58pp p=1.3e-7）；排除 3 道缺库题（n=2762）AR1−S0 +142、AR1−A0fix +44、AR1−SkillOpt −125；排除 260 道 class（n=2505）AR1−S0 +120、AR1−A0fix +21（p=.38）、AR1−SkillOpt −151。

---

## 9. 13 道参考解失败题审计（`results_ref_audit.json`）

分类：**expected 错 8**（1213、3424、529、562、6939、6539、1123、3131；独立对照程序在 harness_v2 下复现参考解值，与存储 expected 不符）、**参考解类型错误 1**（4730：返回 int 1，expected bool True）、**harness 语义 1**（5611：D5 把 grid 的 `"1"` 强制转 int，参考解用 `row[i]=='1'`；1/2 对）、**缺 numpy/scipy 3**（2473 用 numpy；2063、6341 用 scipy）。未修改任何模型程序计分、未按模型输出定制规则；291 题完整口径保留并单列敏感性。该 13 题中 AR1 在 5611 为 2/2（AR1 写了 `str(row[i])` 兼容），其余多为 `no Solution class`。

---

## 10. 历史 Flash / Pro 收益分解（`results_flash_decomp.json`）

Flash（D5 判题）：Evolved−S0 = class **+87**（132 vs 45）+ fn **0**（26 vs 26）+ stdin **−13**（1919 vs 1932）= **+74** ✓；Evolved−SkillOpt = class **+104**（132 vs 28）+ fn **+4**（26 vs 22）+ stdin **+13**（1919 vs 1906）= **+121** ✓；SkillOpt−S0（反算）= class **−17**（28 vs 45）+ fn **−4**（22 vs 26）+ stdin **−26**（1906 vs 1932）= **−47** ✓（与 `for_review` 的 −1.70pp、p≈.019 一致）。Pro：2672 三臂共同（S0 2130 / Evolved 2151 / SkillOpt 2080）与 2667 六臂共同（GLM s0 1632 / skillopt 1856 / routed 1754 / Pro s0 2128 / evolved 2149 / skillopt 2079）分列；三臂共同按题型 Evolved−SkillOpt = class +30 + fn +2 + stdin +39 = +71（两两 2689 口径 +75）。未从 Test 失败记录生成任何技能文本。

---

## 11. 本轮统计口径汇总（论文用）

- 主表 = hard pass@1（全 2765 有效；SkillOpt 2764，缺 6627 一条有效回执）；**原协议**为冻结正式口径，**C0**为协议敏感性口径。
- 每对照报告 4 格（both / a_only / b_only / neither）、净差、pp、配对 bootstrap 95% CI（10000 次，seed 42）、双侧精确 McNemar，按 Test2206 / Test1965 子集与 stdin / class / fn 题型分别报告。
- 13 道协议问题题：主口径保留，另报排除敏感性（两套结论一致）。
- `phi`：标准 phi = (both·neither − a_only·b_only)/√((a_only+both)(b_only+both)(a_only+neither)(b_only+neither))（AR1 两次 0.636，P 两次 0.671；Cohen κ 0.648/0.657）；§2.1 的 0.648/0.657 为 κ。
- 适用范围：C0 不能替换官方冻结分数；跨模型比较只允许同口径（Flash/Pro 历史 D5 与 GLM 官方 stdin 不同表）。

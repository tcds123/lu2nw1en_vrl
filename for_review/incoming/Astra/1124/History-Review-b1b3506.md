# Skill-Evolver　两条实验线的历史复核与下一轮决策

**版本范围**　从 7 月早期记录到 [main · b1b3506](https://github.com/tcds123/lu2nw1en_vrl/commit/b1b35060ab11a66592bcbb3745b7aaf092b7918d)。沿用仓库文件中的日期标签。两名研究 Agent 分别核查项目材料和历次实验报告，主审对照公开源码、原项目记录及后续勘误，并按整数计数复算。

**结论**　两边都要保留模型自主学习的空间，具体干预放在不同环节。APPS 优先测训练中的有效操作能否通过蒸馏、合并进入技能。数学优先测技能已经包含的规则为什么未转化为正确决策。两者均允许单例提出假设、用同一冻结模型求解和编辑、在同题上直接比较完整候选。P/G/C 暂留作可选消融。

**证据边界**　公开仓库不含训练机的完整 outputs、SQLite 和逐条线上日志。本次未修改远端或启动模型。下文区分项目实测汇报、按汇总复算、按舍入率反推和研究建议。公开文本描述有冲突时优先用关联产物的复核记录，不能确认的地方留下具体核查入口。以 pp 表示百分点。

## 一　APPS-Plus

### 1. 历史的哪些结果改变了当前判断

| 时期和对象 | 能确认的事实 | 对下一轮的影响 |
|---|---|---|
| 7 月 V3.2 | 200 题小样本优化后 63.5% 对空技能 57.5%。补跑表中最佳技能 63.41%（2755 有效），空技能 65.64%、种子 64.99%（2765）。旧摘要还有 63.51%，方向相同，分母不齐 | 小面板有筛选价值，领先不能直接外推成全量差。以补全表为准，不做错位配对 [A1] |
| 11 月早期 300 题 | 232 对 211 把真值辅助的路由系统与单份技能相比。还原两边独立作答为 209 对 211，独胜 20 对 22。另有早期变体调用异常退回 S₀，后续 D2 修复 | 撤回早期“显著胜出”。确认模型确实生成不同变体，不能按 S₀ 对错选择线上答案 [A2] |
| 11 月 #48 · Flash | 训练前 80 题、27 题失败池、历史 Val100。Arm1 2077/2765，静态 S₀ 2003，SkillOpt 1956。去除与训练 #3953 近重复的 21 题后，Arm1 对 S₀ 仍 +75/2744。正式轨迹只有首轮晋升 | 这条完整训练路径有成功先例。不要把 pilot 的三连晋升当正式积累证据 [A3] |
| 同期训练消融 | Arm1 对 Arm3 的独胜 309 对 177，净 +132。Arm3 把训练用 S₀ 置空，联动多项机制。Arm2/4 未跑，运行时有 9 个函数题，推翻“干预量必为零” | 保留有内容的初始技能。不能说 132 题全来自函数接口。旧 Step0、token 消融没有隔离训练机制 [A3] |
| 12 月跨模型 | 旧 GLM Routed 对 S₀ +4.67 pp，对 Soft +4.93 pp，对真 SkillOpt −4.22 pp。Pro 的三臂共同集上 Evo 对 Opt +71/2672、对 S₀ +21。两两口径的 +2.79 pp 分母为 2689 | Soft 曾被错标成 SkillOpt。Routed 在选择时漏看已对题回退，后续 Test 已实际测候选。看得到的成绩可保留，门控不照搬 [A4] |
| 历史三轮 Net | 同一份旧 GLM Net 运行，210 题、840 个变体分数记录。三轮 46/49/52 题有正变化，合并后每轮都是 9 个标签，前两轮逐字相同。Val337 的救回/回退为 33/40、38/39、34/34，均未晋升 | 原逐题蒸馏记录缺失，无法判明哪条知识被误删。重合标签也可能来自有效去重、合并失败或模型改写。先查新的真实请求 [A5] |
| 12 月中判题复核 | 21 个函数题 × 41 份历史记录，旧训练结果只通过 1/861。早期归因的 137 项差异经重放，128 来自审计适配器、9 来自 D5 对额外输出的解析。Pro Step3 当时 50/99 被 Step2 的 51 拒，固定程序独立重判 Step3 对 Step8 为 62 对 59 | 训练、选择和终评的接口契约要一致。不得用固定回答重判替代重训或把旧错误直接归给 v3 [A6] |
| 12 月 17–18 日局部编辑 | 初试 Joint 与 Failure-only 均弃权。入选三组 76 题充分性版 Failure-only 平均 +4.82 pp，P1 一度 8 救 0 退。新 78 题四组原版、动作约束、充分性、加 Joint 依次 +0.32、+0.64、−2.56、−4.17 pp | 合法编辑增加未稳定带来高分，不扩成功例拼接或强制局部替换 [A7] |
| 路由与重采样 | 新 112 题两个 S₀ 均为 79，14 题互换。P1 原版 75、路由 76、条件版 78。S₀ 六次平均翻转 14.64%。同 56 次调用的 56×1、28×2、14×4 回放各 −1.11、−0.97、−0.99 pp | 默认每份技能每题一次，提高题目覆盖。单次救回只视为线索。重复采样没有显示足以改变排名的优势，也不能据此断言单次估计更准 [A7] |
| 12 月 21 日程序修复 | 200 题三采样，37 混合、55 全败、108 全过。113 次修复仅 7 个通过，强制两个独立来源后零组。单例 #1050/E1 与 #25/E2 复核 +6.25、+4.69 pp，区间均跨零，确认适用题各仅 1 道 | 不强迫先有两例才允许学习；保留来源和条件，检查在新题上的执行 [A7] |
| 冻结强技能与迁移 | 新外壳 64 道 Train 上 GLM Step15 在 GLM 对空 +13.28 pp，对非空 +5.47 pp 且区间跨零，在 Pro 对空 −0.78 pp。切词规则和等长安慰剂在两模型上均差 0 | 不再扩大跨模型搬运或单句切词实验。空初始化原生训练与非空适配结果各自保留 [A7] |
| 非空训练与执行反馈 | 空 pilot 16×2 中空、原生、Minimal、Original Core 为 16、15、16、14。非空 B/C 七臂 28 轮有 19 份不同合法稿，零晋升。11 份 GLM 重评 5 正、2 平、4 负；部分选择面板父本已 12/12 | 零晋升有天花板和真实回退等多重原因。开发面板覆盖原先正确和失败的题，不反复改门槛 [A8] |
| 执行反馈 v2 | E2 对 S₀ 从 24×2 的 +8.33 pp 变为 96×2 的 −2.60 pp，E1 与 E2 各退 23 次。四初稿 E0 对 S₀ 平均 −7.03 pp，E2 仅恢复 +0.52 pp，E3 又 −1.56 pp | 四稿均为曾被拒稿。两份 B 合计 104→97，两份 C 为 89→98，修后几乎相同。C 起点较低，不能据此判定反馈专门改善全文稿。停止重复十轮方案 [A8] |
| Stage 5 两轮 | Val337 上 A0 R2、A1 R1 净 +21、+16。共同有效 Test2764 上 S₀、A0、A1、强 SkillOpt 分别 1606、1657、1591、1888。A0 与 A1 同时改变提取、合并和编辑 | A0 作为下一轮骨架。A1 的落后不能单归因于局部补丁，历史 A0 的提升也不能自动归因于整个搜索方法 [A9] |

### 2. 三种模型与 SkillOpt 的胜负来源不同

均以各行当次共同 S₀ 划分。救回差等于左侧方法救回数减右侧救回数。保护差等于右侧回退数减左侧回退数。两者相加正好得到净差。模型、预算、训练和判题历史各异，跨行只看现象。

| 同题比较 | N | 双方救回 | 双方回退 | 救回差 | 保护差 | 净题数 | 净差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧 Flash Arm1 − Opt | 2765 | 275 / 168 | 201 / 215 | +107 | +14 | +121 | +4.38 pp |
| 旧 Pro Evo − Opt | 2672 | 179 / 167 | 158 / 217 | +12 | +59 | +71 | +2.66 pp |
| GLM Stage 5 A0 − A1 | 2764 | 279 / 253 | 228 / 268 | +26 | +40 | +66 | +2.39 pp |
| GLM Stage 5 A0 − Opt | 2764 | 279 / 442 | 228 / 160 | −163 | −68 | −231 | −8.36 pp |

Flash 领先的 88.4% 来自更多救回，Pro 领先的 83.1% 来自更少回退。A0 对 A1 的优势主要来自少退 40 题，但追赶强 Opt 时约 70.6% 的缺口来自少救回。将某一个模型的获胜原因推广到所有模型会选错优化目标。旧六臂共同 2667 题的输入代理分层也表明，GLM/Pro 相对各自 Opt 的成绩在列表层为 +47/+32，在字符串层为 −149/+38。优先核实接口，同时保留解题能力方向。

**从汇总能推出的题数范围。** SkillOpt 对 A0 独胜 393 题。S₀ 对 A0 独胜 228 题，其中最多 160 题是 SkillOpt 同样失败的，因此前两组有 68 到 228 题重合。剩下 **165 至 325 题** 是 S₀ 与 A0 都错、SkillOpt 正确。附带程序验证了两个端点均与全部六组配对计数相容。旧答案并集 1885 仅比 1888 少 3，是双方各自独有大量正确题相互抵消后的净差。重新生成程序不受该并集限制。

### 3. 代码核查改变了什么

- **被拒后的池已保留。** [v3 主循环](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/stage5_formal_run_v3.py#L193-L216) 中 parent 取提交技能，pool 取该轮返回的池。[合并与提交](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/stage5_formal_run_v3.py#L364-L417) 中拒稿时仍返回 next_pool。要测的是哪些操作被保留、下一轮能否执行。单纯“加入失败经验记忆”会重复已有实现。
- **泛化过滤确实存在，作用量仍未知。** [生成器](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py#L254-L275) 要求具体步骤。[旧模板](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/experience/templates.py#L80-L143) 在提取和合并时要求跨题型通用。[旧引擎](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py#L892-L1016) 已有 M1/M2 放宽过滤及 M3 局部编辑选项。[实际加载器](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/stage5_run.py#L46-L66) 只装载旧模板，v3 A0 明确走 v2=False。应复用可用部分，单独检验知识准入，保留全文合成。
- **旧代码也有数量限制。** [每题最多提取 3 条、池上限 12 条](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/stage5_formal_run_v3.py#L330-L367)。此前“原算法完全不限制数量”的概括不准确。这不同于 P/G/C 三条直接拼接。第一次对照保持容量一致，观察候选在哪一步丢失再谈扩容。
- **“变体通过”可能被误记为救回。** 第 135–138 行从历史失败池取题并设 s0_soft=0。第 309 行已重跑当前父本，第 335、337 行仍以零作参照、仅检查变体通过且文本不同。父本也通过时只能算保留。常数修正不改变同题排序，却会改变改善方向和证据解释。
- **选优与题型覆盖。** [公共外壳与选择缓存](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/stage5_appsplus_prod.py#L63-L78) 均要求标准输入输出；[历史 Val](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/stage5_appsplus_prod.py#L155-L183) 仅 337 道 stdin 且 S₀ 来自旧 D5 缓存。新候选要使用同协议真实父本。先核题面是否已转换，若公共外壳需改，必须同步建立匹配参照。不要把 57 道历史函数题基础设施异常倒推成当前 Test 的错题数。
- **Mini 可以用。** S₀ hard 分层下 800 题设计最差配对 P90 误差 2.26 pp，方向判据只考察全量差至少 3 pp 的历史配对。559/241 分开后没有同等保证。按项目用途进行开发和冻结复核，分别披露使用记录。剩余 1965 是集合差，仍需核对早期 300 条前缀、重复与历史暴露。无需另造随机划分。[A9]

### 4. APPS 执行决定

A1 已经包含以 trigger、scope、recipe 为核心的结构化经验、去重选择、容量淘汰和局部意图补丁。单独重做这几项会重复旧路线。此次优先保留 A0 的整份合成能力，给同一批有效训练操作两种不同的保留标准，在共同工程修复下做比较。A2 与 A0-fix 可以比较这套知识选择策略的整体效果；A2 与历史 A0 还混有工程和训练随机性差异。没有多次独立训练时，先报告这一轮的实际效果。

优先复用 Stage 5 首轮的真实证据，在统一修复后的 A0-fix 上做一个改动。若已出现可验证操作却被两道模板抽象掉，A2 放宽知识选择。若探索阶段没有产生不同决策，唯一新改动换成差异化变体。若正文已有规则而执行时冲突，唯一新改动换成合成时消除冲突。先锁定分支再看开发分数。条件和容量、验证题与退出规则见同包 Agent A 指令。

## 二　LiveMathBench

### 1. 从早期效果到当前瓶颈

| 阶段 | 可保留的发现 | 应撤回或限制的说法 |
|---|---|---|
| 7 月至 9 月 | 早期曾报约 +16.1 pp。历史 Task1 Math 摘要中种群选择 +10.5、失败驱动 +7.8 pp，慢更新与防退化未确认。另一组同题选择题 +16.82 pp，自由作答 +0.47 pp | 早期 +16.1 的样本身份在项目背景和索引中有冲突，原件不齐。作线索，不能放入当前 K=3 主表。题型差异不能直接外推到新模型 [M1] |
| 9 月 P3/P4/P6 | 旧版“删句”仍含触发短语。真正删掉后，插入可证伪特殊选项时误选率从 33.8% 降至 5.4%；普通五选题正确率 41.0% 对 40.0%，无清晰差异。四技能分半路由仅 +0.83 pp，区间跨零 | 已有实验证明固定措辞会改变选择。不能再把同义重复、手写固定答案或旧路由当成新机制。也不能据此判定所有数学任务饱和 [M1] |
| 10–11 月移植 | AIME 的防截断、细分支和按组准入未形成可直接移植的稳定结论。移植计分、诊断等组件后，LiveMath V3.2 小试十候选零晋升，两次选项编辑有小幅正点估计 | 功能落地、开关启用和性能改善分开。旧 AIME 不作为额外实验线 [M1] |
| 历史 Run A–E | A/B/D/E 的 L2 test106 增益为 +3.77/+6.60/+2.52/+6.92 pp。C 六轮后维持初始文本。Run E 最终文本去掉一个新增专节后与 S₀ 一致，训练开启树、扩段、全局继承和配对重评 | Run D 的 +7 不能填 L2。Run E 可以证明模型产生并提交了一个新策略章节，未隔离树搜索、扩段或提示文字各自的效果 [M2] |
| 修复版 E v2→v3 | warm restart 有版本和状态差别。v3 为 43 个局部编辑、4 个已评扩段，另有 2 个未变文本的 overlay。47 个已评初评下界均未超过零 | 旧 53a9945 的参照错配、续跑状态、预算保存与 Expand 提示冲突需要按实际入口核实。修复验收通过不证明性能上升；终点差也不能归因于某次修复 [M2] |
| 共享重评与 Run F | LEAF2 对 G₄ 同批 K=3 差 0 pp，区间 [−5.35,+5.35]，对 G₁ −2.83 pp，区间跨零。Run F 同父本 12 候选、11 入档、零晋升，关闭了 expand、overlay、crossover、strengthen | 不能据 Run F 否定未启用算子。7ee6 首评下界 +0.47 pp，第二批叶比较材料不齐，无法证明误拒。不同叶诊断多次重用同类错误，不能计为 48 个独立证据 [M2–M3] |
| 12 月中跨模型 | 旧 GLM +23.00 pp 来自 select71。V3.2 Thinking 的 14/65 由 12 训练题和 53 验证题组成。Flash 曾因错误链路、实际 token 上限和超时弃题出现失真 | select71 包含训练题，与 Val53 和 Test106 均不同。无作答、截断、弃题、基础设施缺失和正常答错分列 [M3–M4] |
| Flash 实际两轮 | iter1 Option Comparison 搜索 +20.7 pp、另批重测 +12.68 pp。iter2 Theorem-Level Precision、Hypotheses 相对局部叶分别 +18.8、+15.5 pp。组合 +7.5 pp，下界 −2.3。项目索引记录 iter1、iter2、final 相同 | 需核对候选 ID 与注入文本。不能把局部分数相加，也不能主张连续两次全局提升。检查已有策略为什么没有进一步改变行为 [M4] |
| Flash/Pro/GLM 最近版本 | Flash 完成 12 格。Pro 的最新记录覆盖旧“第 6 步”，现已完成 SkillOpt 训练，统一终评进度以服务器为准，Evolver 曾因参数失败。GLM 正式三臂待核实 | 旧 Pro 内部 0.245→0.538 与统一 S₀ 约 0.299 分开。Flash 早期 55.66% 不替换统一 52.52%。不凭部分结果宣布胜出 [M4–M5] |

**现行数据。** seed42，1∶3∶6，18/53/106，五选项。历史核查的固定句式出现于 85 个正确选项，错误选项 0 次。Train、Val、select、Test 的特殊题占比分别为 12/18、27/53、39/71、46/106。开发集合结构和 Test 不同，分层展示即可，不按 Test 构成回调选优权重。自动发现的任务规律都计入总分。旧版 2∶1∶7 和 test124 不混入。

### 2. V3.2 历史方法在各自配对基线下的表现

下表源自 12 月中逐题差值复核。Meta/普通两列是新增正确**采样次数**，相加后除以 318 得全体增益。十行普通题的 95% 区间均跨零。LEAF2 是回顾选择，不能充当预先指定的正式赢家。

| 方法 | 全体增益 pp | Meta Δ /138 | 普通 Δ /180 |
|---|---:|---:|---:|
| Run A | +3.77 | +14 | −2 |
| Run B | +6.60 | +18 | +3 |
| Run D | +2.52 | +15 | −7 |
| Run E | +6.92 | +25 | −3 |
| G₁ | +3.14 | +12 | −2 |
| G₃ | +5.66 | +14 | +4 |
| LEAF1 | +5.66 | +17 | +1 |
| LEAF2 | +8.18 | +20 | +6 |
| G₄ | +0.94 | +13 | −10 |
| SkillOpt P0-D | +7.23 | +28 | −5 |

**两种排序为何反向。** 从旧汇总推回 LEAF2 是 100→126，P0-D 是 111→134。只看增益，LEAF2 多 3 次；看终点，它少 8 次。差异来自起点相差 11 次。共享重评又没有 P0-D，因此这两组数字不能支持直接胜负或等效。

**共享父本能解决什么。** Run F 初评同一个父本每批答对 53–64/213。7ee6 与 9b40 都答对 66 次，前者相对 54 报 +12，后者相对 64 报 +2。e736 在训练部分 +13/54、验证部分 −6/159。新开发对照共享同一份合规父本、同一题目和选项顺序，直接比较候选。此举减少不必要的参考波动，没有证据保证它会提高解题能力。过往共享父本加 Top-3 的等预算结果仅来自模拟。

### 3. Flash 的四组直接差距和截断上限

每臂 106 题 × 3 次。正确次数和截断次数由仓库报告的舍入率反推，属**计数核对**。Evo−Opt 以原始整数相减。最后一列假设只把现有 Evolver 截断的失败全部改对，其他输出不动。

| 配置 | S₀ | Opt | Evo | Evo−Opt | Evo 截断 | 全改对后仍差 |
|---|---:|---:|---:|---:|---:|---:|
| 16K ON | 81 | 113 | 92 | −6.60 pp | 153 | 0，界无区分力 |
| 32K ON | 113 | 167 | 148 | −5.97 pp | 58 | 0，界无区分力 |
| 64K ON | 142 | 192 | 168 | −7.55 pp | 3 | **21 次** |
| 32K OFF | 125 | 165 | 139 | −8.18 pp | 11 | **15 次** |

64K 下，即使把 Evolver 的 3 个已记截断都变为正确，也只有 171/318。32K OFF 同理至多 150/318。仅处理这些固定答案的截断不能追平。若改变技能也重塑未截断答案，结果不受这个界限制。任何未知结束状态由随包工具按“失败且可能可修复”保守处理。

**32K ON 的定位。** 按报告 §2.4 反推，S₀/Opt/Evo 在 Meta 为 17/69/55，在普通题为 96/98/93。Evo 对 S₀ 的 +35 次由 +38 和 −3 组成，Opt 对 Evo 的 +19 次由 +14 和 +5 组成。只达到 Opt 的 Meta 成绩并保持普通题不变将是 162/318，仍差 5 次。16K 的早期分层反推也显示，两者相对 S₀ 的 Meta 增量约 +40/+22，普通题约 −8/−11。两种技能都已有相关策略，下一步要看同一规则在剩余错题上究竟缺失、冲突、未执行还是执行后仍错。

**Thinking 交互。** ON 相对 OFF，S₀ 为 −12，Opt 为 +2，Evo 为 +9。相对 S₀ 的差中差是 Opt +14/318、Evo +21/318，即 +4.40、+6.60 pp。Opt 的相对优势扩大 14 次里，有 12 次来自参照降低。必须用四臂同题计算交互区间。现有材料不足以确认 Thinking 提升了学习过程。

**三个统计更正。**

1. [采样代码](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/rl/train/verl1/skill_evolution/runf_lib/tf_global_v2_math.py#L225-L289) 先记截断，最后用末次覆盖。16K S₀ 样本截断 46.9% 高于题级 42.5%，与“任一次截断”的定义不相容。题级 T/N 和八组分解需用原记录重建；总正确次数另行累加。不能依据旧 17%–28% 进行因果解释。
2. [打印逻辑](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/flash_study/skillopt_gain_audit.py#L216-L222) 的 NonMeta 均值引用了 m_nontrunc。32K ON Evo 的普通题应按分层表核为 −3/180，即 −1.67 pp。原 +1.27 pp 不满足整数及全体加权约束。
3. 以 [明细各组区间](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/skillopt_gain_audit_report_20261223.md) 为准，Evo 16K ON 与 32K OFF 的区间下界均为 −2.20 pp，八组有六组名义区间全正。直接 Evo−Opt 区间不能用两份对 S₀ 的区间拼出。

### 4. 数学执行决定

跨版本最值得保留的线索来自行为对照。9 月实验表明删掉一段话并不保证触发因素消失。历史 Run E 说明扩展章节有成功先例。Flash 中 SkillOpt 在首步已经写入策略，后续第 7–8 步仍调整决策优先级，选择成绩从约 0.302 经 0.415 到 0.509；Evolver 早在首轮也形成对应策略。以上共同支持对比“原章节内补充”和“针对未执行或互相冲突的指令改变决策次序”。策略内容、位置和篇幅一起变化，首轮不能把效果单归给章节位置。

先补齐 Pro 与 GLM 的旧协议，再从 Flash 32K ON 当前赢家继续一次。用同一训练诊断只比较原局部编辑和允许修改冲突、顺序或独立章节的全局修订。相同文本不重评；同一 P 下 Val53 评一次，最多 318 个新增候选求解位置。胜者只做一次冻结终评，明确为续演化。具体恢复与决策条件见 Agent B。

## 三　论文使用与复核索引

- **可以作为主结果整理**　Stage 5 共同 2764 题上 S₀ 58.10%、A0 59.95%、A1 57.56%、Opt 68.31%。缺失为 Opt 的 #6627。A0 对 S₀ 的 51/2764 为 +1.84515 pp，保留两位 +1.85；与仓库写法 +1.84 的差异来自小数处理。精确 McNemar 双侧 p≈0.0263，未经多重校正。Flash 使用相同题目与配置的三臂准确率，重建直接方法差和分层区间。分别说明训练起点、选择数据、轮数、实际预算。
- **保留为历史旁证**　Flash APPS 旧正式版、Pro 与 GLM 的旧比较、Run E、LEAF2、不同初始技能和不同预算的结果。旧 Flash/Pro 分数字节绑定仍有不确定性。历史技能是否等于现有冠军，要同时核文件和实际注入文本；17,598 字符与 17,658 字节可以同时成立。原生 SkillOpt 训练配置有 patch 证据，不宜统称整段重写。
- **暂停报告**　未经复核的 Flash 截断归因、Pro 内部训练中测试值、GLM select71 当作 Test、旧路由辅助分、未跑分支的零成绩。项目内“与 SkillOpt 持平”若仅指点估计接近，应照实说明；要写统计等效需事先定义容许差距。题级区间不覆盖完整训练间的不确定性。
- **共同研究问题**　模型能否从自己执行过的任务中识别有用的决策，并在后续迭代保留、修正和应用？APPS 侧测操作在多次摘要中何时消失；数学侧测已经学到的规则在何处失效。两项方案尚未实测。若两边的生成操作不同，论文需分别写清，共同问题不自动等于同一个已经验证的算法。

### 资料定位

以下为本次读到的主要项目证据。旧档里的数字若被后续重判或更正，以上文给出的适用范围为准。

| 编号 | 可追溯来源 |
|---|---|
| A1 | [7 月全量复测及补全表](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/memory/appsplus-full-test-reversal-20260718.md) |
| A2 | [11 月路由拆分](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/memory/appsplus-attribution-decompose-26vs5-20261116.md) · [11 月 20 日协议审计](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/phase3_appsplus_main_result_audit_20261120.md) |
| A3 | 项目《论文项目背景11-24》§2–3 · [运行与勘误索引](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/MEMORY.md) 搜索 #48、#93、D2 · [正式比较表](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/for_review/EXPERIMENTS.md) |
| A4 | [跨模型门控报告](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/xmodel_gate_unified_report_20261209.md) · [APPS 实现](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/for_review/ALGORITHM_APPSPLUS.md) · 项目《论文review后实验1217》§3 |
| A5 | [三轮经验生命周期原始审计](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/stage5_appsplus_historical_audit_20261216.md) · [数据库存及历史重合](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/stage5_appsplus_audit_inventory_20261216.md) |
| A6 | 12 月 16 日归档评审、项目 12 月 17 日复核和后续第三轮裁决 `report_round3.md` · [历史复核目录](https://github.com/tcds123/lu2nw1en_vrl/tree/b1b35060ab11a66592bcbb3745b7aaf092b7918d/review_followup/285be1c) |
| A7 | 项目实跑记录 `skill_local_night_20261217`、`skill_operation_round_20261218`、`skill_scope_round_20261218`、`skill_weekend_20261218`、`skill_execution_evidence_20261221`、`skill_single_experience_20261221`，及 `OVERNIGHT_RESEARCH_REPORT.md`。依据已提供的结果正文，未获得对应机器上所有原始文件 |
| A8 | [非空初始化与零晋升记录](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/appsplus_zero_promotion_v3_20261223.md) · [执行反馈 v2 正式开发结果](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/appsplus_execution_guided_v2_results_20261223.md) |
| A9 | [Stage 5 最终汇总](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/appsplus_stage5_test_final_results_20261224.md) · [四臂入口](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/stage5_test_eval.py#L32-L37) · [Mini 设计与配对计数](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/mini_benchmark_report.md) |
| M1 | 项目《论文数学数据集背景》§2–3 · [历史索引](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/MEMORY.md) 搜索 P4、on_noMetaTrigger、P6、pool_filter。7 月与 9 月旧版成绩只用于梳理机制 |
| M2 | 12 月 16 日归档评审 §1.1、§3–4 · 项目数学补充审计 53a9945 §4–9 · [12 月 9 日设计对比](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/livemath_original_vs_redesign_20261209.md)。Run E 归属以实际最终文本核查为准 |
| M3 | [历史双周报告](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/livemath-biweekly-report-20261215.md) · [候选分布](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/weekend_task4_candidate_mechanism_20261214.md) · 项目《论文review后实验1217》§4 |
| M4 | 项目《LiveMathBench 数学线研究进展与实验记忆1223》§4–8、§14 · [Flash 分层与截断明细](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/skillopt_gain_audit_report_20261223.md) |
| M5 | [Pro 启动](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/flash_study/launch_pro_evolver.sh) · [GLM 启动](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/flash_study/launch_glm_evolver.sh) · [统一评估](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/flash_study/unified_eval_3arm.py) · [编排器](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/scripts/flash_study/overnight_orchestrator.sh) |
| 决策参考 | 项目《Skill-Evolver 研究反思》· [12 月 17 日止损清单](https://github.com/tcds123/lu2nw1en_vrl/blob/b1b35060ab11a66592bcbb3745b7aaf092b7918d/docs/research_stop_loss_20261217.md)。历史清单以当时问题为准，新增结果优先 |

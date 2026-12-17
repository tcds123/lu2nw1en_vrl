# 第二轮离线复核报告（P0-1 / P0-2 / P1-1 / P1-2 / P1-3）

运行目录：`review_followup/285be1c/285be1c-20261217-104509/` · 提交 285be1c · API 调用 0 · 所有历史程序仅在 Stage 5 chroot jail 执行

## 首页四问

1. **Pro Step 3 为什么被原生评分拒绝，又为什么被新协议选中？**
   原生（存储）评分用 native stdin 判题器，21 道函数题几乎全部 fail：Step 3 与 Step 8 的 21 题都是 0/21（存储），
   因此原生分只由 78 道 stdin 题决定：Step 3 = 50/99（45 题与 Step 8 共同正确，5 题仅 Step 3），Step 8 = 53/99
   （另 8 题仅 Step 8），Step 3 比当前最佳低 3 题（50 vs 53），被拒绝。换 D5 契约判题后 21 题开始有信号：
   Step 3 通过 8/21、Step 8 通过 2/21（其中 6 题仅 Step 3；Step 8 在这些题里没有定义 `Solution` 类或把方法写成了
   不同名字的顶层函数，故入口不匹配直接 0）。总分变为 Step 3 = 58/99 vs Step 8 = 55/99，Step 3 用函数题优势
   （+6 题）超过 78 题上的劣���（−3 题），成为第一名。同一机制在 v2 下结果一致（62 vs 59）。
2. **是否已经观察到某些候选在改善目标行为时破坏原有正确行为？**
   是，但不是"接口 vs 原对题"的直接交换，而是**候选之间的取舍**：仅函数题打分时 Pro Step 3 比 Step 8 多 +6 题，
   但在 78 道普通题上少 3 题（only3=5、only8=8，且这 8 题在 Step 8 中多为 stdi�� 程序正确、Step 3 为算法/输出错）。
   即 Step 3 改善函数接口行为的同时在 78 题上回退 3 题。跨候选"总分提高但子群退化"同样存在：
   GLM Step 15 相对 Step 11 总分高 5（53 vs 48，d5），但特殊 21 题两者均为 0（无结构增益）；
   Pro Step 3 相对 Step 2 总分高 4（58 vs 54，d5），但 other78 由 51 降到 50（−1 题，子群退化）、special21 由 3→8（+5）。
   结论：在 99 题样本内确实存在"改善目标子群 ⇄ 损害原对子群"的候选对，但幅度小、需要新题确认。
3. **现有候选池中是否存在评价机制可以识别、但历史优化遗漏的更好候选？**
   存在候选但**证据有限**：Pro Step 3 在 D5/v2 下都是第一名（58/62），且在任何单题删除下都不变（leave-one-out
   0 变更）、qid bootstrap 仅 43.5% 选中（因为并列多）；在历史存储评分下它排第 4 名左右（被 reject）。GLM 的
   Step 18 在 v2 下排第一（56），但对单题敏感（去掉 4299 或 737 就回到 step 15）。所以"被历史遗漏"的候选存在
   （Pro step3、GLM step18/14），但它们的领先优势（2–3 题/99）与抽样的统计分辨率同量级（bootstrap 39%），
   不能宣称"更好"。
4. **若重新设计算法，应优先改什么？**
   优先级：**反馈协议 > 评估预算分配（共享父本/复核）> 候选选择目标 > 候选生成**。
   - 反馈协议（判题器与选优分数口径）改变能直接决定赢家（Pro Step3/8 在存储下 50/53，D5 下 58/55），
     是最先要修的东西（选优必须与最终判题同一协议）。
   - 评估预算分配：等预算模拟显示共享父本+Top-3 复核把真增益 5pp 的选中率从 0.37→0.68（A→C），
     8pp 从 0.57→0.91，而不改变"无增益时假晋升"的本质。
   - 选择目标（J_lambda 加权/按子群加权）只改变少量候选（见 p1_1_objectives.json），影响远小于协议。
   - 候选生成（更多候选/算子）现阶段不应加：Run F 12 候选只靠 1–2 个真有效候选决定结果。

## P0-1 计数修正与判题差异

- 计数（`results/p0_1_counts.json`，来自 b3_records.jsonl）：
  - 21 道不同 qid；唯一 (model,qid)=42；唯一 (model,step,qid)=861；回答记录 861；测试用例数 1394。
  - PASS 记录（分母 861）：stored/native = 1（GLM step11, 4003）；D5 = 76（GLM 5 / Pro 71）；v2 = 213（GLM 66 / Pro 147）。
  - 唯一通过的 qid：stored 1；D5 12；v2 19。（原先报告的 "28 个不同题号" 是 (model,qid) 对的计数 28，
    不是 qid 数；模型合并后唯一 qid 为 19，模型×题号 28，记录 213。）
- D5 vs v2 2×2（861 条）：(1,1)=76；(0,1)=137；(0,0)=648；(1,0)=0。
  137 条不一致全部是**多用例 fn-call 题**（114 条 3 用例 + 23 条 2 用例）：D5 驱动每个用例输出一行 JSON，
  D5 对整段 stdout 做一次 `json.loads` 失败（"no parseable output"），而 v2 逐行/取最后一行 JSON 解析。
  单因素验证：只把 D5 的解析改为按行取最后一个含 ok 的 JSON（不动任何其他规则），在固定随机样本
  24/137 条上 24 条全部由 0→1（`results/p0_1_lenient_d5_sample.json`）。
- 归因分类：137 条全部 = "多用例 JSON 行解析容错"（v2 修复 B）。不存在代码提取、入口选择、参数绑定、
  返回值比较、truncate/顺序、超时策略造成的 D5-v2 不一致（d5=1,v2=0 为 0 条）。
- 另：D5 与 oracle 路由版（runner_v2_contract_route）在 4059 条上完全一致。
- Pro Step 3/8 与 GLM Step15/18 在三种规则下的结果已分别复算（`results/p0_2_step3_vs_step8_paired.json`、
  `results/b3_replay_analysis.json`），结论见首页。

## P0-2 Pro Step 3 vs Step 8

技能文本（完整文本见 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_000{2,3,8}/candidate_skill.md`）：
- S0 (1797 B) → Step 1 (2738 B, accepted) → Step 2 (4057 B, accepted, +4/99) → Step 3 (6319 B, **rejected**, 50/99)
  → ... → Step 8 (5938 B, accepted, 53/99)。
- Step 3 新增：Output Length Management、Multi Test-Case Input Iteration、Pre-Submission Output Verification
  （含"若期望输出是 list 必须 print 列表；若为带引号字符串输出引号"）、State Machine via Loop Phases；
  同时合并 6 条小 patch。**没有**任何关于"保留 class Solution/函数签名、实现题面给定方法"的内容。
- Step 8 相对 Step 2：改写 Output 段为 ABSOLUTE REQUIREMENT（要求响应只含一个 code block，去尾随零，
  列表输出要求），新增 "Before You Write ANY Output"（按样例判断输出类型）、Split-Point Accumulator；
  删掉了 Step 3 的 Output Length Management、Multi Test-Case、Pre-Submission Verification、State Machine 四节。
- 行为差异（逐题配对表，`results/p0_2_step3_vs_step8_paired.json`）：
  - 78 题：三者（stored/d5/v2 相同）both=45, only3=5, only8=8, neither=20；
  - 21 函数题：stored both=0/only3=0/only8=0/neither=21；D5 both=2/only3=6/only8=0/neither=13；
    v2 both=5/only3=7/only8=1/neither=8。
  - Step 3 相对 Step 8 的接口优势：D5 下 6 题（920,2009,2234,4003,5430,5978）仅 Step 3 通过，
    Step 8 在这些题里都没有 `class Solution`（写成 `def is_subsequence` / `def unique_paths` / `def solve` 等
    顶层函数或名字不同），入口不匹配；Step 3 的 21 题里 `class Solution` 出现在 9/21，Step 8 是 4/21。
    所以差异来自入口声明/函数签名遵循，不是调用后的算法正确性（D5 下 both pass 的 2 题两边都算法正确）。
  - 78 题上的差异来自算法/输出格式（Step 3 在 8 题上为 nonzero returncode / stdout mismatch，Step 8 正确；
    Step 8 在 5 题为 wrong-answer 或 timeout）。
  - 推导"Pro Step 3 在 D5 下至少通过 6 道函数题、Step 8 至多通过 5 道"：实测 Step 3=8≥6、Step 8=2≤5，
    成立。分差：D5 第一名 Step3 58 vs 第二名 14/16/18 并列 56（差 2）；v2 第一名 62 vs 18/61（差 1）；
    stored 第一名 Step8 与 Step14 并列 53（差 0，平局按先到得 Step8）。Leave-one-out：D5/v2 无单题改变赢家；
    stored 下 3 题改变（改到 14）。qid bootstrap：D5 下 Step3 选中 435/1000、Step14/16/18 各 ~130；
    stored 下 Step8 234 vs Step14 239。候选池重放≠重新训练（若重放改变赢家，后续生成血统会变，本分析不模拟）。

## P1-1 能力演化轨迹

- 表：`results/p1_1_candidates.md` / `results/p1_1_candidates.json`（每候选：step、hash、已接受、三种规则 hard、
  21 题函数 hard、class/signature 声明数、rescue/regress vs S0 和 vs parent、子群）。
- 关键观察：
  - GLM：各步 hard_d5 稳定在 39–53；特殊 21 题除 baseline/step1 外全部 0（d5）；stored 与 d5 的接受序列
    从 [1,3,4,8,9,15] 变为 [4,8,9,15]（d5 下 step1 为 44 低于基线 45，不再 accept）；v2 下 step18（56）>
    step15（55），最佳变为 step18。
  - Pro：d5 分数 47–58，函数通过数 step3=8 最高，step8=2；v2 62–50。
  - 被历史拒绝但有竞争力：Pro step3（d5/v2 第一）、GLM step18（v2 第一）、Pro step14。
  - 被全面支配的历史赢家：没有（在 stored 规则下 step8 也有 53 并列最高，但 d5 下被 step3 全面支配）。
  - 子群退化：Pro step3 相对 step2：hard_d5 54→58（+4），other78 51→50（−1），special 3→8（+5）。
    相对父本 step2：rescue 10 / regress 6（d5 规���）。
  - Pareto（stored,d5,v2）：GLM {15,18}，Pro {3,14}。
- 目标敏感性（`results/p1_1_objectives.json`）：
  - J_lambda（gains - λ*regresses）：GLM 在所有 λ 下 step15 仍是 stored/d5 赢家、step18 是 v2 赢家；
    Pro stored 下 step8 恒赢家；d5 下 λ≤1.5 为 step3，λ≥2 变为 step14；v2 下 λ=1 为 step3，λ≥1.25 为 step18。
  - J_w（w 为函数题权重）：GLM stored 断点 w=0.574（15 vs 11），d5 w=0.73，v2 w=0.403（18 vs 15）；
    Pro d5/v2 断点 w=0.119（8 vs 3），stored 永不切换（step8 同时是两组最好）。
  - 这些只是探索，不做正式权重选择。

## P1-2 Run F 等预算选择模拟（合成，标注假设）

- 预算 24 单位（1 单位 = 71 题×3 = 213 采样；单位 A = 12×(cand+parent)=24 = Run F 名义成本 5112 采样）。
- 4 规则（脚本 `scripts/p1_2_equal_budget.py`，3 百次/场景）：A 独立父本重采；B 共享父本（省下的 11 单位用于
  11 个额外父本批次平均）；C 共享父本+Top3 独立复核（19 单位+5 单位父本）；D 分阶段淘汰（Top6 二次共享父本）。
- 结果（`results/p1_2_equal_budget.json`，P_select_best / E_loss_pp）：
  - 无增益：所有规则 P_pos_point = 0.90–1.0（A 1.0；B 1.0；C 0.917；D 0.903）→ 现行"只要正点估计就评"
    不是误晋升，误晋升是后续按正点估计接受决策的问题；规则 A/B 的 P_pos 恒为 1。
  - 1 个真增益：1pp 约 0.14–0.18；3pp A 0.26 / B 0.32 / C 0.42 / D 0.39；5pp A 0.37 / B 0.49 / C 0.68 / D 0.69；
    8pp A 0.57 / B 0.81 / C 0.91 / D 0.96。
  - 多候选不同增益、相关 0.5、有回退候选：D/C 均优于 B 优于 A；期望损失（相对最优候选）A 3.4pp → C 0.75pp（8pp 场景）。
- 假设：题难度 U(0.2,0.7)，候选独立同分布（相关场景 rho=0.5），k=3，无截断/超时噪声；已用 Run F 实际
  逐题差值（−6..+12 计数）做量级校准。合成结论不能当作 Run F 的真实错误。

## P1-3 独立开发题可用性

- Bolton val 394 = gate-eligible 337（78 选优 + 259 其它）+ excluded 57（21 选优 + 36 fn-call infra）。
  `results/p1_3_pool_inventory.json`。
- 无合规、未使用、独立的开发池：未进 selection 的 36 道是历史上被列为 fn-call infra 的排除题（不能直接当干净
  开发题用，除非重新审计）；train 785 全部参与过训练。Test 不读取、不可用。
- 因此 E1（Pro Step3 vs Step8）与 E2（GLM 指令 A/B）**都没有可用的独立开发题**；只能做历史 Validation 上的
  "已用集受限比较"（标注历史使用），不能以新样本外验证宣称结论。
- 两份申请（已按此限定重写，不扩大数据权限）：
  - E1：在历史 Val 99 题（已用）冻结 Pro Step3/Step8 两个技能，同判题协议 D5 复核 21 题（可离线，0 调用；已做）+
    若要新生成需在 Val 有标签的子集上，但无干净独立集 → 申请降级为"仅离线复核+已用集报告"，不申请 API。
  - E2：GLM 显式签名指令 A/B 同样缺少未用开发题；在证明确有独立集前不申请 API；原 228 次生成申请暂缓。
- 功效备注：n=57 函数题配对（McNemar 精确）在 α=0.05 双侧、baseline p≈0.15–0.3 下，对 +10pp 的检验功效约
  30–50%，只能发现大效应；这是另一个不应在无独立集时开跑的理由。

## 交付物索引

- P0-1：`scripts/p0_1_counts_reconcile.py`→`results/p0_1_counts.json`、`p0_1_d5_v2_2x2.json`、
  `p0_1_lenient_d5_sample.json`；`scripts/p0_2_winner_stability.py`→`p0_2_pro_winner_stability.json`
- P0-2：`results/p0_2_step3_vs_step8_paired.json`、`p0_2_step3_vs_step8_summary.json`、技能 diff 见本节及
  `for_review/results/.../steps/step_000{2,3,8}/candidate_skill.md`
- P1-1：`scripts/p1_1_candidates.py`、`p1_1_objectives.py`→`results/p1_1_candidates.{json,md}`、`p1_1_objectives.json`、`p1_1_pareto.json`
- P1-2：`scripts/p1_2_equal_budget.py`→`results/p1_2_equal_budget.json`
- P1-3：`results/p1_3_pool_inventory.json`
- 测试：`tests/test_b2_fixtures.py`（已通过）；manifest 更新见下

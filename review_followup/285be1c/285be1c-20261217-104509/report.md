# 第一轮离线复核报告（review_followup/285be1c/285be1c-20261217-104509）

日期：2026-12-17 · 提交 285be1c · API 调用 0 · 训练 0 · 原始产物未改 · 所有执行在 Stage 5 chroot jail

## 0 首页三问

| 问题 | 答案 | 证据 | 限制 |
|---|---|---|---|
| 评分能否识别接口行为变化？ | 能，且差异巨大：存储的 SkillOpt selection_eval 分数来自 **native stdin 判题器**（truncate 把列表参数 str 化成 stdin），21 道类/函数题 861 条记录仅 1 条通过（GLM step11 q4003，且为 stdin 读括号列表的 `solve()`）。换 D5 契约 harness 后 21 题通过 76/861（16 id），换 v2 后 213/861（28 id） | `results/b3_records.jsonl`、`b3_replay_analysis.json` | 22/21 题不含 stdin 题，契约路由不带歧义 |
| 固定回答重判能否改变赢家？ | 是，且因判题器而异：R2_d5 下 GLM 接受序列 [1,3,4,8,9,15]→[4,8,9,15]（最佳仍 15），Pro [1,2,8]→[1,2,3]（最佳 8→3）；R2_v2 下 GLM 最佳 15→18（对单题 4299/737 敏感），Pro 仍 3 | `b3_replay_analysis.json`、`b3_leave_one_out.json` | 固定候选池重放，不能推出重新训练的收益 |
| 下一笔预算最值得验证什么？ | GLM 函数题显式签名要求（固定技能、温度、判题）—见 §7 单实验申请 | §7 | 不放行任何真实调用 |

## 1 评审事实复现与差异清单（A）

- `verify_285be1c.py` 在 for_review 上运行成功（exit 0），输出 `results/replay.json`，核心数字与评审一致：
  两模型共用 99 题（21 道 special），861 条记录，1 条通过（GLM step11 4003）；actual/full_highs/reduced_highs
  GLM [1,3,4,8,9,15]、Pro [1,2,8]；六臂交集 2667，分组表 1520/427/112/608 与 delta 一致；Run F 12 候选、
  jaccard、53 题反向符号一致；`from_audit_only` strings [−149,+38]、other [+47,+32]。
- `audit.py`、`gate_mock.py` 重跑输出与原件 JSON 完全一致（`results/audit_rerun.json`, `gate_mock_rerun.json`）。
- 差异/新发现（评审未涉及，本轮新增）：
  1. **selection_eval 的判题器身份**：861 条记录的存储分与 native stdin 判题器 jail 重放
     99 题×40 表**全部一致（4059/4059）**；用 D5 契约 harness 重判则 21 题出现 76 条通过。
     说明 SkillOpt 选优反馈**从未看到**函数接口能力（D5 在 train/val 上只用于 TF 优化器而非报名 SkillOpt 选优）。
  2. 21 道题的 truncate 后配对顺序 7 道与原始不同（`b1_contracts.json`：order changed 7/21，multiset 21/21 相同）。
  3. 21 题 34 对全部与 data_with_id 逐字节一致（stdin/stdout）。15 道类方法+6 道独立函数��无真正 stdin 题。
- 无法独立核实项：Pro 三臂 cache 缺 20+31 个内层 id（仍是外层 pass_rate 口径）；`glm_soft_vs_routed_paired.json`
  及其差额原因本轮未复算（不用于结论）。

## 2 861 条历史回答的重评与候选选择轨迹（B3）

加载规则：`skillopt/evaluation/gate.py` — accept_new_best 当 cand > current 且 > best；等分不晋升。
- R0（存储 99 hard）：GLM [1,3,4,8,9,15]，Pro [1,2,8]，与 history.json 逐步一致；
  R0_78（仅 78 题重算）：接受序列不变（21 题历史分全 0 或 1 条，不改变顺序）。
- R2_d5（78 存储分 + 21 题 D5 契约分）：
  GLM 接受 [4,8,9,15]（首次分歧 step 1：R2 候选分 44/99=0.4444 对基线 41→45/99=0.4545 未超过，reject；
  存储序列则 step1=43/99 却因第一版基线 41/99 而接受），Pro 接受 [1,2,3]（首次分歧 step 3：R2 候选 58/99
  超过 R2 当前最佳 54/99，存储分仅 50/99 未过）。
- R2_v2（78 存储分 + 21 题 v2 分）：GLM 接受 [9,15,18]（最佳 18 0.5657），Pro 接受 [1,2,3]（最佳 3 0.6263）。
- R3（全 99 题 d5/v2）：等价于 R2（78 题在 d5/v2 下 stored hard 无变化，0 条 flip）。
- 单题 leave-one-out：R2_v2 GLM 去掉 4299 或 737 → 最佳回到 15；R2_d5 无单题改变赢家。

## 3 跨模型收益反转分析（C1）

独立从六份缓存+archive test items 重算（`c1_strata_recompute.json`）：
- 交集 2667：strings 2377 / other 290。与评审表一致。
- strings 层：GLM SkillOpt net +266（393/127，救回率 49.3%/回退率 8.0%）；Pro SkillOpt net −24（155/179，37.4%/9.1%）。
  GLM Routed net +117（305/188），Pro Evolved net +14（163/149）。
  → Routed−SkillOpt −149；Evolved−SkillOpt +38（=字符串层贡献 187）。
- other 层（列表输入）：GLM SkillOpt −42（4/46），Routed +5；Pro SkillOpt −25（12/37），Evolved +7。
  → GLM −47、Pro +32（反向抵消 15）。
- 字符串层回退原因（SkillOpt vs S0 fail_reason）：GLM 127 条回退中 114 stdout mismatch、9 nonzero
  returncode、4 timeout（无 Solution NameError）；Pro 179 条回退中 130 stdout mismatch、40 nonzero
  returncode、9 timeout。没有 NameError: Solution 的字符串题回退 → 字符串层反转非接口问题，而更可能
  是格式/算法细节（需逐题 trace 才能进一步分，缓存只有 fail_reason 摘要）。
- **不采纳"字符串层=接口"解读（按数据修正评审的隐含假设）**：字符串层（两模型的 SkillOpt 文本不同）反转在字符串题，
  接口误差集中在列表层（other）；故不能把两模型排序反转归因于接口。

## 4 Run F 候选与评价可靠性（C2）

- 核验（`c2_runf_simulation.json` verify 段）：12 候选同一父本 0c05cbd8a8；12/12 EVALUATED，
  11 入档（7db2642902 未入档），facet_edit promoted=0，其余算子 attempted=0；select_results 仅
  6 候选汇总（LEAF2 0.3192 最高，7ee6 0.2535，e736 0.2723，2aeb 0.2487，c68a 0.2371，S0 0.2300）。
- 合成模拟（n=71,k=3，12 候选，p∈[0.2,0.7] 异质题，400 次，seed 42/11）：
  - 无真实增益：独立父本"有候选 delta>0"的概率 100%，共享父本 90.7% → 现行判据几乎必产生正向点估计；
  - 1 个候选真实 +3pp：独立父本选中正确候选概率 ~19%，共享父本 ~26%；
  - +5pp 1 个：33.7% / 53.3%；+5pp 2 个：53.0% / 77.0%。
  - 结论：**当前 n/k 无法把候选差异与采样波动区分**，证据不支持继续增加搜索复杂度；若要继续，
    先共享父本或加大每题评估次数（同预算）。
- 理论：71×3=213 次/候选，配对差的标准误 ~ sqrt(2*p(1-p)*3) 计数级别；3pp 效应仅 ~6 次计数差。

## 5 文稿修订建议（D）

见 `suggested_edits/README.diff`、`suggested_edits/EXPERIMENTS.diff`、`docs_draft_revision.md`（未修改冻结快照）：
- README §3.3.2 补 selection_eval 判题器身份与六臂分层数字；
- EXPERIMENTS §3.3.2 补 strings/other 分层；
- EXPERIMENTS 案例 2 补 Run F 分辨率模拟结论。

## 6 本轮新增脚本、测试、命令、输出

见 `README.md`、`manifest.json`（含 SHA-256）；测试 `tests/test_b2_fixtures.py` 通过（31 fixtures, 0 mismatch）。

## 7 下一项最小实验申请（不启动）

**研究假设**：在 GLM-5.2 上，对题面带有明确函数/类签名的 APPS-Plus 题，把生成指令从"写 stdin/stdout
程序"改为"实现题面签名（类方法/独立函数），其他题保持 stdin/stdout"，能提高契约判题下函数题组的
硬通过率（机制指标：接口调用成功率）。

- 对照：A=历史用户指令（读 stdin/stdout），B=显式签名要求（题面信息，不透露隐藏用例/参考解）。
  同一技能（冻结 S0 文本）、同一模型（glm-5.2）、温度 0、max_tokens 16384、同一 D5/v2 契约判题。
- 样本：Bell 协议——57 函数题（21 选优+36 其它，若可用）+57 字符串/列表题对照，2 臂各 1 次生成 =
  228 次生成调用；主指标：函数题组逐题硬通过率差（配对）；保护指标：stdin 组原对变错净变化。
- 成功条件：函数题组硬通过差 >0 且下界>0（按 57 对配对检验），且 stdin 组回退不显著。
- 失败条件：函数题组无显著改善或调用成功率不升；此时停止扩写接口规则，转查算法失败。
- 停止条件：预算上限（228 次 solver 生成 + 少量重试；token 上限按 16384/次 ≈ 3.7M 输出 tokens 上限），
  达到后即停；Stage 5 只读快照不动，Test 不读取。
- 隔离：历史 used validation（已标注历史使用），不外推为独立泛化。

## 8 独立研究者判断

- **最值得解决的算法问题**：选优反馈信号与真实任务能力的对齐——当前反馈（存储判题器 + 小 n
  独立父本重采）几乎不含接口能力信息且分辨率不足以区分候选；«反馈能否识别正确行为» 是根问题，
  其他（搜索结构、算子）在此之上都是空转。
- **保留**：固定 S₀ 对照、逐题 per-item cache 与哈希落盘、双判题器对照、隔离 jail 评测、单链局部
  改写作为基线。
- **可尝试删除**：facet 树/多算子/树搜索（Run F 0 晋升、成本 10,662 calls）、router 门控的复杂
  分支（与 S₀ 回归盲区耦合）。
- **若只能做一个真实实验**：上面的 GLM 显式签名指令 A/B（228 次生成）。它直接检验「生成要求→接口
  行为→判题反馈」链路，是最便宜的可判伪实验；若失败，则 stop 并转向算法失败诊断，而不是再加搜索。

## 异常与未决

- b2 fixtures 早期迭代中我自己的夹具预期多次出错（storage 格式、bool/JSON 大小写、多 case 换行
  解析等），已修正并全部以契约预期记录（0 mismatch）。
- `b3_replay` 的 d5 重放与 oracle 结果一致（差异 0）；v2 与 d5 差异全部在多 case fn-call 与
  stdout 解析容错（见 b2_fixtures.json）。
- Run F 的 select_results 无逐题记录，真实共享父本重放不做，只做合成模拟（已标注）。

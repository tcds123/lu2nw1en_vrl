# 20261216 Codex/GPT 评审回应与修订动作清单（2026-12-17 整理）

评审源：`for_review/for_review_gpt_result.zip`
→ `incoming/20261216_codex/REVIEW.md`（指纹 `4e90193fe95b` 对应 README 当时版本）
+ `audit.py` / `audit.json` / `gate_mock.py` / `gate_mock.json`。
复核方式：解压后在隔离副本中 `python3 -I audit.py` 重跑（只读脚本，已逐行检查无写/网络/子进程），
核心数字全部复现。下方逐条区分「已解决 / 部分解决 / 未解决 / 需决策」。

## 一、评审前 5 个问题（Q1–Q5）的现状判断

| 问题 | 评审判断 | 我方对照包内现状 | 状态 |
|---|---|---|---|
| Q1 能否比 S₀ 更好 | 事实级：GLM Routed +4.67pp、Flash arm1 +2.68pp；LiveMath 净增主要在特殊选项题 | README §3.3 已写这两数；但未写「普通题 60 题 10 行全跨 0」和「特殊选项题 85/177 含固定句式」 | 部分（数字对，归因未限缩） |
| Q2 谁更省 | 推断：账本范围不同，不能给确定倍数 | README §3.3.7 已注「训练/评估范围不同、calls/pp 粗估」；E 44,917 / P0-D 1,481（下限）成立 | 已解决（口径已声明） |
| Q3 是否积累可复用规则 | 推断：文件能证局部改写，重评未稳定区分早/晚技能 | README 无此结论的正面表述；§3.2.3 已写「数学线只有 facet_edit 产生被评估候选」 | 需补一句「未证可复用规则」 |
| Q4 能否跨模型迁移 | 事实：2,667 共同题号上 GLM 与 Pro 排序仍相反 | README §A/Q4 已写「不一致」 | 已解决 |
| Q5 复杂搜索有无贡献 | 推断：Run E 有 expand 晋升、Run F 关闭 expand；无证据表明树搜索必要 | README 已写「机制复杂度没换来效果」；但 Run E 的 expand 晋升（`Meta-Option Literal-Text Matching` 节）未写入 | 需补 Run E 机制事实 |

**建议论文表述（采纳）**：免训练提示优化在若干任务×模型组合上提高相对 S₀ 的通过率；与 SkillOpt 的相对表现随设置变化；现有数据不能把收益归因于树搜索、某个门控规则或通用推理能力提升。

## 二、逐条评审发现 → 我方处理

### 1. Run E 最终文本 = S₀ + 新增一节（事实，已复核）
- `archive/20261202/outputs/fullrun_livemath/run_e/best_skill_evolved.md`（2,938 字符，md5 `20d0197815`）
  截去 `## Meta-Option Literal-Text Matching` 整节并 strip 后与 `livemath_s0.md` 逐字相同（审计 `prefix_equals_s0=true`）。
- Run E 参数：`facet_tree/expand/global_inherit/paired_rescore` 全开，唯一 expand 晋升 `admitted=became_best=true`（dev +9.39pp，下界 +1.88pp，章数 5）。
- **动作**：README §3.2.5 / EXPERIMENTS §3.3.1 补「Run E 归属=分支树+expand」；删除/收窄「Run E 是单链局部 patch」的表述。⚠️ 这会修正我们「数学线只有 facet_edit 起作用」的结论边界。

### 2. Thinking V3.2 正确数去重（事实→README 数字错）
- `results/thinking_3arm/v32_s0_65q_20261215/s0_results.jsonl` 66 行 65 qid，`202512:25` 重复两次且都答对。
- 正确口径：每题末条 **14/65 = 21.54%**（stop 49/length 16，ct 1,321,066，吻合 requests 摘要）。
- **动作**：README §7 与 EXPERIMENTS §3.3.6 的 `15/65≈0.231` 改为 `14/65≈0.2154`，保留 66 行作原始记录说明。

### 3. 自动检查名称超出验证范围（事实）
- `offline_check.py` D5 允许 `unknown` 通过 → 应加断言：12 候选、晋升计数 0、最终三叶哈希、最终选择。
- G1 标签写「SkillOpt 对 S₀」但键是 `arm1_vs_skillopt|none`（p=3.33e-8 对应 arm1 2077 成功 vs SkillOpt 1956 成功；S₀ 2003 成功）。
- **动作**：G1 标签更正为「arm1 − SkillOpt」；论文只保留 SkillOpt 相对 S₀ 的**描述性** −1.70pp；补 S₀ 与 SkillOpt 直接胜负计数（未做）。

### 4. GLM 两份汇总不能互换（事实）
- 正式硬通过率表用四份 cache 重建（已复现）：SkillOpt 0.6864、Routed **0.6429**（0.6452 仅用于与 SkillOpt 共同题集）、Soft 0.5931、S₀ 0.5957；Soft−S₀ 区间上限 **+1.45pp**。
- 历史 `glm_soft_vs_routed_paired.json` 同一行 +4.09 与 425/285 不自洽（同口径应为 +5.07），补评分定义/运行 ID/输入哈希前不得引用。
- Routed 对 Soft +4.93pp（2,761 题，360 胜 224 负）——新算的第六组。
- **动作**：EXPERIMENTS §3.3.2 改写 Routed 全缓存率与 Soft 区间上限；README 不引用 `glm_soft_vs_routed_paired.json`。

### 5. APPS-Plus 缺失题敏感性与共同集率（事实）
- Pro 三臂共同 2,672 题：Evolver 0.8050 / S₀ 0.7972 / SkillOpt 0.7784 → §3.3.3 改用这三数（比 0.805/0.797/0.777 更准）。
- 两模型三臂交集 2,667：GLM Routed vs SkillOpt 1,754 vs 1,856（−3.82pp）；Pro Evolver vs SkillOpt 2,149 vs 2,079（+2.62pp）。
- 缺失界限上下界表（如 Pro Evolver−SkillOpt +0.80 至 +4.81pp）已复核；用于说明「缺失不能改变方向」。
- **动作**：README §3.3.3 共同集率改用精确值；补缺失界限口径注。

### 6. 列表输入题（stdin 为 list）是 SkillOpt 的系统性退步点（事实/推断，高价值）
- 归档 APPS-Plus seed42：train 790 / val 395 / test 2,765；test 中 2,474 字符串输入、291 列表输入（260 含 `self` 参数）。
- SkillOpt 对 S₀：GLM 字符串 +11.58pp / 列表 **−14.43pp**（4 救回/46 回退）；Pro 字符串 −1.00 / 列表 **−8.62pp**（12/37）。
- 290 道列表题中，GLM/Pro 的 SkillOpt 回退里 39/33 题错误摘要含 `NameError: name 'Solution'`；同题 GLM Routed、Pro Evolver 净增 5、7 题。
- 假说：GLM 最优文本第 19 行「从示例推断 stdin、弱化脚手架」与 D5 判题对 list 输入实例化 `Solution` 冲突。**必须补夹具验证才可写进论文**。
- **动作**：新增「接口退化」小节；预注册小实验（57 列表 + 57 字符串，只改一条「优先遵循显式函数签名」，228 次单样本），不把报错次数当可挽回分数。

### 7. Run F 为什么正下界没晋升（事实）
- 两批配对：第一批写 gate_trace（7ee6 +5.63pp 下界 +0.47pp），第二批（leaf 重采样）才是叶竞争证据。第一批正、第二批未知 → 不能用「已满足叶晋升数值条件」。
- `gate_mock.py` 五种场景 + 四种开关组合均通过（隔离副本），可证逻辑而非补造历史。
- **动作**：案例 2 改口为「初评与晋升证据分属不同采样、第二批未保存、拒绝原因未知」；预注册「每候选两批都落盘：抽样批号、参考哈希、题号、有效对数、均值、区间、叶/全局决策」。

### 8. H-sel：剔除训练题后的候选表现（事实）
- 12 个候选验证集 53 题差值**全部区间含 0**；两个在 71 题上正增益（e736223195 +3.29、2aeb81b1c4 +2.35）在 53 题验证上转负；7ee6 仍 +5.03pp [−0.63,+11.32]。
- `run_f.py:170` 入口没透传两个切分开关；底层有切分但默认重叠 71 题；全开时重叠 23 题（覆盖前一步）。→ 应断言诊断/选择/测试三份 ID 两两互斥。
- **动作**：补「select71 验证集敏感性」段；`run_f.py` 修透传 + 断言。

### 9. Run E v3 的 47 条已评 = 43 facet_edit + 4 expand + 2 overlay（事实→我们数错）
- README 写「47 个均为 facet_edit」「仅有该算子得到评估」→ 改。
- Run F 关闭 crossover/overlay/expand/strengthen，故不能用 Run F 证明这些算子无效。
- **动作**：修订 §3.2.3 那句；§3.2.4 补「Run F 无法证明算子无效」限定。

### 10. H-meta：特殊选项（「其他选项之一正确，但可以证明更强结果」固定句式）（事实，最高影响）
- 177 题里 85 题正确选项含该句式，错误选项 0 次；train/val/test = 12/27/46（README §3.9 的 43 应改 **46**）。
- 10 行 L2 的 **普通题 60 题（180 次采样）差值 95% 区间全含 0**；特殊题净增 12–28/138。
- 特殊题增益 − 普通题增益：Run E +19.78pp [9.28,30.99]，P0-D +23.07pp [10.70,35.53]（未校正多重检验）。
- 诊断：共享 S₀ 在特殊题 10/138、普通题 98/180；若「命中固定句式直接选该项」回放 = (138+98)/318 = **74.21%** vs 缓存 33.96% ——是看题后的规则回放，不能列入正式成绩，但提示先做规则对照。
- **动作**：§3.9 全部改用 46；补普通题分层表（主表，不是脚注）；预注册语义等价改写 + 含同类措辞错误选项的盲测。

### 11. 共享基线同题直接比较（事实）
- k1 块可还原为 0/1（17 题的 S₀ 是非整数通过率）→「两侧各采一次」与缓存不符，应写「k1 = 候选单次 vs 共享 S₀ 三次均值」。
- LEAF2−G1：k1 0.00 [−7.55,+7.55]，k3 −2.83 [−6.92,+1.57]；G4−G3：k1 −0.94，k3 +0.31；LEAF2−G4：k1 +4.72，k3 0.00。
- **动作**：案例 4 改为「各自基线下 G4 增益点估计较小，直接复评未稳定重现退化」；§3.3.5 补直接比较表。

### 12. SkillOpt P0-D 的文件身份与实际更新方式（事实）
- 文件 MD5 `785ad8170f2a` → strip 后内容 md5 `94031ea359d1`（评测入口 `eval_skillopt_baseline.py:49` 读后 strip；哈希截前 10 位=`94031ea359` 与 L2 结果一致）→ **撤回「无法复现哈希」**。
- 更新方式：P0-D 归原生 SkillOpt `train.py`（patch 模式）；GLM/Pro/Flash 的 SkillOpt 配置 `skill_update_mode` 也写 patch（Flash 那份是包内所附资源，不能仅靠它绑定全量评测）。→ 我把「项目内同风格优化器」与「官方 SkillOpt」混写了。
- **动作**：README §五、§六 撤「不可复现」；把「官方 SkillOpt、项目内 tf_skill_optimizer_math.py、APPS-Plus 正式 v1」分开描述；每条主表配真实入口、训练配置、最终文本、评测输入哈希。

### 13. 预算账本范围（事实）
- A 15,640 / B 38,347（951 拒）/ D 39,333 / E 44,917（1,752 拒）/ P0-D 1,481（下限）。
- GLM/Pro 官方 SkillOpt 训练摘要 3,055 次 / 19.9M tokens、2,955 次 / 12.5M tokens（调用量相近、token 差 1.6×）。
- Run F 双评名义 10,224 采样 ≈ 账本 10,662 的 96%（wall 43,200s 限制，max_calls 为空）；v3 40,250 无新晋升。
- **动作**：成本表加「已预留/已发送/成功/失败/token/墙钟」列；不给确定效率倍数，只给「规划参考」。

### 14. 辅助事实（已复核，供论文脚注）
- test106 = 177 题按 1:3:6 切分的末 106；select71 = 前 71（12 训 + 53 验）；V3.2 65 题 = 12 训 + 53 验 → **开发阶段成绩，不能写独立测试**。
- Flash S₀：84/355 次对，26/71 题至少对一次，26 题截断；GLM 非 Thinking 11/65；V3.2 gate 6 题 2/6；smoke2 目标侧 1,105 次（1,026 截断），优化器侧 0。
- 数据切分：train 790 / val 395 / test 2,765；test 与 train/val 无同题号、无逐字同题面（仅排除完全重复）。

## 三、优先级（采纳评审第 5 节的四周方案）

| 优先 | 动作 | 性质 | 依赖 |
|---|---|---|---|
| P0-1 | 按上表改 README / EXPERIMENTS / RESEARCH_STATUS / MANIFEST 归属与数字（§二 1,2,3,4,9,11,12,13） | 文稿修正，0 API | 立即 |
| P0-2 | §3.9 meta 43→46；普通题分层表提为主表；Run E expand 归属 | 事实修正 | 立即 |
| P0-3 | 补 Run F 两批证据落盘、切分开关透传、断言三份 ID 两两互斥 | 代码 + 模拟 | 0 API |
| P1-1 | 列表输入接口夹具（stdin list / 类方法 / 独立函数三入口）+ 228 次单样本规则对照 | 小 API | 需批准 |
| P1-2 | 数学线最小对照：锁定 S₀，比较原文 / 短规则 / Run E 专节（106×3=954 次目标生成） | 小 API | 需批准 |
| P1-3 | 等预算训练对照（简化版 / 原版 / 原生 SkillOpt + 共享 S₀；终评 106×3≥1,272 次） | 中 API | 需批准 |
| P1-4 | 接口规则与跨模型拆成两轮做（先冻结文本，再 GLM/Pro 交叉测） | 中 API | 需批准 |

**本周不做**：再堆 expand/overlay/crossover；用 test106 调参；把 meta 规则回放写成正式成绩；用 `glm_soft_vs_routed_paired.json` 出数。

## 四、对上一版 README 的反驳要点（只写有证据的）

1. 「Run E 是单链局部 patch」→ 错，Run E 开了 facet_tree+expand 且唯一 expand 晋升了。
2. 「数学线只有 facet_edit 产生被评估候选」→ Run E v3 是 43 facet_edit + 4 expand + 2 overlay。
3. 「P0-D hash 不可复现」→ 文件 md5 与内容 md5 是两个口径，strip 后 `94031ea359d1` 可复现。
4. 「Routed 全缓存率 0.6452」→ 0.6452 只对共同 2,748 题；全缓存 2,761 题是 0.6429。
5. 「Thinking V3.2 15/65」→ 去重后 14/65。
6. 「meta 43 题」→ 46 题（85/177 题含固定句式）。

## 五、新增待办（进入 next-steps）

- [ ] README §3.9 43→46；普通题 60 题分层表提为主表；「meta 规则回放 74.21%」只作诊断脚注。
- [ ] Run E 归属与 expand 晋升写入 §3.2.5、EXPERIMENTS §3.3.1、RESEARCH_STATUS RQ5、MANIFEST。
- [ ] Thinking 14/65；GLM Matched 0.6429 / Soft 上限 +1.45；G1 标签。
- [ ] 接口退化（列表输入）小节 + 夹具实验预注册。
- [ ] Run F 两批证据落盘 + 切分开关透传 + ID 两两互斥断言。
- [ ] 「官方 SkillOpt / 项目内优化器 / APPS-Plus v1」三段分开描述。
- [ ] 共享基线 k1 口径更正；案例 4 改口。

## 六、复算入口（隔离副本，勿在源目录跑）

```bash
cd /tmp/review_gpt_20261217/for_review   # 解压副本
python3 -I incoming/20261216_codex/audit.py      # 只读，输出 audit 摘要
python3 -I incoming/20261216_codex/gate_mock.py  # 需三个源码集齐，独立副本
```

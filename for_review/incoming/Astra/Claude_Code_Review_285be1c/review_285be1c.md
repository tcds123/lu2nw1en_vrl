# SkillOpt 选优能否识别函数接口退化

[for-review-package · 285be1c](https://github.com/tcds123/lu2nw1en_vrl/tree/285be1cab67ef375591325609b35f72c047749ed/for_review)　｜　补充评审　｜　2026-12-16

本次检查覆盖 SkillOpt 两模型的选优记录、APPS-Plus 六臂测试缓存、Run F 初评和相应代码。所有结果来自保存的记录或其算术重算。未执行模型生成的代码，未调用模型，未改变仓库。下文相对路径以 for_review 为根。

## 1　21 道题在选优中几乎没有区分力

把两模型的 selection_eval_baseline/results.json 及各步 selection_eval/results.json 与 Stage 5 历史清单按 ID 连接。共 41 份表，每份有相同的 99 道题，题面相同。GLM 有 20 份候选，Pro 有 19 份。Pro 第 11 步与第 8 步的候选哈希相同，evaluate_s 为零，无独立评估表，未重复计数。

每份表有 78 题在历史 GLM 可计分集合内，另 21 题在 historical_val_excluded_ids 中。这 21 题的题面有 15 道声明 Solution 类、6 道声明独立函数。这里的“排除”只描述历史 GLM 门控。原生 SkillOpt 对这 21 题实际给出了分数。

| 模型 | 21 题基线 | 21 题历次候选 | 78 题基线 → 最优 | 取严格新高的步骤 |
|---|---:|---:|---:|---|
| GLM | 0/21 | 1/420 | 41 → 53 | 1、3、4、8、9、15 |
| Pro | 0/21 | 0/399 | 48 → 53 | 1、2、8 |

按 hard 计，两份基线和 39 份候选合计仅 1/861 通过。861 是重复评估记录数，独立题号只有 21 个。固定候选及顺序，在其余 78 题按严格超过当前最佳的规则重放，两模型历次新高与实际 accept_new_best 逐步一致。该结果只涉及选优，若从训练或反思中移除相应任务，候选本身可能发生变化。

在 15 道声明类的题上，以提取后代码中行首允许缩进、排除注释的 class Solution 声明作文本诊断。GLM 从基线的 5/15 降至最优的 0/15，Pro 从 5/15 降至 4/15。类名存在不能保证方法可调用。两模型基线和最优在这 21 题的得分都为零。

**唯一通过的记录很有辨识力。** GLM 第 11 步，题号 4003，题面给出 Solution.PredictTheWinner。得分代码读取标准输入并打印带方括号的布尔结果，没有定义 Solution。该步在 99 题上得到 49 分，与当时最佳持平，未被接受。这条记录说明，在此处获得满分并不要求保留题面上的类方法入口。没有据此推算改用函数调用后的成绩。

核心证据见 [Stage 5 清单](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/progress/stage5_appsplus_20261216/stage5_appsplus_manifest_20261216.json)、[GLM 选优基线](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/selection_eval_baseline/results.json)、[唯一通过记录所在表](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/steps/step_0011/selection_eval/results.json)、[GLM 历史](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/history.json)与 [Pro 历史](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/crossmodel_appsplus/pro/skillopt_train/history.json)。

## 2　生成要求、优化反馈与终评入口

原生 [rollout.py](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/code/skillopt_core/envs/appsplus/rollout.py#L30-L39) 对题面统一追加标准输入输出程序要求。[evaluator.py](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/code/skillopt_core/envs/appsplus/evaluator.py#L127-L141) 对输入和预期输出逐项做字符串转换，并比较程序输出。项目 [run_one](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/code/appsplus/tf_skill_optimizer_appsplus.py#L719-L748) 复用提示构造函数，再交给 [D5](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/code/appsplus/tf_skill_optimizer_appsplus.py#L511-L534)。在该实现的函数分支，类方法需要实例化 Solution，独立函数直接调用。实际分派依赖运行时序列化，原始列表类型不能替代历史路由日志。仓库还有其他评测版本，以上为代码路径核验，未取得全部历史请求的最终提示。

GLM 第 1 步接受了批量读取和 solve() 的建议。第 2 步出现了弱化题面脚手架的提案，遭拒。第 3 步的[失败分析](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/steps/step_0003/patches/minibatch_fail_001.json)将部分失败解释为标准输入格式推断错误。相关建议进入[合并补丁](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/steps/step_0003/merged_patch.json)，在第 3 步被接受，并留在[最终文本](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/best_skill.md#L19)。第 1 步在 15 题上已经只剩一份类声明，不能把整个变化归给第 3 步。[Pro 最优文本](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/crossmodel_appsplus/pro/skillopt_train/best_skill.md)也强调标准输入，但没有同样的显式脚手架规则。

因此，当前最值得验证的是优化反馈能否识别函数调用所需的行为。不能根据两模型出现相同异常就假定它们由同一文本条款引起。

## 3　六臂共同测试集的分解

按缓存外层题号求交，检查 agent_ok、内层 ID（若有）及 pass_rate，按 pass_rate ≥ 1 计算硬通过。2,667 题上原始正确数依次为 GLM S₀ 1,632、SkillOpt 1,856、Routed 1,754，Pro S₀ 2,128、SkillOpt 2,079、Evolver 2,149。

| 两个 S₀ 的状态 | 题数 | GLM SkillOpt − S₀ | Pro SkillOpt − S₀ | GLM Routed − SkillOpt | Pro Evolver − SkillOpt |
|---|---:|---:|---:|---:|---:|
| 均对 | 1,520 | −137 | −76 | −37 | +11 |
| 均错 | 427 | +91 | +110 | −22 | +1 |
| 仅 GLM 对 | 112 | −36 | +57 | +3 | +11 |
| 仅 Pro 对 | 608 | +306 | −140 | −46 | +47 |
| 合计 | 2,667 | +224 | −49 | −102 | +70 |

在最后一组，GLM 救回且 Pro 回退 56 题，GLM 救回且 Pro 保留 250 题，GLM 未救回且 Pro 回退 84 题，两者均保持原状态 218 题。56 题在六份缓存中均未出现指定 Solution 异常。按两次初始结果分层天然限制了可变化方向，不能把这种分解当作模型能力的因果解释。

按原审计输入分层的汇总，以下结果由同一层内两方法各自相对 S₀ 的净增相减得到。公开分支缺少 archive/20261202/data，故未独立重建题目类型。

| 原审计分层 | GLM Routed − SkillOpt | Pro Evolver − SkillOpt |
|---|---:|---:|
| 列表 290 题 | +47 | +32 |
| 字符串 2,377 题 | −149 | +38 |
| 合计 | −102 | +70 |

两模型在列表层的排序一致。跨模型排序变化发生在字符串层，接口问题无法单独解释总体排序。按净题数，两模型方法差距相差 172 题，其中字符串层贡献 187 题，列表层反向抵消 15 题。两模型采用各自训练的文本，这不是冻结同一文本的迁移实验。

回到六臂原始记录，不依赖题型标签，SkillOpt 相对 S₀ 由对变错且错误摘要包含 NameError: name 'Solution' 的题，GLM 有 39 道，Pro 有 33 道。其中 Routed 已答对 24 道，Evolver 已答对 29 道。这是现有方法之间的逐题对照，不能解释为修复接口可挽回的题数。

审计分层见 [audit.json](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/incoming/20261216_codex/audit.json) 的 apps_groups。GLM 的 [SkillOpt 汇总](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/crossmodel_appsplus/glm-5.2/skillopt_test/arm_skillopt_test_summary.json) 记载 n_cache 为 2,736，而同目录最终缓存有 2,752 条。本表统一使用缓存，不混用两份覆盖数。

## 4　Run F 的配对初评

[候选记录](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/results/runF_evolution_tree/formal_run/run_20261209_153855/gate_trace.jsonl)与[写日志代码](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/code/runf_lib/skill_evolver_math_f.py#L3324-L3378)表明，extra.base_pass 实际保存候选通过率 cp。[配对函数](https://github.com/tcds123/lu2nw1en_vrl/blob/285be1cab67ef375591325609b35f72c047749ed/for_review/code/runf_lib/tf_global_v2_math.py#L712-L742)返回的逐题差为候选减父本。每条覆盖 71 题，每题 3 次。四位小数的均值足够唯一还原 213 次中的正确次数。

| 候选 | 候选正确次数 | 同批父本正确次数 | 净增 |
|---|---:|---:|---:|
| e736 | 69 | 62 | +7 |
| 7ee6 | 66 | 54 | +12 |
| 9b40 | 66 | 64 | +2 |

相同父本在 12 批初评中为 53–64 次正确。7ee6 和 9b40 的候选总分相同，净增相差 10 次，在总数上完全对应父本批次差。不能据此认定二者表现相同，亦不能推断第二批晋升结果。

以逐题差大于零的题号集合计算两两 Jaccard 相似度，18 对同编辑轴平均 0.140，48 对跨轴平均 0.145。负差集合分别为 0.154、0.141。71 道题中有 53 道在不同候选中同时出现过正差和负差。每次比较都重采父本，故这些描述量混合了候选差异和采样波动。现有数据不足以判定分支是否行为同质化。

## 5　最小验证顺序

先在具有原始用例的环境中，按确认的题面契约复核 21 题，用固定的标准输入程序、类方法和独立函数夹具检查生成要求、提取与调用。对保存的 861 条回答，在隔离判题环境中保持回答不变，复核标准输入输出与契约匹配的判题分数，保留每一步原有的其余 78 题分数。按同一候选顺序重放选择。若结果改变，只能说明固定候选池对评分协议敏感。若接口保留量改变但分数仍不变，应检查方法名、参数绑定和调用后用例失败。

之后再固定判题、题号和技能，单独改变生成要求。若要估计 GLM 第 3 步规则的边际影响，固定其余文本，再做该条款有无的配对对照。历史样本用于诊断，独立确认另留新题。Run F 则先保存每批候选与父本两侧逐题分数，固定候选池比较共享父本与独立重采下的排序稳定性。


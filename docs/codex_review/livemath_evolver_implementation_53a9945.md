# LiveMath Evolver 数学线改码说明

配套补丁为 **`livemath_evolver_53a9945_p0.patch`**。基线为提交 `53a9945c2b90fb85af1bcbcad7e1a577fc048c73`。补丁包含实际函数替换和离线回归代码，可以先在独立工作树检查再应用。它只涉及 LiveMath 树搜索、相关终局报告和 AIME 共用的配对／bootstrap 接口。补丁已在干净的基线文件副本上通过应用检查，并执行 17 项离线回归。旧 E 验收脚本在隔离模型依赖后通过 50 项断言。本次未更改 GitHub 仓库，也未调用模型 API。

## 1. 改动位置

| 文件与入口 | 已写入补丁 |
|---|---|
| `livemath_comparison.py` | 新增配对聚合、直接比较证据、按参考分组的 donor 排序、最佳 Skill 原子提交。 |
| `skill_evolver_math.py`、`skill_evolver_math_e.py` 的 `_run_facet_tree` | facet 批按叶和全局分别评估，固定参考、去重，叶和全局各择一；Overlay、Crossover、Expand、Strengthen 和 E Prune 使用当前全局的直接比较。 |
| 两个树模块的 `subset_signal`、`_veto_regression` 和 donor helper | 补两路子集的置信上界及证据不足判定；保留同参考、同协议组内的 CI 排序，组间按 Archive 顺序交错取样。 |
| 两个树模块的 `main` 和算子异常分支 | 预算异常向上传播，通过 `last_committed_best.json` 写出最新 Skill；温启动优先取最近有效提交，轮次延续已完成轮次。 |
| `tf_global_v2_math.py`、`tf_global_v2_aime.py` 的 `eval_paired` | 双侧同题集分母、题 ID 规范化、支持共享且有身份的参考样本。LiveMath 搜索和终局开启严格 rollout 口径。AIME 默认仍允许部分成功题进入原评估口径，单侧整题缺失的绝对通过率已修。 |
| `eval_L2_L3_test.py`、`eval_skillopt_baseline.py` | 记录计划题数、有效题数、缺失范围及样本身份。L2 全覆盖且总体增益和下界都正时才判 `strong`。L3 标记每个分层的覆盖。 |
| E 的 `SECTION_EXPAND_PROMPT`、能力矩阵、验收脚本 | 移除选中 Meta 后的冲突禁令。能力矩阵从实际提交事件计算晋升，从独立事件记录新增模块和新轴。T04 断言更新为直接比较语义。 |

对应基线入口见 [LiveMath 晋升循环](https://github.com/tcds123/lu2nw1en_vrl/blob/53a9945c2b90fb85af1bcbcad7e1a577fc048c73/rl/train/verl1/skill_evolution/skill_evolver_math.py#L3096)、[E Expand](https://github.com/tcds123/lu2nw1en_vrl/blob/53a9945c2b90fb85af1bcbcad7e1a577fc048c73/rl/train/verl1/skill_evolution/skill_evolver_math_e.py#L3816)、[配对汇总](https://github.com/tcds123/lu2nw1en_vrl/blob/53a9945c2b90fb85af1bcbcad7e1a577fc048c73/rl/train/verl1/skill_evolution/tf_global_v2_math.py#L635) 和 [E 最佳 Skill 输出](https://github.com/tcds123/lu2nw1en_vrl/blob/53a9945c2b90fb85af1bcbcad7e1a577fc048c73/rl/train/verl1/skill_evolution/skill_evolver_math_e.py#L4567)。

## 2. 晋升和 Archive 怎么改

一个 facet 候选组锁定两个参考：当前叶 `L` 和全局 `G`。`global_inherit` 仍用于构造生成父本，从当前叶或 Archive 采样的历史父本都可以继续生成候选。每条评估保存 candidate 和实际参考的身份、协议摘要、有效 qid 和双方样本批次 ID。只有参考文本与协议一致时，用同一条配对结果同时判断叶和全局。本批用统一参考排序，提交一次全局赢家。同一轴的叶更新与 Archive 准入仍可独立发生。

下面是补丁中 facet 路径的核心逻辑，省略了 trace 和 Archive 的写入。具体操作函数和参数以配套补丁为准。

```python
locked_best = best_skill
batch_cache = {}
local_winners, global_winners = [], []

for child in candidates:
    local = scoring.compare(child.skill, leaf.skill, "evolver_facet_leaf",
                            batch_cache=batch_cache)
    if not local.complete or local.candidate_pass < base_pass - 0.06:
        continue
    if local.improves:
        local_winners.append((child, local))

    if child.skill == locked_best:
        continue
    overall = local if leaf.skill == locked_best else scoring.compare(
        child.skill, locked_best, "evolver_facet_global", batch_cache=batch_cache)
    if overall.improves and overall.candidate_pass >= base_pass - 0.06:
        global_winners.append((child, overall))

global_winner = max(
    global_winners,
    key=lambda pair: (pair[1].delta, fingerprint(pair[0].skill)),
    default=None,
)
if global_winner is not None:
    child, report = global_winner
    best_val_delta, best_val_ci, best_skill = commit_best(
        "facet_edit", child, locked_best, report,
        batch_id=f"{t}:facet_edit:{ax}",
    )
```

这里把 `best_val_delta` 留作最近一次提交证据的展示字段。各算子以当前参考下的 `delta > 0` 和 `ci > 0` 判断普通晋升。`commit_comparison` 在写盘前校验候选和 comparator 的全文身份，避免将旧结果提交给新 incumbent。`pool_filter` 在 facet 路径继续只决定归档，在 Strengthen 保留已有前置门。`type_best_delta` 的键增补 `(target, reference_id, protocol_id)`。Donor 的 CI 保持整份 Skill 的含义。两组拿到不同参考时，CI 的数值高低不会决定哪组先入选。

`paired_rescore=True` 在同一个 facet 批共享各参考本次新测的样本，批间重测。`False` 在同一进程的冻结 probe 协议内复用已获完整采样的参考 Skill。两个模式都会直接比较目标 reference，因而属于新评估口径。`select_lcb` 的分数采用旧 `S0` 计数重建，与直接差值不兼容，树路径会打印提示并统一用 bootstrap。旧 flat 路径保留原评分入口。若一批 `C` 个候选都需要分别挑战不同的叶和全局，fresh 模式最多执行 `2C+2` 次整组单臂评估，实际次数受去重、初筛和参考复用影响。首轮实跑前据此重估预算。

## 3. 评估、缓存和 Veto

`eval_paired` 保留原五元组签名，并增加只通过关键字传入的严格口径、参考缓存及样本身份输出。候选绝对通过率来自双侧有效的共同题集；同一集合上的候选率减参考率等于 paired delta。LiveMath 主搜索和最终评估对每一道纳入统计的题要求两侧各有预定的 `k` 个有效 rollout。无覆盖或不足两题不产生用于晋升的正 CI。补丁将 L1 与终局强结论的最低覆盖设置为 **100%**，并保存缺失敏感区间：

```python
observed_sum = sum(mean(values) for values in per_item.values())
missing = n_planned - len(per_item)
lower = (observed_sum - missing) / n_planned
upper = (observed_sum + missing) / n_planned
```

当前处理保留后端已有有限重试。重试后仍有任何一条失败，该题在 strict 模式被判不完整；候选报告保留有效数、失败统计与最坏／最好边界。评分器抛错或已识别的 400、401、403、404、422 请求错误使这一比较不完整。后端吞掉细分状态时，仍可由覆盖门阻断。此版还没有新的逐错误类型退避策略、跨进程续采协议或完整 raw rollout 持久化方案。旧 `eval_on` 仍服务 flat 路径和树启动基准诊断，保留其历史失败计 0 的规则；补丁修复了该入口的数字 qid 双算。研究结果需要严格口径时，以新直接比较和新终局报告为准。

S₀ 外置缓存要求新版 manifest，额外核对完整题目、材料化输入、评分函数源码及已知运行设置。旧 manifest 会被拒绝并触发启动阶段重算。树内 incumbent cache 是进程内的专用缓存，不与该 S₀ 归档混用。外部后端的动态路由和部署版本仍需运维日志提供。

两路子集的上界由与下界相同的自助样本定义计算。Veto 模式启用、且没有预先显式跳过小组时，上界缺失或小组统计不足不能静默放行。保留原来的救援适用范围和总体门；`rescue_on_reject`、`held_out_gate` 在 LiveMath 仍明确打印为未启用。若论文希望用子集增益救援总体 CI 未过候选，先冻结允许损失、最小覆盖、检验端点和 Veto 作用范围，再另提交算法政策变更。最终 `test106` 仍只用于冻结后的确认。

## 4. 预算中止和两种恢复

每次全局晋升先原子替换 `last_committed_best.json`，其中包含轮次、算子、上一版和新版 Skill 指纹、全文及本次差值与 CI。遇到 `BudgetExceeded`，`main` 读取最后一次已提交 Skill，然后发布 `best_skill_evolved.md`。若无晋升则保留启动时的 Skill。现有日期和轮号规则下，`--resume` 可以将最近提交的 Skill 作为新的树根。日志写出 `resume_mode=warm_restart`，绝对轮号以已完成轮次为准。部分执行的轮次可能重跑。

**完整 checkpoint 的接线仍需第二个补丁。** 当前叶、动态轴、Archive 内容、血缘和样本缓存还没有作为一份搜索状态恢复。建议在 `_run_facet_tree` 轮末、写终局兼容文件之前加入一个版本化 checkpoint。第一阶段只恢复到已完成轮次，且累计保留未完成轮次已花的调用。接线示例如下，作为后续实现的伪代码。

```python
def checkpoint_state(state, budget, protocol):
    return {
        "version": 2,
        "completed_iter": state.iteration,
        "s0_id": state.s0_id,
        "protocol_id": protocol.id,
        "global_node_id": state.global_node_id,
        "root_id": state.root_id,
        "nodes_by_id": state.serialize_nodes(),
        "active_leaf_ids": state.leaf_ids,
        "archive_ids": state.archive_ids,
        "facet_state": state.facet_state,
        "module_state": state.module_state,
        "type_best": state.serialize_type_best(),
        "sample_references": state.serialize_sample_references(),
        "rng_state": state.serialize_rng_state(),
        "next_cursor": {"iter": state.iteration + 1, "operator": "facet_edit", "index": 0},
        "budget": budget.status(),
    }

def restore_round(path, expected_protocol, expected_s0):
    saved = read_and_validate_checkpoint(path)
    validate_manifest_and_budget(saved, expected_protocol, expected_s0)
    return hydrate_archive_leaves_and_cursor(saved)
```

Checkpoint 的搜索状态与 HTTP ledger 要分开校验。预算累计采用已经持久化的较新计数，并核对账本和 checkpoint 归属同一 run。若进程在一次轮次提交前被强杀，不能把新 Skill 文本和上一轮全部树状态混成一个“完整”快照。验收应在同一固定模拟序列下比较不中断运行与 checkpoint 恢复后的叶、Archive、全局、候选顺序、下一轮及调用累计。当前补丁的原子提交只保护已选择的 Skill，无法控制正在执行的远程请求，也不会修正已有账本的历史误差。

## 5. E 结果记录和回归

能力矩阵分别消费 `EVALUATED` 和 `PROMOTED`。`MODULE_ADDED` 由全局提交前后的槽集合相减得到，`FACET_ACTIVATED` 由动态增加搜索轴的实际位置写出。Prune 仍是删段评估，成功才保存组合后的节点，并记录移除事件。完整自动 merge、facet retire 和模块 registry 的持久化是单独工作。Eval 或最终冻结文件留存时用日志中的 `final_skill_hash`、`last_committed_best.json` 和评估脚本记录的输入 hash 逐项对账。当前终局报告还保留传统 MD5 展示字段，核对跨工件时应按相同算法、相同文本规范计算。

| 已执行用例 | 基线反例 | 补丁实际离线结果 |
|---|---|---|
| 两版真实树循环，连续 `50→60→64` | 第二步被旧增益阈值拒绝 | 两次合法晋升，最终 `64%` |
| 两版树 × paired 开关 × inherit 开关 | `55→66` 叶可能覆盖 `68%` 全局 | 叶更新至 `66%`，全局保留 `68%` |
| 同 facet 候选顺序互换 | 顺序较弱、较强时可连续提交 | 两种顺序各只提交 +6 pp 一次 |
| 旧 comparator 提交、donor 异参考排序 | 旧证据可以参与提交或跨参考比较 | 已拒绝错配提交；同组 CI 排序，跨组交错 |
| 身份相同 Overlay | 会调用评估 | 零评估 |
| LiveMath、AIME 单侧整题缺失 | 候选绝对率可达 200% | 返回 100%、delta 0、1 个有效项 |
| 部分传输失败 | 压低数学解题通过率 | strict 模式将该题标记不完整 |
| 真实 L2 只剩 1/106 题 | `strong`、下界 +100 pp | `incomplete`，保留计划题数、有效数和缺失范围 |
| 真实两路 Veto helper | 上界缺失静默放行 | 计算到 −10 pp 的上界并拒绝 |
| E 实际 Expand 发送内容及晋升事件 | 同时指定和禁止 Meta | Meta 指令一致，实际晋升写新增模块事件 |
| E `main` 次轮预算异常 | 最终 Skill 回退到 `S₀` | 最终文本等于首轮最近提交的 Skill |
| 题干更新、数字 ID、错误分类、共享样本 ID、能力矩阵 | 缓存键过窄、双算或误报 | 均通过离线断言 |

测试替换外部模型模块、输入或指定评估返回。17 项里包括子用例矩阵，结果可以用下面命令复现。现有 E Mock 50 项也通过，但其覆盖不同。论文历史结果未按新协议重算。完整 checkpoint 的“不间断对照实验”、两个 Crossover 分支和 Prune／Strengthen 的端到端轨迹，以及真实后端上的恢复和吞吐，仍需后续验证。

## 6. 应用和验证命令

在基线 commit 的干净工作树内执行。将 `/absolute/path/` 换成下载文件的实际目录。

```bash
git rev-parse --short HEAD
git apply --check /absolute/path/livemath_evolver_53a9945_p0.patch
git apply /absolute/path/livemath_evolver_53a9945_p0.patch
git diff --check
PYTHONWARNINGS=ignore::ResourceWarning python3 -B \
  rl/train/verl1/skill_evolution/test_livemath_revision_offline.py -v
```

离线测试需要 Python 3.10+ 和 NumPy，文件内的模型调用默认报错。实跑的启动脚本和预算不在该命令内。不要把补丁版本的新 trace 和历史 trace 混合计算晋升次数。旧能力矩阵缺明确提交事件的记录会标记 `commit_evidence=unavailable`。

**交付边界。** 先用本补丁处理已复现的比较、评估、日志和最佳状态发布问题。完整续跑、错误恢复协议及研究级状态迁移按以上接线方案继续做。是否改写 rescue 目标、增加自适应 `k`、Promising Archive 或新的探索资格，单独用配置与数据协议定义，暂不纳入这一版。

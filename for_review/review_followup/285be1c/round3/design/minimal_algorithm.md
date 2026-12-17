# 下一版：局部补丁 + 配对回归保护

**A — 必修工程，不是方法贡献。** 在训练反馈、晋升、最终评测统一路由、参数绑定、判分、截断与时限。父进程为每题登记 case id，候选单例隔离；函数 stdout 与结果通道分离；只有完整、有类型的逐用例记录全真才 hard=1。stdin 保留输出比较语义。冻结题目契约/版本/依赖哈希；参考解不通过先区分题面冲突与序列化，坏题与基础设施不可计为训练失败。候选文本不能反向决定题目路由。历史结果保留并加待复核标记，不以新 Val 数代替旧 Test。

**B — 公平实验设置，不是方法贡献。** 用同题、同采样参数、同 token 上限/预算、相同 seed 调度（API 不支持时记录）、统一且盲化的 judge；同一个父本在同一题/复核块的固定答案共享，独立复核块不复用筛选采样；比较实际调用数和 token 数；题目是配对分析单位，重复解答不是独立题目。按入口分层报告和记录 infra，固定父本、候选数、入围数、门槛与平局先保留父本。不要把冻结回复的局部重判当成新一轮优化。

**C — 唯一核心假设。** 失败诊断驱动的局部补丁在保留已有正确行为的约束下，可以用更少的无关提示改写获得更好的 *净救回*。共享父本/少量候选复核先作为评估基础；只有以后直接证实预算分配有独立贡献，才讨论第二项假设。一次观察到的答题互补不是合并机制的证据；本版无自动合并。

```text
parent = S0
for development_round in fixed_budget:
    failures, sentinels = cached_parent_failures_and_passes(parent)
    candidates = propose_at_most_two_local_edits(parent, failures)
    # 严格禁止评测参考解/预测试信息进入编辑器；父本答案按比较块共享
    screened = paired_check(parent, candidates, targeted_and_preservation_block)
    finalist = best_candidate_or_none(screened)  # 预先冻结排序及平局规则
    if finalist is not None:
        verdict = paired_check(parent, [finalist], fresh_recheck_block)
        # 不把 infra 作为候选回退，也不因覆盖缩水自动晋升
        if adequate_coverage(verdict) and positive_net(verdict) and regressions_within_cap(verdict):
            parent = finalist
return parent
```

对照的最小识别结构：同预算 `local+guard / unconstrained+guard / local+同额复核但不使用回归 guard`，加共享 S0 不进化基线；第四个 `unconstrained+无 guard` 仅在需要判交互时扩展。必须报告 net/rescue/regress，不以「有效调用率」或「出现正点估计」替代。只做一次最终复核不声称无偏泛化。

停止开发：多算子拓扑/候选 crossover、自动 patch 合并、加权全扫描、更多合成模拟、只凭失败率的候选拆分再采。保留：原始 S0、受控全量重写作为生成对照、历史单分数晋升作为选择消融；原生 stdin / D5 / v2 保留作评测回归夹具，不分配成算法 arms。若无清楚可区分且可兼容的规则，不安排候选合并实验。

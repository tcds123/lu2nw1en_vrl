# E-corrected 缺陷定位映射表 (2026-12-01)

基于审计报告 `docs/livemath_evolver_audit_53a9945.md` (§1-§8) 精确定位。
行号为当前工作树 (e-corrected branch, 基于 F0)。

## A. 评估正确性 (§3, tf_global_v2_math.py + tf_global_v2_aime.py)

| # | 缺陷 | 文件:行 | 修复方向 | 状态 |
|---|------|---------|---------|------|
| A1 | 配对通过率分子分母不一致 (200% bug) | math:663, aime:526 | 分子取与 deltas 同口径的有效配对 cand pass | ✅ 已修 |
| A2 | int/str qid 重复统计 | math:471(eval_on) vs 175(run_one) vs 764(cache key) | eval_on 收集时统一 `qid=str(...)`, 入口规范化去重 | 待修 |
| A3 | API异常计数学失败 (缓存路径) | math:210-212(run_one) + 498(eval_on 按0) | eval_on 也识别 n_error>=k 全异常题, 报告缺失/排除 | 待修 |
| A4 | 缓存缺失默认计0 | math:501,509 | 缺缓存 qid 报告缺失/补采/标记INCOMPLETE, 不静默回退0 | 待修 |
| A5 | 单题/空配对过门控 | math:738-739(bootstrap) + eval_L2_L3_test.py:62,102 | n<2 不判 strong; L2/L3 加最低覆盖门 (不改 CI 阈值) | 待修 |
| A6 | 两路 subset_signal 缺 ci_upper | skill_evolver_math.py:508-520 | subset_signal 补 ci_upper (镜像 group_signal), 缺键不回退inf | 待修 |

## B. 搜索竞争语义 (§1, §2) — 核心

| # | 缺陷 | 文件:行 | 修复方向 | 状态 |
|---|------|---------|---------|------|
| B7 | 全局晋升 if 跨参考比较 | e:3325(facet_edit),3400(xo-MP),3541(xo-2p),3665(overlay),3948(expand),2871(strengthen); 经典:3184,4883 | 全局只比较对锁定G的证据; 一批只提交一次赢家 | 待修 |
| B8 | 叶替换比较异参考 | e:3307; 经典:3166; 涌现叶复制 e:3079-3081 | 叶替换绑定批开始锁定L; 涌现叶不复制全局分数 | 待修 |
| B9 | 同批可重复提交全局 + 旧门槛拒绝连续小幅晋升 | e:3323-3332; 经典:3182-3191 | **锁定批开始时的 Skill L 和 G** (非 best_val_delta); 叶更新用对 L 的配对证据, 全局候选用对 G 的配对证据, 从合格候选提交一次全局赢家; L=G 时复用同一条证据; 预算只允许复评部分候选时先固定送审规则, 赢家=实际完成 G 比较的候选中的赢家. 锁 best_val_delta 只防同批重复提交, 不能解 50→60→64 第二步被旧 +10pp 拒绝. | 待修 |
| B10 | expand历史增量饱和跨参考 | e:3918-3929 | 仅同参考同协议比较type_best_delta; 无同参考旧证据跳过 | 待修 |
| B11 | crossover/strengthen开paired仍读S0缓存 | e:3520(xo-2p),3239(xo-MP),2841(strengthen) | paired_rescore=True时也改用eval_paired vs best_skill; Crossover/Strengthen 接同一全局竞争规则 | 待修 |

## C. E 生成/状态/事件 (§5, §6)

| # | 缺陷 | 文件:行 | 修复方向 | 状态 |
|---|------|---------|---------|------|
| C12 | BudgetExceeded后main回退S0 | e:4642-4658 | SearchState保管已提交best; 中止时发布最后已提交事务 | 待修 |
| C13 | resume只载文本丢Archive/叶/轴 | e:4465-4489 | 版本化原子checkpoint 或明确标记warm restart | 待修 |
| C14 | 能力矩阵EVALUATED误计PROMOTED | analyze_e_capability_matrix.py:72,120 | 只计gate_decision为实际提交的记录 | 待修 |
| C15 | merge_prune只删段非真merge | e:3733-3785 | 修日志/活跃/归档一致; 真merge属未实现, 不新增 | 待修 |
| C16 | Expand prompt矛盾Meta禁令 | e:2127 | 删除"Do NOT address meta"矛盾禁令 | 待修 |

## 修复优先序 (审计 §9)
1. 先锁比较协议与状态边界 (ComparisonReport + 真实入口回归)
2. 修评估正确性 (A1-A6)
3. 统一树竞争和唯一提交 (B7-B11) — 核心
4. 修中止及 checkpoint (C12-C13)
5. 修 E 接口问题 (C14-C16)
6. 暂缓新机制

## 关键约束
- 不改变研究处理组, 只修复实现错误
- 不放宽 CI 门控, 不改搜索宽度/eval_k/数据划分
- test106 仅冻结后最终评估
- 保留题级 bootstrap, 不改正式 CI 阈值
- 保留多分支树搜索, 不改成单路径贪心

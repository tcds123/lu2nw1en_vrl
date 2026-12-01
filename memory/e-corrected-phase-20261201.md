# E-corrected 修复阶段启动 (2026-12-01)

## 阶段定位
用户指令 (2026-12-01): 基于 Codex 审计报告 `docs/livemath_evolver_audit_53a9945.md` (基线 53a9945) 修复 E 的实现错误。以 E 为基础建立独立修复版本 E-corrected, 保留所有历史代码与实验产物。

## 约束
- 暂停所有数学线 API 实验及自动启动任务
- 仅做代码修复、离线审计和零 API 测试
- 暂不开发自适应 k、Promising Archive、新 Rescue 策略或其他新增算法机制
- 不改变研究处理组, 只修复实现错误
- 不放宽 CI 门控, 不改搜索宽度/eval_k/数据划分
- test106 仅用于冻结后最终评估

## 七步计划
1. **冻结版本+回归测试**: 对比 53a9945, 确认问题是否仍存在, 第8节12组回归场景转自动测试, 调用真实 _run_facet_tree/eval_paired/main/L2L3 入口, 记录修改前失败结果
2. **修评估证据+评估系统**: 统一 ComparisonReport, 修复7个评估缺陷 (配对分子分母/int-str qid/API异常计0/缓存缺失/题干变化命中旧缓存/单题空配对过门/subset缺CI upper)
3. **修搜索竞争语义** (核心): 叶替换用对当前leaf证据, 全局晋升用对锁定G证据, 不要求超过上次晋升增益, 一个facet候选组只提交一个全局赢家, Archive/leaf/global独立决策, 保留多分支树搜索
4. **修E生成/状态/事件日志**: 删Expand矛盾Meta禁令, 修BudgetExceeded回退, checkpoint批边界保存完整状态, warm restart明确命名, 能力矩阵EVALUATED误计PROMOTED
5. **冻结算法政策**: pool_filter保留, 修Veto上界, rescue_on_reject/expand_budget标记实际状态, 不新增绕过整体CI救援
6. **历史影响核查**: B iter6 TLP局部证据/B-D-E错误拒绝或错误晋升/E hash链/A/A匹配/复评影响/SkillOpt影响
7. **最终验收**: 修复清单+commit diff+证据契约+回归前后结果+历史影响报告+待决策项

## 审计报告核心发现 (9节)
- **§1 分数依赖**: 修一个最终 if 会留下叶替换/donor选择/扩段饱和/组合救援floor/历史值跨续跑问题。val_delta/val_ci/best_val_delta/type_best_delta 的全部消费者都要检查
- **§2 comparator/提交**: crossover/strengthen 即使开paired仍读S0缓存; facet批可重复提交全局; 无候选全文hash统一去重
- **§3 配对/缓存/小样本**: 单侧整题失败 mean_pass=2.0; int/str qid双算; n=1正题得正"CI"; L2/L3无最低覆盖门
- **§4 门控开关**: rescue_on_reject死标志(已确认Issue#27); veto两路subset缺ci_upper; held_out_gate LiveMath未接
- **§5 E自主发现**: Expand prompt含矛盾Meta禁令; merge_prune只是删段非真merge; all-covered-no-gap≠合并淘汰; 涌现新叶复制全局分数无独立证据
- **§6 checkpoint/预算**: BudgetExceeded后main回退到S0丢已提交best; resume只载文本丢Archive/叶/轴/血缘; 轮次t重复[1,1]
- **§8 回归基线**: 连续50→60→64两版留60; 局部66错误替换全局68; 同批+4后+6两次提交; 200%通过率; L2 n=1仍判strong(+100pp)
- **§9 修复顺序**: 先锁比较协议→修评估正确性→统一竞争唯一提交→修中止checkpoint→修E接口→暂缓新机制

## E-corrected 基础
- 当前 branch: f0-candidate-validity-gate (E + F0 Gate, commit 85d13c6)
- F0 Candidate Validity Gate 已实现 (审计§8 "no-op"回归: 两版调用了评估器, 需修为不进优化评分)
- E-corrected 应在 F0 基础上继续修 (F0 是审计确认的有效修复的一部分)

## 已完成
- [x] 阅读审计报告全文 (168行, 9节)
- [x] 保存八候选复评快照 (8/8 完成: 0 PROMOTE/3 POTENTIAL/5 UNCONFIRMED, 收缩66%)
- [x] 停止 /loop 和 monitor
- [x] 创建 e-corrected branch (基于 F0)
- [x] 对比 53a9945: 仅 skill_evolver_math_e.py 改 (F0); tf_global_v2_math.py/gate_trace.py/eval_L2_L3_test.py 未改 → 审计缺陷全按原样存在
- [x] Step 1 回归测试框架: test_e_corrected_regression.py (14场景, 14 passed/0 failed/1 skipped)
- [x] **Step 2+4 部分修复 (5/16 缺陷)**: A1, A2, A5, A6, C16 — 已验证 (回归14/0/1 + bc18/0 + F0 8/0)
- [x] Codex 补丁 vs E-corrected 对比文档 (docs/codex_vs_ecorrected_comparison_20261201.md)
- [x] **推送到 GitHub**: e-corrected 分支 (origin/e-corrected, commit 687bbae)

## 已推送 commit (origin/e-corrected)
- 85d13c6 feat(F0): Candidate Validity Gate
- 32ca8bf fix(A1): 配对通过率分子分母同口径 + 回归基线
- d66ee2a fix(A2/A5/A6/C16): qid规范化+小样本覆盖门+subset ci_upper+Expand矛盾禁令
- 8998632 fix(A5): 终局两入口控制台+JSON共用verdict + 向上取整
- eece58e test(Step3): B7-B9 行为回归 (helper, 27/0/1)

## B7-B11 实现暂停 (2026-12-01, 用户指示)
简化修复 (paired `>0` / L≠G 永久排除) 存在算法语义偏差, 用户暂停实现.
工作树有未提交的 B7-B11 尝试 diff (保留, 不 reset).
**已独立归档**: docs/codex_review/b7_b11_paused_attempt_20261201.patch (339行, 不继承进正式修复).
设计冻结文档: `docs/b7_b11_design_freeze_20261201.md`
- **方案 A 已确认** (用户 2026-12-01): 完整 L/G 双重比较, 所有候选保留双路竞争, L==G 复用, 不引入送审
- P/L/G/S0 四身份: inherit+pop_mutation 时三者全不同; 评估 reference ≠ 生成父本 P
- comparator 矩阵 (7算子全覆盖): facet_edit(G if inherit else L)/overlay(G)/expand(G)/crossover+S0/strengthen+S0/**E Prune(G)**
- leaf.val_delta 口径不全清零: 初始 base_delta(vs S0) / 涌现 best_val_delta(vs G) / resume prior log
- ComparisonReport 设计: 评估分数绑定 actual_reference_hash
- 证据兼容条件 7 项: reference/protocol/probe/qids/batch/score_kind/status
- 叶竞争适用性: 仅 facet_edit 需双证据, 其余 5 算子只需 vs-G (无叶概念)
- 14 处消费者全部有处理方案 (donor/archive/sample 已核查)
- 真实入口测试 T1-T10 待完成 (需 mock llm + 完整 args + Codex fixture)
- 7 项待确认问题完整决策格式 (§11): Q1双评估触发/Q2 non-paired S0/Q3 inherit叶定义/Q4 leaf.val_delta/Q5涌现新叶L证据/Q6 rescue floor/Q7 Codex fixture
Issue 记录: `docs/phase2_issues.md` (2026-12-01 条目)

## Step 1 回归基线结果 (修改前, 确认审计缺陷存在)
- **场景2 (A1 配对分子分母)**: ❌ 确认 mean_pass=2.0000 (200% bug 复现) — eval_paired L663 分子 sum(cand_res.values()) / 分母 len(deltas) 不一致
- **场景3 (A5 小样本)**: 确认 bootstrap_ci_lower n=1 → 返回单一值 (+0.5/+1.0), 无 INCOMPLETE 标记 → L2 n=1 判 strong
- **场景5 (B7 全局晋升if)**: 确认 `val_delta > best_val_delta` 出现 1 次 (L3325)
- **场景6 (C12 Expand矛盾禁令)**: 确认 SECTION_EXPAND_PROMPT L2127 含 "Do NOT address meta"
- **场景4 (no-op)**: ✅ F0 已修 (candidate_validity_gate 工作)
- 待补: 场景1完整树验证 (需 mock llm + main args), 场景7-12 (预算中止/checkpoint/EVALUATED误计等)

## 缺陷定位 (待 agent 返回完整映射)
- A1 配对分子分母: tf_global_v2_math.py:663 (mean_pass 分子=cand_res.values(), 分母=len(deltas))
- A5 小样本: tf_global_v2_math.py:729 (bootstrap_ci_lower, n<2 无门控)
- B7 全局晋升if: skill_evolver_math_e.py:3325
- C12 Expand矛盾禁令: skill_evolver_math_e.py:2127
- C12 确认: SECTION_EXPAND_PROMPT = "Do NOT address meta-options... already owned by another section"

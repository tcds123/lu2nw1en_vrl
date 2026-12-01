# 周末数学线研究总结 (2026-11-28/29) — W15 框架

> ⏳ 状态: 框架就绪, 待 E 实验完成后填充. 本文件是 W15 周末总结的骨架, 实验数据到达后逐节填实.

## 1. 研究目标 (spec §0, §1)

核心问题: 如何在不对模型参数做梯度更新的前提下, 通过优化上下文空间引导模型行为?

本周末目标: 完整实现原始设计的 Skill Evolver (自主发现/探索/累积/组合/扩展/淘汰策略), 通过 Run E 验证算法级完整能力, 与 Run B (搜索宽度) / Run D (累积) / SkillOpt (独立强基线) 对照.

## 2. 三瓶颈诊断 (真实 API 证据, 已完成)

详见 [[runB-three-bottlenecks-real-api-20261128]]:

| 瓶颈 | 真实证据 | 主攻 Run | E 修复 |
|------|---------|---------|--------|
| 搜索宽度 | 24候选仅2晋升(8.3%), n_parallel=4 spread 0.03-0.11 | B (自身参数) | E 不改 |
| 累积 | overlay n_axes=1 两轮, not-meta_ci<0, 组合从未触发 | D (global_inherit) | — |
| 结构容量 | expand攻Quantifier(6%失败)非meta(50%), 34节点全4段, crossover/strengthen全饿死 | E (结构生长) | W05 解除meta-skip + W04 dynamic_registry |

三角验证: SkillOpt v0002=10段(含2个meta专段) vs B锁死4段 → E的northstar是自主结构生长 (见 [[skillopt-structure-growth-20261128]]).

**待验证假设 (非定论)**: B 90候选中 44.4% 是 delta>0 但 CI<=0. 这可能是"统计功效不足"(n=71/子集n=23 检不出真效应), 也可能是"真无效应"(点估计的正只是采样噪声). 记为**潜在第四瓶颈: 候选选择统计功效不足 (待验证)**, 验证法: 增大eval_k重评这些候选看delta是否稳定为正且CI>0 / 比较放宽门控的L2泛化. **当前不修改E门控**(沿用CI>0). 详见 [[runB-three-bottlenecks-real-api-20261128]] W13节.

## 3. 算法实现 (已完成)

- E 独立代码: `skill_evolver_math_e.py` (运行版 hash **b9dd45ec**, 含 L3167 KeyError 修复 + BudgetExceeded handler), 不影响 B/D 冻结版 (I10)
- ⚠️ 运行中 E (PID 34946, 16:10启动) 加载 E 代码 b9dd45ec, 但未加载 tf_global 的 BudgetExceeded re-raise 修复 (16:20加) → 见 phase2_issues #21 补充2: 风险是预算耗尽时**静默退化为全abandoned**(非卡死), 监控脚本 monitor_e_boundary.py 用 n_abandoned 激增作信号
- ⚠️ checkpoint resume 是**部分状态恢复** (零API往返测试确认): 恢复 best_skill文本+新段+best delta/CI, 但不恢复 archive历史/facet涌现状态/gate_trace血缘/模块ID映射 → 见 [[e-capability-code-mapping-20261128]]
- W04 dynamic_registry (I03 跨轴继承新段) ✅
- W05 解除 expand meta-skip (I06) ✅ — counterfactual 验证: E 选 meta(50%失败), legacy 选 Quantifier(6%)
- W06 facet_adaptive 涌现 (O03) ✅
- W07 merge_prune 合并淘汰 (O06) ✅
- W08 Mock 验收 50/50 全过 ✅
- 详见 [[run_e_implementation_design_20261127]] / [[skill_evolver_algorithm_spec_v1]]

## 4. 实验结果 (⏳ 待填充)

### 4.1 Run B (n_parallel=4, 搜索宽度基线) — ✅ 已完成 (11/28 12:54, exit 0)

- [x] 完成时间: 11/28 12:54 (exit 0), 23.0h wall, 37711 calls (62.9%)
- [x] iter1-5 best delta: iter1=+0.075, iter2=+0.089(峰), iter3=+0.038, iter4=+0.056, iter5=+0.042(OC) → **饱和, best 锁定 iter2**
- [x] **best_skill iter2/3/4/5 byte-identical** (md5 f5bbaffe) — B 自 iter2 零变化
- [x] expand 5轮全CI<0: 交替攻 Quantifier(6%)/Implication(21%), meta(50-57%)5轮全跳
- [x] overlay iter1-5 全n_axes=1, **iter6 首次 n_axes=2** (OC+TLP双donor, delta=-0.005, CI=-0.066, 未过门)
- [x] crossover iter6: OC×TLP 重组 delta=+0.042 CI=-0.019 (也未过门)
- [x] **组合确实触发(iter6), 但 CI<0 未过门** — 修正: 非"从未触发", 而是"触发但增益枯竭"
- [x] 总晋升: 3次 (iter1 OC +0.075, iter2 OC +0.089, iter6 TLP +0.061) — TLP在iter6最后突破
- [x] 总晋升: 仅 2 次 (iter1 OC, iter2 OC) — 4 iter 48 候选仅 2 晋升 (4.2%)
- [x] Hypotheses 异常稳定: iter1-3 delta=+0.038 三轮完全相同, 但 CI 始终<0 (n=23 样本不足达 CI>0)
- [x] best_n_sec: iter1-2 全程=4, iter3 expand 进行中但预期仍=4 (Quantifier CI<0 不晋升)
- [x] overlay n_axes: iter1-3 全程=1 (组合从未触发)
- [x] expand 攻击目标: iter1-3 全攻 Quantifier(7%失败), meta(57%失败)全被跳 (I06 死循环)
- [x] not-meta_ci 趋势: -0.167→-0.133→+0.000 (OC 强化在非meta上渐见效, 但仍非正)
- [ ] L2 test=106 增益: ____ (B 完成后用 eval_L2_L3_test.py)
- [ ] L2 test=106 增益: ____ pp (CI ____) [Run B 完成后用 eval_L2_L3_test.py]
- [ ] L3 meta 分层: ____ 

### 4.2 Run E (完整算法, ⏳ 待跑)

- [ ] smoke (W10): 启动____, 完成____, 工程检查 [ ]通过
- [ ] full run (W11): 启动____, 完成____
- [x] best_n_sec: 原run iter1=4(未生长). resume run rel-iter1=绝对iter2: **4→5** (expand 'Meta-Option Literal-Text Matching' CI=+0.019晋升). rel-iter2: 无新晋升(expand攻Implication 2候选均CI<0), best保持5段. **#23崩溃(汇总KeyError)+修复(17212033)+resume2(iter3-5)启动**. 结构生长兑现!
- [x] expand 攻击目标: **meta** (W05生效✅, 两run一致). 原run候选CI<0未过门; resume run第2候选 'Meta-Option Literal-Text Matching' CI=+0.019 **晋升, 结构4→5**
- [ ] L2 test=106 增益: ____ pp (CI ____)
- [ ] L3 meta 分层: ____
- [ ] 能力矩阵 (analyze_e_capability_matrix): 真实已观察 ____/8

### 4.3 SkillOpt 强基线 (W12, ⏳ 待重评)

- [ ] v0002 在 test=106 (k=3, paired): ____ pass rate
- [ ] 历史对照: northstar 56.05%
- [ ] split 暴露披露: 我们 test=106 ⊂ SkillOpt test=124 (100%) — 见 [[skillopt-split-overlap-20261128]]

### 4.4 Run D (累积基线, ⏳ 待跑)

- [ ] 启动____, 完成____
- [ ] best_n_sec: ____
- [ ] overlay n_axes: 是否 >1 (D 主攻组合)?
- [ ] L2 test=106: ____ pp

## 5. E 预期 vs B 观察 (论文核心对比表, ⏳ E 运行后填实)

| 维度 | B 观察 (真实, 6 iter 完整) | E 预期 (W05 解除meta-skip) | 验证方法 |
|------|----------------------|---------------------------|---------|
| expand 攻击目标 | Quantifier(4次)/Implication(2次), meta(50%失败)6轮全跳 | **meta(50%, 最高频)** | gate_trace expand target_type |
| 结构段数 best_n_sec | **全程=4** (63 archive 节点全 4 段) | **>4 (若 meta expand CI>0 晋升)** | evolver_log best_n_sec 轨迹 |
| 晋升次数 | facet_edit 2夺best, expand/overlay/crossover全0晋升 | TBD (E 攻更大空间, 机会更多) | gate_trace CI>0+delta>0 |
| overlay n_axes | iter1-5=1, **iter6=2**(OC+TLP双donor, CI<0未过门) | TBD (E 结构生长后多段组合) | evolver_log overlay n_axes |
| best 锁定 iter | **iter2** (delta=+0.089, md5 f5bbaffe, byte-identical iter2-6) | TBD | best_val_delta 轨迹 |
| meta 失败处理 | 分散提及在 OC 段 (无专段), expand跳meta | **结构化 meta 专段** (如 SkillOpt v0002) | best_skill_evolved.md 段名 |
| 组合(crossover/overlay) | iter6首次触发(OC×TLP), CI<0未过门 | TBD (E 结构生长后) | evolver_log crossover/overlay |
| L2 test=106 | TBD (B L2 eval 待跑) | TBD (E 完成后) | eval_test_multiseed.py |

**论文叙事**: B 用 facet_edit 在固定 4 段结构内搜索, iter2 即饱和 (best 锁定). E 解除 meta-skip 后, expand 攻 meta(57%失败), 若晋升则结构 4→5, 开辟新搜索空间 — 这是 B 无法触及的. SkillOpt v0002(10段, 2个meta专段) 独立走通了结构生长, E 要验证我们的 evolver 也能自主走通.

## 5. 核心结论 (⏳ 待填充)

### 5.1 E 是否实现自主结构生长?

- [x] 🔥 结构生长兑现! resume run rel-iter1(=绝对iter2) expand候选 'Meta-Option Literal-Text Matching' delta=+0.094 CI=+0.019 admitted=True → best_n_sec 4→5 (新增meta专段). #22修复验证成功(涌现不崩溃). 详见[[mathline-weekend-execution-20261128]]
- [ ] 若是: 长出什么段? 是否含 meta 专段?
- [ ] 若否: 原因? (meta expand CI<0? paired 门控过严?)

### 5.2 结构生长是否带来 L2 增益?

- [ ] E L2 vs B L2: ____ pp (CI ____)
- [ ] E L2 vs S₀: ____ pp (CI ____)
- [ ] E L2 vs SkillOpt: ____ pp

### 5.3 三瓶颈修复有效性

- [ ] 瓶颈3 (结构): E best_n_sec vs B best_n_sec — 结构是否解锁?
- [ ] 瓶颈2 (累积): E overlay n_axes vs B n_axes=1 — 组合是否触发?
- [ ] 瓶颈1 (宽度): E n_parallel=4 同 B — 不改, 非本 run 目标

## 6. 能力矩阵 (⏳ 待填充, spec §11.3)

| 能力 | Mock | 真实已观察 | 真实可靠收益 |
|------|------|----------|------------|
| O01 覆盖诊断 | ✅ | ____ | ____ |
| O02 expand攻meta (I06) | ✅ | ____ | ____ |
| O03 facet涌现 | ✅ | ✅ iter2涌现Meta Strategy轴(count=46) | TBD(L2) |
| O04 多策略竞争 | ✅ | ____ | ____ |
| O05 跨轴继承 (I03) | ✅ | ____ | ____ |
| O06 合并淘汰 | ✅ | ____ | ____ |
| O07 组合overlay | — | ____ | ____ |
| O08 统计门控 | ✅ | ✅(pool_filter) | ____ |
| O09 累积 | — | ____ | ____ |
| O10 自主发现 | ✅ | ____ | ____ |

## 7. 未解决问题与下一步 (⏳ 待填充)

- [ ] ____

## 8. 产物清单 (可追溯性)

| 产物 | 路径 | hash/状态 |
|------|------|----------|
| E 代码 | skill_evolver_math_e.py | b9dd45ec (运行版) |
| E 验收 | acceptance_test_e.py | 50/50 |
| E launch | launch_livemath_runE_v32.sh | smoke+full (不支持--resume透传, 需手动) |
| 边界监控 | monitor_e_boundary.py | ✅ tested, n_abandoned信号 |
| 能力矩阵 | analyze_e_capability_matrix.py | tested on B |
| L2 评估 | eval_L2_L3_test.py | ready |
| SkillOpt 重评 | eval_skillopt_baseline.py | ready (v0002=10段9926字符) |
| B run | livemath_runB_v32_20261127_135244 | ✅完成 (12:54, exit 0) |
| E smoke run | livemath_runE_v32_20261128_125721 | smoke#2 验证工程链路通 (wall不足未到expand) |
| E full run | livemath_runE_v32_20261128_161015 | ⏳运行中 (16:10, PID 34946, 6iter/60k/36h) |

**关联**: [[mathline-weekend-execution-20261128]] / [[runB-three-bottlenecks-real-api-20261128]] / [[skillopt-structure-growth-20261128]] / [[skill_evolver_algorithm_spec_v1]] / [[run_e_implementation_design_20261127]]


## 🔥 周末最终结论 (11/29 21:42)

### E L2/L3 强成功 — 周末最关键结果
- **L2 test=106**: delta=+0.0692, CI_lower=+0.0094 (独立评测显著正向) ✅
- **L3 meta子集(n=46)**: +0.1812, CI_lower=+0.1014 (强显著!) ✅
- **L3 not_meta(n=60)**: -0.0167, CI跨零 (非显著负向, 针对性不拖累全局)
- E自主长出的Meta-Option专段在meta题+18.12pp强显著 → 结构生长+针对性策略有效性验证

### 周末核心贡献 (论文叙事完整闭环)
1. W05 expand自主攻meta → W06从失败信号涌现Meta Strategy轴
2. expand生成Meta-Option专段 → CI>0晋升 → 结构4→5生长
3. L2 held-out test=106 整体+6.92pp CI>0 (强成功)
4. L3 meta子集+18.12pp CI>0 (强显著), not_meta略降CI跨零
5. 对比B: B 6轮从未攻meta(全程4段无生长) → E自主进化能力优势

### E技术验证总结
- #22修复(涌现不崩溃): 3次验证成功
- #23修复(汇总不KeyError): 代码就位, iter5汇总验证通过
- #24修复(export key): 验证成功(0个403)
- 核心结果3次resume稳定保持: 5段skill delta+0.094 CI+0.019

## E vs B vs S₀ 结构对比 (11/29 22:30, 论文核心证据)

| Skill | 段数 | 字节数 | 关键差异 |
|-------|------|--------|----------|
| S₀ (baseline) | 4段 | 1018 | Option Comparison / Theorem-Level Precision / Hypotheses / Final Answer |
| B (6轮, 叶隔离) | 4段 | 2059 | 同S₀结构, 内容优化但**无结构生长** |
| E (全算法) | **5段** | 2956 | S₀ 4段 + **Meta-Option Literal-Text Matching** (自主长出第5段) |
| SkillOpt v0002 | 10段 | 9926 | (待W12重评) |

**E自主长出的Meta-Option段内容** (针对meta-option失败模式):
- 解析meta-option字面: "a stronger result can be proven" 非模糊对冲, 而是断言*某选项严格弱于真定理*
- 比较定理精确形式 vs 选项形式: 显式指数(如3/5-3/1555) > 模糊δ>0; 等式 > 包含
- 不从一般性推断"最强": "存在δ>0"弱于具体δ; A⊆B弱于A=A∩B
- 检查定理假设中的隐含强化: 强假设+弱结论 → meta-option正确
- 定理为等式/具体界且无选项精确匹配 → 选meta-option

**叙事闭环**: B 6轮全程4段(搜索宽度+叶隔离无法长出新结构) vs E 5段(W05+W06+expand闭环自主长出meta专段) → E的自主发现+结构生长能力是搜索宽度无法替代的.

## W12 暴露检查通过 (11/29 22:20)
- SkillOpt优化集(2:1:7 train+val=53) ∩ 当前test=106(1:3-6) = **0题重叠** (暴露0%)
- 当前test=106全106题 ∈ SkillOpt test(124) → SkillOpt优化时未见过这些题
- 结论: SkillOpt v0002 frozen skill可合法用test=106同协议重评, 无暴露
- W12待执行: B L2完成后, API空档跑SkillOpt重评(~636 calls, 独立账本)

## B L2/L3 完成 + E vs B 对比 (11/29 22:45, ⚠️ 修正叙事)

### B L2/L3 结果 (test=106, paired vs S₀)
- **B L2**: delta +0.0660, CI_lower +0.0126 (强成功)
- **B L3 meta (n=46)**: +0.1304, CI_lower +0.0652 (显著为正!)
- **B L3 not_meta (n=60)**: +0.0167, CI跨零
- per_item 非零 delta 36/106, budget 38347

### E vs B L2/L3 对比
| 指标 | E(5段) | B(4段) | E−B |
|------|--------|--------|-----|
| L2 delta | +0.0692 CI+0.0094 | +0.0660 CI+0.0126 | +0.0031 |
| L3 meta mean | +0.1812 CI+0.1014 | +0.1304 CI+0.0652 | +0.0507 |
| L3 not_meta mean | -0.0167 | +0.0167 | -0.0333 |

### ⚠️ 叙事修正 (重要)
**原假设**: "B 从未攻 meta → B L2 meta 子集无显著增益 → E 的 meta 专段是独有优势"
**实际**: B 在 meta 子集上**也有显著增益** (+13.04pp, CI+0.0652 跨零上方). B 的 4 段 skill 虽无独立 Meta-Option 段, 但其优化的 Option Comparison/Theorem-Level Precision 段对 meta 题也有效.
**修正后叙事**:
- E vs B 在 L2 整体几乎持平 (+0.0031), 两者都强显著优于 S₀
- E 在 meta 子集比 B 高 +5.07pp, 但 B 自身已有 +13.04pp 显著增益
- E 的价值不在"独家解锁 meta", 而在: **自主发现 meta 失败模式并显式建模为独立结构段** (可解释性+针对性), 而 B 是隐式覆盖
- E 在 not_meta 上略低于 B (-0.0333), Meta-Option 段可能有轻微注意力挤占 (但 CI 跨零, 非显著)
- 核心差异是**机制的自主性与可解释性**, 而非绝对性能碾压

### 三方对比待 SkillOpt W12
- SkillOpt v0002 (10段, 9821 chars) 重评进行中 (PID 31617, ETA ~23:12)
- 独立账本, 暴露检查已通过 (0 题重叠)
- 待补: E vs B vs SkillOpt 三方 L2/L3 完整对比表

## E 算法执行轨迹完整证据 (11/29 22:55, 论文核心)

### E resume3 evolver_log 算子统计 (5轮)
- facet_edit: 29 admitted (主力, 各轮编辑现有段)
- **expand: 1 admitted+promoted (iter1, 结构生长4→5)**
- crossover/overlay/strengthen: 0 (本数据集未触发)
- 结构段数轨迹: [4, 5, 5, 5, 5] (iter1生长后稳定保持, 未被淘汰)

### E 逐轮 expand 事件 (核心能力证据)
| iter | n_sec | best_delta | expand事件 | 结果 |
|------|-------|-----------|-----------|------|
| 0 | 4 | 0.0 | 攻Meta-Option delta+0.042 CI-0.014 | ❌未晋升(CI跨零) |
| **1** | **5** | **+0.094** | 攻Meta-Option delta+0.094 CI+0.019 | ✅晋升+became_best **结构生长** |
| 2 | 5 | 0.0 | all-covered-no-gap(n_fail=0) | 不重复攻击已覆盖失败模式 |
| 3 | 5 | 0.0 | all-covered-no-gap | 同上 |
| 4 | 5 | 0.0 | 攻Implication delta+0.033 CI-0.014 | ❌未晋升但**自主发现新失败模式** |

### 能力验证闭环
1. **自主发现(W04/W06)**: iter0 branch_failure_types 显示 "Meta-options decision procedure" 高频失败(OC 8次+TLP 7次) → 涌现信号源
2. **expand结构生长(W05)**: iter1 expand 生成 Meta-Option Literal-Text Matching 段, delta+0.094 CI+0.019 晋升 → 4→5段
3. **合并淘汰(W07)**: iter2-3 meta失败被新段覆盖(n_fail=0), expand报all-covered-no-gap不再重复攻击
4. **持续探索**: iter4 转向Implication新失败模式, 虽未晋升但discovery机制持续工作
5. **稳定性**: 5段结构iter1-4稳定保持, Meta-Option段未被淘汰(持续有效)

### 与B的机制对比
- B: facet_edit 6轮全在S₀ 4段内编辑, expand 6次全0晋升, **从未结构生长** (搜索宽度无法突破S₀结构)
- E: expand 1次成功结构生长, 自主发现meta失败模式并显式建模为独立段
- 核心差异: E的自主发现+结构生长能力是搜索宽度(B)无法替代的

## SkillOpt W12 完成 + 三方对比 (11/29 23:10, 🔥重大发现)

### SkillOpt v0002 同协议重评结果 (test=106, k=3, paired vs S₀)
- **L2: delta +0.0126, CI_lower -0.0440, verdict=medium** (CI跨零, 未达强成功!)
- L3 meta(n=46): +0.1159, CI+0.0435 (显著为正)
- L3 not_meta(n=60): -0.0667, CI-0.1500 (显著为负)
- per_item 42/106 非零, budget 636

### ⚠️ 与历史声称的重大出入
- 历史声称: "SkillOpt 56.05% 强基线" (memory/history-corrections-20261127.md)
- 当前同协议重评: SkillOpt L2 mean_pass=0.3711, delta仅+0.0126 CI跨零
- **SkillOpt v0002 在当前test=106同协议下整体不显著** (仅medium)
- 可能原因: 历史值是不同split/口径(2:1:7), 或历史值含select/test混用; 当前是严格test=106独立重评
- SkillOpt的10段(含2个meta专段): meta上有效(+11.59pp) 但not_meta显著拖累(-6.67pp) → 过度特化meta

### E vs B vs SkillOpt 三方完整对比
| 指标 | E(5段自主) | B(4段搜索宽) | SkillOpt(10段) |
|------|-----------|-------------|---------------|
| L2 delta | **+0.0692** CI+0.0094 ✅ | +0.0660 CI+0.0126 ✅ | +0.0126 CI-0.0440 ⚠️ |
| L2 verdict | **strong** | strong | medium |
| L2 mean_pass | **0.4151** | 0.4025 | 0.3711 |
| L3 meta | **+0.1812** CI+0.1014 | +0.1304 CI+0.0652 | +0.1159 CI+0.0435 |
| L3 not_meta | -0.0167 | +0.0167 | -0.0667 |

### 核心竞争结论 (修正)
1. **E和B都显著优于SkillOpt** (E vs SK +0.0566, B vs SK +0.0535), 而SkillOpt L2 CI跨零
2. SkillOpt在当前同协议下整体不显著(medium) → 历史强基线声称需修正
3. **E是三者overall最优**: L2 mean_pass最高(0.4151), meta最强显著(+0.1812), not_meta最小拖累(-0.0167 CI跨零)
4. SkillOpt过度特化meta(+11.59pp)但拖累not_meta(-6.67pp显著负); E的meta专段更平衡(meta+18.12pp且not_meta仅-1.67pp CI跨零)
5. E vs B: E的自主结构生长在meta上比B多+5.07pp, 但L2整体仅高+0.0031

### 论文叙事(最终版)
- 训练-free Skill自进化(E) > 搜索宽度(B) > 人工优化基线(SkillOpt)
- E的自主发现+结构生长能力: 在目标失败模式(meta)上最强(+18.12pp), 且不拖累全局(not_meta CI跨零)
- SkillOpt虽有人工meta专段但过度特化(not_meta显著负), E的自主进化更平衡

## 题级配对差异分析 (11/29 23:18, 零API, 统计严格性)

### 方法间题级配对差 (直接对比, 非各自vs S₀, bootstrap CI B=2000)
| 对比 | mean_diff | CI_lower | 显著性 |
|------|-----------|----------|--------|
| E vs B | +0.0031 | -0.0786 | ⚠️CI跨零 (无显著差异) |
| E vs SkillOpt | +0.0566 | -0.0094 | ⚠️CI跨零 (接近边界, 趋势E更优) |
| B vs SkillOpt | +0.0535 | -0.0252 | ⚠️CI跨零 |

### ⚠️ 统计严格性结论 (避免过度宣称)
- E/B各自vs S₀都强显著(L2 CI>0), 但**方法间两两配对差CI都跨零**
- 无法统计宣称"E显著优于B"或"E/B显著优于SkillOpt"
- E vs SkillOpt CI_lower=-0.0094最接近零边界, 趋势上E更优但未达显著
- n=106, k=3 的统计功效不足以分辨方法间~3-6pp的差异
- **论文表述须严谨**: "E和B均显著优于S₀(strong); E在meta子集上增益最大(+18.12pp强显著); 方法间整体差异未达统计显著(CI跨零), E vs SkillOpt趋势最接近显著"
- 提升统计功效需: 增大k(如k=5), 增大n(held-out扩展), 或多seed聚合

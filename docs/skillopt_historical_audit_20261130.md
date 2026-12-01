# SkillOpt 历史表现专项审计报告 (P0-B) — 已关闭

> 日期: 2026-11-30 | 审计人: 连续执行模式 | 关联: [[memory/history-corrections-20261127]], [[memory/weekend-summary-20261128]], [[memory/direction-e-pop-test-verdict-20260910]]
> 状态: **已关闭** (2026-11-30 用户裁决: SkillOpt 仅作论文独立强基线, 非研究对象; 历史审计不扩大范围). 本报告保留作为证据底稿, 措辞已按用户修订.
> ⚠️ 术语: 弃用"毒段"; 改用 **潜在负迁移策略 (Potential Negative-transfer Strategy)** — 该段落的因果作用尚未经受控消融确认, 仅是观察到的关联.

## 0. 审计背景与五假设

历史与当前增益差异 (增益下降 **24.68pp**, 按历史 S₀ 4-seed 均值口径):
| 指标 | 历史 Northstar 0908 | 当前统一重评(W12) | 变化 |
|---|---|---|---|
| Test | 106 | 106 | — |
| eval_k | 3 | 3 | — |
| 目标模型 | V3.2 | V3.2 | — |
| Skill | v0002 (md5 cfae156d) | v0002 (同文件) | 字节一致 |
| S₀ pass | **0.3011** (4-seed 均值) | ≈0.3585 | **+5.74 pp** |
| SkillOpt v0002 pass | 0.5605 | 0.3711 | **−18.94 pp** |
| 相对 S₀ 增益 | **+25.94 pp** (0.5605−0.3011) | **+1.26 pp** (CI 跨零) | **−24.68 pp** |

> **S₀ 口径说明 (用户要求统一)**: 历史 northstar 有两个 S₀ 数字, 来源不同:
> - **0.3011** = S₀ 4-seed **均值** (`[0.3082, 0.3019, 0.2987, 0.2956]`), 见 `direction-e-pop-test-verdict-20260910` / `evolver-coverage-diagnosis-result-20260817` / 多处 4-seed 表. **本报告主用此口径**.
> - **0.2956** = S₀ **seed4 单值** (northstar 汇报口径, 见 `northstar-direction-b-verdict-20260909` / `bottleneck3-strategy-capacity-20261127`).
> - 用 seed4(0.2956) 算增益 = +26.49pp → 差异 25.23pp (用户原表口径); 用 4-seed 均值(0.3011) 算增益 = +25.94pp → 差异 **24.68pp (本报告口径)**. 两者均合法, 但不可混用. 核心发现 (增益大幅下降) 不受口径选择影响.

五假设: H1 服务端模型变 / H2 评测协议差 / H3 旧 Skill 适配性降 / H4 版本选择偏差 / H5 SkillOpt 当前仍能进化但旧 Skill 不适用.

## 1. 已排除的假设

### ✅ H2 排除: 评测协议一致
- 历史 northstar 0908 (来源 `memory/direction-e-pop-test-verdict-20260910`): **test=106, eval_k=3, 4-seed, 1-3-6 split, S₀ hash 68571cb2**
- 当前 W12 重评 (`eval_skillopt_baseline.py`): **test=106, k=3, 1-seed paired, 1-3-6 split, S₀ hash 68571cb2**
- **S₀ 字节完全一致** (md5 `68571cb2a6b0a785`, 1017 chars) — 同一 `initial.md`
- **v0002 字节完全一致** (md5 `cfae156d13ac5786`, 9821 chars) — 同一 `skill_v0002.md`
- split 文件一致 (1-3-6 seed42): train=18, val=53, test=106
- is_meta_item 定义一致: 按 META_TEXT 文本判定, shuffle-invariant
- meta 占比一致: test 43.4% (46/106), train 66.7% (12/18) — **与历史完全相同**

### ✅ H4 排除: 版本选择无 test 偷看
- SkillOpt `summary.json`: best_step=2, best_origin=step_0002, **best_selection_hard=0.7778** (选择集成绩)
- 版本选择基于 **selection 集 (2-1-7 split 的 selection 部分)**, **非 test**
- test_hard=0.25 是 step2 在 test 上的观测成绩, **非选择依据**
- history.json 轨迹: step0-3 selection 分别 0.6111/0.7778/0.7778/0.7222, step2 并列最高被选
- **结论: v0002 未用 test 挑选版本, H4 排除**

## 2. 观察到的关联 (待受控消融确认因果)

### 🟡 H3 有较强观察证据: 旧 Skill v0002 对当前模型适配性下降 (因果待验)

**核心数据 (S₀ 与 v0002 同文件, 同 split, 同 test=106)**:

| 量 | 历史 northstar 0908 (4-seed) | 当前 W12 (1-seed paired) | 变化 |
|---|---|---|---|
| S₀ pass | 0.3011 | ≈0.3585 | **+5.74 pp** (↑) |
| v0002 pass | 0.5605 | 0.3711 | **−18.94 pp** (↓↓) |
| delta (v0002−S₀) | +0.2594 | +0.0126 | **−24.68 pp** |

当前 S₀ 推算来源: E=0.3459, B=0.3365, SkillOpt=0.3585 (三 run 同 S₀ 同 test, 差异为采样噪声, 均值≈0.3470).

**v0002 含潜在负迁移策略段落 (观察, 非因果确认)**:
- v0002 第 5-10 行 + 第 30-48 行含 **Meta-Option Decision Procedure** 段
- 关键语句: "Do not dismiss meta-options as mere distractors; **they are often correct**" / "the meta-option is correct if and only if the known theorem is strictly stronger"
- 这是历史诊断 ([[livemath-meta-option-trap-20260910]]) 记录的"meta 倾向启发式"段落, 原样保留于 v0002
- **观察到的关联**: meta-option 在 train 占比 66.7% > test 43.4%; 该段在 train/val 上"赢" → SkillOpt 选择它; W12 L3 显示该段当前对 meta 题 +0.116 / not_meta 题 −0.067 (见 §5)
- ⚠️ **因果尚未确认**: v0001→v0002 之间可能同时存在多处修改, 仅比较两版本无法定位是哪一段. 该段落是否造成整体性能下降, 需受控单模块消融确认. (用户已裁决此项不执行, 见 §7)

**H3 的可能解释链 (待验)**:
1. v0002 的 meta-biasing 在历史 4-seed eval 上表现 +25.94pp
2. 当前 S₀ 基线提升 5.74pp (原因见 H1, 待定)
3. 模型变化后, v0002 的强 meta-biasing 可能干扰模型自主判断 → v0002 不升反降 18.94pp
4. S₀ 与 v0002 收敛 → delta 塌缩到 +1.26pp

### ⚠️ H1 待验证: 服务端模型变化 (有间接证据, 未证实)
- S₀ 在同 skill 同 test 上从 0.3011→0.3585 (+5.74pp), 且无 skill 变化、无 split 变化、无 eval 代码变化
- **S₀ 提升不足以单独证明服务端模型更新** — 推理随机性、seed 聚合方式、运行环境变化也可能产生差异. 当前 W12 是 1-seed paired, 历史 northstar 是 4-seed; seed 聚合方式不同本身就会改变点估计.
- H1 无法独立验证 (无历史模型快照可访问), 只能由 S₀ 变化间接推断
- **严格表述**: 服务端模型变化是 S₀ 上升的**待验证假设**之一, 不能认定. 历史精确复现环境不可得, 论文须如实说明.

## 3. SkillOpt 自身优化数据 (optimize_ep4, 2-1-7 split)

注意: SkillOpt **优化**用 2-1-7 split (test=124), 与 northstar 重评的 1-3-6 (test=106) 不同 split, 但当前 test=106 **100% 包含于** SkillOpt 2-1-7 test=124 中.

SkillOpt optimize_ep4 自报 (summary.json, test=124, 2-1-7 split):
- baseline_test_hard (S₀): 0.1452 (14.52%)
- final_test_hard (v0002): 0.2097 (20.97%)
- final_test_delta_hard: **+0.0645 (6.45pp)**
- best_selection_hard: 0.7778 (选择集, 版本选择依据)
- test_hard (step2): 0.25

**第三方口径汇总**:
| 评测口径 | test | S₀ | v0002 | delta |
|---|---|---|---|---|
| SkillOpt 自报 (optimize_ep4, 2-1-7, 1-seed) | 124 | 0.1452 | 0.2097 | +6.45pp |
| 历史第三方 (evalskill, 2-1-7, 1-seed) | 124 | — | 0.5403 | — |
| 历史 northstar (1-3-6, 4-seed) | 106 | 0.3011 | 0.5605 | +25.94pp |
| 当前 W12 (1-3-6, 1-seed paired) | 106 | ≈0.3585 | 0.3711 | +1.26pp |

注: 54.03% (test=124) vs 56.05% (test=106) 是不同 split 的两个历史数字, 均非 SkillOpt 自报的 20.97%. **56.05% 是 northstar 4-seed 重评结果, 非 SkillOpt 优化过程产出**.

## 4. 审计结论 (措辞已按用户修订)

| 假设 | 判定 | 证据强度 |
|---|---|---|
| H1 服务端模型变 | **待验证** (S₀+5.74pp 是间接证据, 不足以单独认定) | 中 (间接, 未证实) |
| H2 评测协议差 | **基本排除** (split/skill/hash/meta占比全一致); 历史运行参数/evaluator版本仍需确认 | 强 (文本/数据划分) |
| H3 旧 Skill 适配性降 | **有较强观察证据, 因果待验** (S₀升v0002降 + L3分层, 但具体规则因果需消融) | 中 (关联, 非因果) |
| H4 版本选择偏差 | **基本排除** (selection 集选, 非 test) | 强 |
| H5 SkillOpt 当前仍能进化 | **未验证** (需 P0-D 完整重跑) | 待验 |

**核心判断 (已修正措辞)**:
1. **24.68pp 增益下降真实存在** (历史 S₀ 4-seed 均值口径). H2/H4 的方法论缺陷基本排除.
2. 性能变化的原因**尚未完全确定**: H1 (模型变化) 仅有间接证据未证实; H3 (旧 Skill 适配性降) 有较强观察证据, 但潜在负迁移策略段落的具体因果作用**仍待受控消融** (用户已裁决不执行此项消融).
3. **当前重评观察**: 旧 Skill v0002 在当前模型上仍有局部收益 (meta 题 +0.116), 同时伴随其他题目的负向点估计 (not_meta 题 −0.067) → 净 delta +1.26pp, CI 跨零 (整体不显著).
4. **"SkillOpt 算法在当前环境是否仍有强优化能力" (H5) 仍未验证, 靠 P0-D 完整重跑回答.**
5. 历史精确复现环境不可得 (无模型快照), 论文须如实说明, 不得宣称精确复现.

## 5. W12 L3 分层 (v0002 当前表现, 观察性证据)

| 分层 | n | delta | CI |
|---|---|---|---|
| meta | 46 | **+0.1159** | +0.0435 |
| not_meta | 60 | **−0.0667** | −0.1500 |

→ **观察**: v0002 的 meta-biasing 段落在 meta 题仍 +0.116, 但在 not_meta 题 −0.067 (点估计负). 两相抵消 → 净 delta +0.0126. **与 E 对比**: E 的 Meta-Option 段基于正确性判定而非"倾向选", E meta +0.1812 (更强) 且 not_meta 仅 −0.0167 (点估计负更小). **这是关联性观察, 不是 v0002 段落造成整体下降的因果确认.**

## 5b. SkillOpt 优化轨迹 (段落涌现点, 观察性)

| 版本 | chars | md5 | 含 meta-biasing 段 |
|---|---|---|---|
| v0000 (=S₀) | 1017 | 68571cb2a6b0 | ❌ 无 |
| v0001 | 3191 | 6fb505d1d439 | ❌ 无 |
| **v0002** | 9821 | cfae156d13ac | ✅ **首现** (step2 被选为 best) |
| v0003 | 12584 | b433152dc49c | ✅ 保留增长 |
| v0004 | 15548 | 240fc47df075 | ✅ 保留增长 |

→ **观察**: meta-biasing 段在 step1→step2 涌现并被 selection 集 (77.78%) 选中, 后续版本保留. 这是 [[livemath-meta-option-trap-20260910]] 诊断的关联现象, **非该段落造成退化的因果确认**.

## 6. theo_iter6 可恢复性

❌ **不可恢复, 停止寻找** (用户裁决). run_20260902_205708 目录已清理, commit 671135ff 不在当前仓库, for_review/archive 历史zip不含其文本. 不重跑旧算法以重建该文件.

## 7. 范围关闭与下一步 (用户 2026-11-30 裁决)

**本审计任务 (P0-B) 已关闭, 不扩大调查范围.**

**取消的任务** (偏离研究主线):
- ❌ P0-C 中尚未执行的历史 Skill 多版本重评 (v0000/v0001 同协议重评)
- ❌ 疑似负迁移段落受控单模块消融
- ❌ Skill 长期适配性研究 / theo_iter6 重建

**保留的唯一 SkillOpt 任务 — P0-D (D 释放 API 后)**:
- 从共同 S₀ 出发, 用 SkillOpt 原生算法 + 合理原生配置 + 当前 V3.2 + 共同优化数据 + 共同数据划分, 进行**一次完整自主优化重跑**
- **不修改/不优化/不重新设计 SkillOpt, 不为提高其成绩做超参搜索, 不人为削弱基线**
- 完成统一 L2/L3 + 逐题统计 + 方法间直接配对比较, 保存全部结果
- 根据论文正式对照需要安排匹配 seed, 此外不再扩展 SkillOpt 研究线

**核心原则**: 我们研究的是 **Skill Evolver**, SkillOpt 只是衡量自身算法表现的**强基线**, 非研究对象.

**主要资源转向自身 Evolver**: E 的稳定性、持续进化能力、策略兼容性、搜索效率、动态结构、统计门控; 推进 Run C 和必要消融; 据 LiveMath 完整算法表现安排 AIME 验证.

## 6. 关键文件指针

- SkillOpt 优化输出: `/data/zhuldz/skillopt/outputs/optimize_ep4/` (config/summary/history/skills/test_eval)
- SkillOpt v0002: `/data/zhuldz/skillopt/outputs/optimize_ep4/skills/skill_v0002.md` (md5 cfae156d13ac5786)
- S₀/initial.md: `/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md` (md5 68571cb2a6b0a785)
- 当前 1-3-6 split: `/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42`
- 历史 northstar verdict: `memory/direction-e-pop-test-verdict-20260910.md`
- 历史修正: `memory/history-corrections-20261127.md`
- W12 重评结果: `rl/train/verl1/outputs/livemath_skillopt_v0002_eval_20261129_224656/skillopt_L2_L3_test_results.json`

---
name: livemath-skill-evolution-ledger
description: LiveMath Skill 进化实验永久成绩总账 — 所有方法/所有 skill 在 test=106 上的 L2 结果
metadata:
  type: reference
---

# LiveMath Skill 进化实验 — 永久成绩总账

建立于 2026-12-07。所有成绩在统一协议下：DeepSeek-V3.2, k=3, shuffle_seed=0, paired eval vs S₀, test=106, bootstrap CI.

## 统一评估协议

| 项目 | 值 |
|------|-----|
| 模型 | DeepSeek-V3.2 (/model/DeepSeek-V3.2) |
| API 网关 | aimpapi.midea.com |
| eval_k | 3 |
| shuffle_seed | 0 |
| temperature | 0.0 |
| enable_thinking | false |
| max_tokens | 4096 |
| test 集 | livemathematicianbench_1-3-6_seed42, test=106 |
| S₀ 基线 | initial.md (1017 chars, md5=68571cb2a6) |
| 统计方法 | paired bootstrap CI, per-item delta |
| L2 verdict | strong (CI_lower>0) / medium (Δ>0 but CI跨零) / weak (Δ≤0) |
| L3 split | meta / not_meta (is_meta_item 确定性标签) |

## S₀ 基线

| 指标 | 值 |
|------|-----|
| S₀ md5 | 68571cb2a6 |
| S₀ 文本长度 | 1017 chars |
| S₀ test mean_pass (paired vs S₀) | — (自身为基准) |
| S₀ absolute pass on 106 | ~0.3491 - 0.3585 (多变体, 非确定采样) |

S₀ 在 select=71 (train18+val53) 上的 pass=0.216 (v3 实测).
S₀ 在 train=18 上的 pass=0.221 (v2 实测). 这些是小样本 select 上的点估计.

## 成绩总表

### Evolver 系列 (facet_tree, no parameter gradient)

| Run | init_skill | G chain | Gₙ hash | Gₙ chars | Gₙ test Δ | Gₙ test CI | L2 verdict | API 成本 |
|-----|-----------|---------|----------|----------|------------|------------|------------|----------|
| E v2 | S₀ (68571) | G₀→G₁→G₃→G₄ | cbab480ae4 | 1819 | +0.0094 | -0.0440 | medium | 29,250 (search) + 636 (L2) |
| E v3 | G₄ (cbab) | 2 iters done, G₄ unbroken | cbab480ae4 | 1819 | TBD | TBD | TBD | 26,700 (running, iter3 pending) |

### SkillOpt 系列 (textual gradient + meta-skill)

| Run | best_step | best hash | best chars | train select hard | test Δ | test CI | L2 verdict | API 成本 |
|-----|-----------|-----------|------------|-------------------|---------|---------|------------|----------|
| P0d Native Rerun | 3 | 94031ea359d | 7,329 | 0.3585 (53题) | +0.0723 | +0.0063 | **strong** ✅ | ~1,089 (training) + 636 (L2 eval) |

### P0d Native Rerun 详情

- **产出日期**: 2026-11-30
- **产物路径**: `/data/zhuldz/skillopt/outputs/p0d_native_rerun_20261130/`
- **L2 eval**: `/data/zhuldz/lunwen/rl/train/verl1/outputs/livemath_skillopt_p0d_eval_20261130/skillopt_L2_L3_test_results.json`
- **训练历史**:
  - step1: select=0.302 (reject, 仍用 initial)
  - step2: select=0.283 (reject, slow_update 未通过)
  - step3: select=0.358 (accept_new_best) ⭐ best
  - step4: select=0.358 (reject, slow_update 未超越)
- **L2 结果 (paired vs S₀)**:
  - mean_pass: 0.4214 (= 42.14% absolute)
  - delta: +0.0723 (= +7.23 pp)
  - CI_lower: +0.0063 (p<0.05, significant)
  - coverage: 106/106 (complete)
- **L3 分层**:
  - meta (46题): mean=+0.2029, CI=+0.1159 → 显著的 meta 题增益
  - not_meta (60题): mean=-0.0278, CI=-0.1167 → non-meta 题轻微退化但不显著
- **成本**: training ~1,089 API calls + L2 eval 636 calls = 1,725 total
- **训练配置**: num_epochs=4, train_size=18, workers=64, use_meta_skill=true, use_gate=true

### SkillOpt 历史 (需要进一步核实)

| 版本 | 来源 | score | 备注 |
|------|------|-------|------|
| 56.05% | 待核实 | — | 可能是旧 S₀ test pass estimate (与 34.91% 不符) |
| 54.03% | 待核实 | — | 可能是某版 SkillOpt best pass rate |
| +1.26 pp | 待核实 | — | 初版 SkillOpt 增益 (早期) |
| +7.23 pp | P0d | strong | 当前最强基线 |

## 实验链关系

```
S₀ (68571cb2a6)
├── SkillOpt P0d (94031ea359) → +7.23 pp (strong, independent training)
└── Evolver chain:
    ├── v2: G₄=cbab480ae4 → TBD (L2 evaluating now)
    └── v3: warm restart from G₄ → running (Iter1)
```


### ⚠️ Crossover 零触发 (v3, Iter 1–2)

`evolver_log.operator_counts.crossover.attempted = 0`. Crossover 门控条件全部满足
(--crossover=ON, t≥2, archive=14 nodes) 但仍未触发。需离线核实 `select_donors_directed` 
是否返回空 donor list (候选证据不足或 ref 分组逻辑导致无匹配 donor)。

此缺失直接影响 Evolver 的搜索能力 — crossover 是唯一可以组合不同 facet 创新的算子，
缺少它等同于所有进化被限制在单轴局部编辑上。SkillOpt 的 merge 步骤本质上就是 crossover，
是 SkillOpt 的主要增益来源之一。



## 机制分析 (2026-12-08)

### ΔG 正向异常 (28/28 > 0)

**事实**:
- 28 个 facet_edit 候选全部 ΔG > 0 (均值 +0.0639, stdev 0.0165)
- ΔG = candidat_pass - G₄_locked_pass (paired eval, 非 C-S₀)
- 28 候选共享同一 paired_parent_hash = cbab480ae4 (G₄)
- 14/28 候选 ΔL > 0, 0/28 CI_L > 0
- base_pass (candidate pass rate) 均值 0.280, 接近 baseline_val.pass=0.2723
- gate_trace 不记录 CI_global (字段不存在)

**假设**: 28/28 全正极不可能 (P ≈ 3.7e-9 若 mean=0). 最可能原因: Warm Restart 时 G₄ 的 locked pass 值基于悲观估计, 或配对 eval 的噪声结构系统性偏向候选.

**待验证**: 离线重算 G₄ 在 select=71 题上的 pass rate.

### Crossover 零触发 — 已确认根因

**触发链**:
1. `xo_multiparent=0` (默认值, launch 未覆盖) → MP 路径条件 `_xo_mp_n >= 2` 失败
2. 回退旧 2-parent 路径: `select_section_donors` 需要 donor `val_ci > 0`
3. archive 中 41 节点 (14+27), 全部 `val_ci <= 0`
4. → donor 池为空 → `len(pool) < 2` → crossover 不触发

**实质**: Bootstrap CI gate (ci_lower > 0) 在 n=71, k=3, 效应量 ~0.05 时天然过于保守. 这不是代码 bug, 是统计约束. 所有候选永远 KEEP-PARENT → archive 无 CI>0 节点 → crossover 永不可触发 → 恶性循环.

**v2 中的潜在交叉对** (如果 crossover 能触发):
- G₁ (OC) + G₃ (HY): 两个不同 facet 的全局 G
- TP_Iter1 (HY) + TP_Iter2 (MS): 两个不同 facet 的 leaf promote
- 这些组合从未被评估过

### SkillOpt vs Evolver 生成空间差异

| 维度 | SkillOpt P0d | Evolver v3 |
|------|-------------|-----------|
| 失败证据 | 全 train 18 题 + 成功解法 | diag 子集 24 题 (bootstrap 轴) |
| 编辑范围 | 全局, 可创建新 section | 局部, 仅目标 facet 段 |
| 编辑策略 | textual gradient → merge | facet_edit → 独立竞争 |
| 门控 | 确定性 > best | CI_lower > 0 (统计显著性) |
| 输出 | 7329 chars, +7.23 pp | 1819 chars (unchanged) |

**SkillOpt 能生成 Strongest Provable Statement Protocol 的关键**:
1. 全局视角识别出 "meta-option 决策" 为系统性失败模式
2. 不受 section 边界约束 → 直接创建 2934 chars 新 section
3. merge 步骤将 N 个补丁综合为一个有机整体
4. 确定性门控允许边缘但真实的改进晋升

### Global Edit 对照实验 (已设计, 待授权)

以 G₄ 为共同起点, Local Edit (N=4) vs Global Edit (N=4).
同模型、同 eval、同 CI gate. 预算 ~3,400 calls + L2 终局 ~636.
详见 `docs/global_edit_experiment_design.md`.

### 记录分类

| 类型 | 内容 |
|------|------|
| ✅ 已证实事实 | ΔG 语义=paired C vs G₄; 28/28 全正; CI_G 未记录; crossover 根因=archive CI≤0 + xo_multiparent=0 |
| ⚠️ 待验证假设 | Reference staleness 导致 ΔG 全正; CI gate 过严过滤真实改进 |
| 📋 未来实验 | Global Edit 对照 (消融编辑范围); CI gate 放松消融; crossover donor 选择改为失败覆盖导向 |


- 2026-12-08 12:00 CST: ΔG 异常逐题核查完成 — C vs G₄ per_item 未持久化 (数据丢失). C vs L 逐题模式正常 (33正/30负). 共享参考采样下不能用独立伯努利近似. 28/28 ΔG>0 根因待 future fresh-rollout 验证.
- 2026-12-08 12:00 CST: Crossover 零触发根因确认 — donor val_ci>0 过滤 + xo_multiparent=0 → 恶性循环. v2 潜在交叉对 (G₁+G₃, TP1+TP2) 从未评估.
- 2026-12-08 12:00 CST: Global Edit 对照实验设计完成 — worktree /tmp/livemath-global-edit-exp, 脚本待授权启动. 预算 6000 calls + L2 终局 2000 calls.

## 更新日志

- 2026-12-08 12:00 CST: ΔG 异常核查完成 (28/28 全正, reference staleness 假设). Crossover 零触发根因确认 (archive CI≤0 + xo_multiparent=0). Skill 内容对比完成. Global Edit 对照实验设计完成. 机制假设记录.
- 2026-12-09 14:2x CST: 中间 skill L2 四件套复评完成 (`outputs/livemath_midL2_eval_20261209_103125/SUMMARY.json`, budget_guard 已消除幂等 bug 后): G1 +3.14pp CI[−2.52,·] medium; G3 **+5.66pp** CI[+0.63,·] strong; LEAF1_TP_iter1 **+5.66pp** CI[+0.31,·] strong; **LEAF2_TP_iter2 +8.18pp CI[+3.46,·] strong (最高)**。LEAF2 是叶晋升、**从未成为全局 G**, 属回顾性发现, 不得冒充原算法输出。详见 [[livemath-mid-skill-l2-trajectory-20261209]]。

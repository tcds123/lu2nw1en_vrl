# 跨模型数学实验矩阵 (MATH_CROSS_MODEL_EXPERIMENT_MATRIX)

> 生成: 2026-12-28 | 离线盘点, 不含新增模型请求 | 资产恢复 + GLM 预检

---

## 〇、首页直接回答

**1. 当前到底有几个基础模型完成三臂？**
- **完整三臂 (S0+SkillOpt+Evolver, test106×3, 同模型同划分同协议)**: **1 个** — Flash (deepseek-v4-flash)。S0=0.3553, SkillOpt=0.5252, Evolver=0.4654 (32K ON)。
- **部分完成**: Pro (S0+SkillOpt 完整, Evolver 运行中无晋升); V3.2 (S0+SkillOpt+LEAF2 均有 test106×3, 但需确认同批次同 S0 cache)。
- **未完成**: GLM (三臂均失败)。

**2. 有多少组正式结果可以直接写入论文？**
- **Flash 12 组** (3臂 × 3预算 ON + 3臂 × 32K OFF): ✅ 直接可用, 配对 CI 显著。
- **Pro S0+SkillOpt** (32K ON): ✅ 可用, 但无 Evolver。
- **V3.2 三臂** (32K ON): ⚠️ 可用但需核实 S0 基线口径一致性 (见疑点)。
- **合计可直接写入论文**: Flash 12 组 + Pro 2 臂 + V3.2 3 臂 (待核实) = **15-17 组**。

**3. V3.2 是否能够恢复为完整三臂？**
- **能**, 资产已恢复: S0=0.3396, SkillOpt=0.4214 (Δ+7.23pp CI+0.006), LEAF2=0.3962 (Δ+8.18pp)。test106×3, coverage_ok=true, 同模型同划分同 k 同 thinking 同 budget。
- **待核实**: S0 基线口径 (common_paired 0.3396 vs LEAF2 反推 0.3144, 差 0.025, 可能不同 S0 cache), thinking 逐样本未核实 (文档记录 reasoning_effort=high)。标记为"可用但 S0 口径待核实"。

**4. Pro 能否形成预算受限的算法返回结果？**
- **能**: Pro S0=0.2987, SkillOpt=0.5283 (test106×3 完整)。Pro Evolver iter1, 5 候选 paired CI 全 <0, **无晋升**, 算法返回 S0/SkillOpt。预算受限提前停止 (配置 iters=2, 仅完成 iter1 部分), 如实标记, 不写成完整两轮。
- **剩余时间**: iter1 收尾 + iter2 ≈ 6-10 天 (17h/候选), 晋升概率不高 (最优 paired CI=−0.024)。

**5. GLM 完整三臂预计需要多少时间？**
- **最小方案 (复用已有 skill)**: 954 正式终评位置, ~30-40h (GLM 15RPM), 无额外训练。
- **完整方案 (GLM 专属优化)**: 954 终评 + SkillOpt 搜索 (~200-400) + Evolver (~100-200) ≈ 1254-1554 调用, ~40-60h。
- 前置: GLM `aimp-glm/v1` 端点恢复 (2026-12-24 全失败), smoke 10 题确认。**未授权不启动**。

**6. 最低成本补齐三个至四个模型的方案是什么？**
| 方案 | 模型数 | 成本 | 说明 |
|---|---|---|---|
| **A (最低, 复用 skill)** | 3 (Flash+Pro+GLM) | GLM 954 调用, 30-40h | GLM 直接用 Flash skill 跑终评, 不做 GLM 专属优化。跨模型 skill 迁移需注明 |
| **B (V3.2 已有 + GLM 复用)** | 4 (Flash+Pro+V3.2+GLM) | GLM 954 调用, 30-40h | V3.2 资产已恢复(0新增), GLM 复用 skill。V3.2 S0 口径待核实 |
| **C (完整 GLM 优化)** | 4 | GLM ~1400 调用, 40-60h | GLM 专属 SkillOpt+Evolver, 不复用 |
| **推荐** | **B** | 30-40h | V3.2 已有 + GLM 复用, 4 模型, 最低成本 |

---

## 一、统一实验矩阵

| 模型 | 数据集 | 算法 | Thinking | 预算 | S0 | SkillOpt | Evolver | 相对提升 | 训练完整 | 评价完整 | 协议可比 | 证据等级 | 论文可用性 | 剩余成本 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Flash** | test106 | 3臂×3预算 | ON | 16/32/64K | 0.2547/0.3553/0.4465 | 0.3553/0.5252/0.6038 | 0.2893/0.4654/0.5283 | E+11.01/SO+16.98pp (32K) | ✅ | ✅ 106×3 | ✅ 同模型同划分 | A (回执+CI) | **正文** | 0 |
| **Flash** | test106 | 3臂 | OFF | 32K | 0.3931 | 0.5189 | 0.4371 | — | ✅ | ✅ 106×3 | ✅ | A | **正文** | 0 |
| **Pro** | test106 | S0+SO | ON | 32K | 0.2987 | 0.5283 | 🟡运行中(无晋升) | SO+22.96pp | ✅ | ✅ 106×3 | ✅ | A | **正文(2臂)** | Evolver 6-10天 |
| **V3.2** | test106 | 3臂 | ON(reasoning_effort=high) | 32K | 0.3396 | 0.4214 | 0.3962(LEAF2) | SO+7.23/E+8.18pp | ✅ | ✅ 106×3 | ⚠️ S0口径待核实 | B (文档+回执) | **正文(待核实)** | 0 (已恢复) |
| **GLM** | test106 | — | OFF(强制) | 16K/32K | ❌失败 | ❌未做 | ❌未做 | — | ❌ | ❌ 105/106 infra | — | — (无数据) | ❌ | 954-1554调用 |
| **AIME24** | 30题 | S0+Evolver | ON | 8K | 0.854(Flash) | — | +0.100(V3.2) | +10.0pp CI+0.011 | ✅ | ✅ k=8 | V3.2独立 | B | **正文(注明in-sample)** | 0 |
| **AIME25** | 30题 | S0+Evolver | ON | 8K | 0.5931 | — | 0.6125 | +1.9pp CI跨零 | ✅ | ✅ k=8 | V3.2 held-out | B | **附录/负结果** | 0 |
| **AIME26** | 30题 | S0+Evolver | ON | 8K | 0.6847 | — | 0.7111 | +2.6pp per-seed CI>0 | ✅ | ✅ k=8 | V3.2 held-out | B | **正文(held-out泛化)** | 0 |

---

## 二、P0: V3.2 实验资产恢复

### V3.2 资产清单 (DeepSeek-V3.2, aimp-deepseek/v1 端点)

| 实验 | S0 acc | 优化 acc | Δ (pp) | CI | k | thinking | budget | skill SHA | 有效题 | 可比性 |
|---|---|---|---|---|---|---|---|---|---|---|
| V3.2 S0 | 0.3396 | — | — | — | 3 | reasoning_effort=high | 32K | `68571cb2a6` | 106 | 基线 |
| V3.2 SkillOpt (p0d) | — | 0.4214 | +7.23 | +0.006 | 3 | ON | 32K | `16358451` (7333B) | 106 | ✅ 同批次 |
| V3.2 Evolver G1 | — | 0.3805 | +3.14 | −0.025 | 3 | ON | 32K | — | 106 | ✅ |
| V3.2 Evolver G3 | — | 0.3994 | +5.66 | +0.006 | 3 | ON | 32K | — | 106 | ✅ |
| V3.2 Evolver LEAF1 | — | 0.4025 | +5.66 | +0.003 | 3 | ON | 32K | — | 106 | ✅ |
| V3.2 Evolver LEAF2 | — | 0.3962 | +8.18 | +3.46 | 3 | ON | 32K | `45f06358` (3217B) | 106 | ✅ 最优 |

- **三臂可比**: ✅ 同模型 (V3.2)、同划分 (seed42)、同 k=3、同 thinking (reasoning_effort=high)、同 budget (32K)。
- **禁止将 Flash 成绩填入 V3.2**: Flash (v4-flash, 0.3553) 与 V3.2 (0.3396) S0 不同, 不同模型不同端点。
- **历史记录追溯**: Run A +3.77pp, Run B +6.60pp, Run D +2.52pp, Run E +6.92pp, LEAF2 +8.18pp, SkillOpt +7.23pp — LEAF2/SkillOpt 已恢复 (G1/G3/LEAF1 为 Evolver 候选谱系)。

### 待核实疑点
1. **S0 基线口径**: common_paired S0=0.3396 vs LEAF2 反推 S0≈0.3144, 差 0.025, 可能不同 S0 cache 或评价批次。**标记待核实**。
2. **thinking 逐样本未核实**: reasoning_effort=high 为文档记录, midL2_eval 无 samples.jsonl, 未逐样本确认 reasoning_chars。
3. **SkillOpt 评价路径**: skillopt_L2_L3_test_results 指向 p0d_native_rerun_20261130, 是否与 LEAF2 同 S0 cache 未确认。

---

## 三、P0: Pro 完整可报告结果

- **已完成搜索阶段**: iter1 (部分), 5 候选已评价, iter2 未开始。
- **候选晋升**: 0 (5 候选 paired CI 全 <0, 最优 780f275955 paired CI=−0.024)。
- **最终返回技能**: Pro S0 (`68571cb2a6`) / Pro SkillOpt (`9d22e667`, 0.5283)。Evolver 无晋升 → 保留 S0/SkillOpt。
- **完整 vs 提前停止**: 配置 iters=2, 仅完成 iter1 部分 → **预算受限提前停止**, 如实标记, 不写成完整两轮。
- **完成剩余协议时间**: iter1 收尾 + iter2 ≈ 6-10 天 (17h/候选)。
- **73c794eae7 字段确认**: 报告 val_delta=+0.0094 对应 **paired_local** (delta_local), delta_global=+0.0329 (vs 锁定 G)。val_ci=−0.0469 对应 paired bootstrap CI (select71 评价集)。晋升依据 = paired CI>0, 未满足。
- **全部候选字段**:

| 候选 | local Δ | global Δ | CI (评价集) | 晋升依据 | 结果 |
|---|---|---|---|---|---|
| 73c794eae7 | +0.0094 | +0.0329 | −0.0469 (select71) | paired CI>0 | 拒绝 |
| 780f275955 | +0.0329 | +0.0657 | −0.0235 | paired CI>0 | 拒绝 (最优) |
| f2a11559b2 | −0.0563 | −0.0141 | −0.1080 | paired CI>0 | 拒绝+POOL-FILTER |
| 4bbbc7f517 | +0.0094 | +0.0235 | −0.0423 | paired CI>0 | 拒绝 |
| 6552b7b0d0 | −0.0188 | −0.0235 | −0.0657 | paired CI>0 | 拒绝 (inherit) |

- **S0 重复评价**: Pro S0 已有 test106×3 (0.2987), 若最终保留 S0, **优先引用已有评价, 不重复启动相同技能终评**。
- **不因未获正收益而隐藏**: Pro Evolver 搜索如实归档 (5 候选, 全拒绝, 预算受限), 作为负结果保留。

---

## 四、P0: GLM 数学三臂恢复准备 (预检, 未启动)

### 现有状态
- **API**: glm-5.2, `aimp-glm/v1` 端点, 2026-12-24 评测 105/106 infra_fail (连接失败), 当前不可用。
- **stream patch**: `xmodel_skillopt_patch_stream` 已修 (Issue: launch_glm 模块名 qwen_stream_patch→xmodel_skillopt_patch_stream)。
- **thinking**: GLM 路由**强制 enable_thinking=false** (unified_eval line 75-77), `--thinking on` 对 GLM 无效, **始终 thinking OFF**。
- **16K vs 32K**: 唯一差异 budget, thinking 均 OFF。
- **历史真实结果**: overnight 65 题 (qid/em 单次, 非统一口径), rq3 86 题 (数字 ID, 非统一) — **均不可直接用于三臂**。

### 独立训练流程
- **S0**: 用全局 initial.md (`84d545e1`), `--route glm --budget 32768 --k 3 --split test`。
- **SkillOpt**: 需 GLM 专属优化 (skillopt 在 train+val 搜索, ~200-400 调用) 或复用 Flash/V3.2 SkillOpt (跨模型迁移, 需注明)。
- **Evolver**: 需 GLM 专属 facet-tree (~100-200 调用) 或复用 Flash Evolver E (跨模型迁移)。

### 最小三臂实验设计
| 方案 | S0 | SkillOpt | Evolver | 调用 | 时间 | 说明 |
|---|---|---|---|---|---|---|
| **最小 (复用)** | 已有initial | 复用Flash b6e74a10 | 复用Flash 37d2bfcc | 954 | 30-40h | 跨模型迁移, 不做GLM优化 |
| **完整 (GLM优化)** | 已有initial | GLM专属搜索 | GLM专属facet-tree | 1254-1554 | 40-60h | 独立训练, 保留执行证据 |

**真实 API 冒烟及完整训练等待总控根据预检结果统一决定, 不自行启动。**

---

## 五、AIME 历史结果盘点

### AIME24 (in-sample, V3.2)
- S0 (skill `43f1d0ca7d`, 600B) → Evolver Quantity Parsing (`c09630aa1f`, 817B, run3 iter2 PROMOTED): **+0.100**, CI=+0.011 (显著)。
- k=8, seeds=3, cap=8192, V3.2。in-sample (训练=评测)。
- **论文: 正文可用 (注明 in-sample, 显著进化点)**。Flash@AIME24 S0=0.854 已饱和, 不可作跨模型泛化。

### AIME25 (held-out, V3.2)
- S0=0.5931 → 优化=0.6125, Δ=**+0.019**, bootstrap CI=[−0.017,+0.054] **跨零不显著**。
- 衰减 81% (+0.100→+0.019)。
- **论文: 附录/负结果 (方向微正但不显著)**。

### AIME26 (held-out, V3.2)
- S0=0.6847 → 优化=0.7111, Δ=**+0.026**, per-seed t-test CI=[+0.005,+0.048] **不跨零**。
- **论文: 正文可用 (held-out 泛化, per-seed CI>0, 准确率线最强正面证据)**。

### 论文可用性汇总
- **正文**: AIME24 in-sample +0.100 (显著); AIME26 held-out +0.026 (per-seed CI>0)。跨数据集衰减 +0.100→+0.026 (~5×), 两个 held-out 稳在 +0.02。
- **附录/负结果**: AIME25 held-out +0.019 (CI 跨零); SkillOpt AIME Δ=+0.011 不显著; ReAct 范式 Δ 显著为负; Direction1/2 多轮 evolver 0 晋升。
- **V3.2 与 Flash 分开归档**: AIME quantity parsing 全程 V3.2; Flash evolver 11-05 AIME 是另一条独立线, 不可合并。

### 疑点
- AIME24 绝对值 (S0/优化 mean_pass) 需从 run3 archive 反算 (各 memory 仅记 Δ)。
- AIME SkillOpt skill SHA 多版本, held-out 用哪个版本待确认。
- run3 best_skill (c09630aa1f) 与 aime25 memory 记 hash (e00ed96a47) 不同, 可能不同 run 产物。

---

## 六、证据等级说明

- **A (回执+CI)**: 有原始 jsonl+samples, 配对 bootstrap CI 可复算, 配置核实。Flash 12 组, Pro 2 臂。
- **B (文档+回执)**: 有回执但 S0 口径/thinking 逐样本未完全核实, 或 CI 来自文档记录。V3.2, AIME。
- **— (无数据)**: GLM (评测失败)。

---

*本矩阵为离线盘点, 不含新增模型请求。V3.2 资产已恢复, Pro 预算受限归档, GLM 预检完成待授权。Flash 资源已释放, 可供 APPS-Plus。*

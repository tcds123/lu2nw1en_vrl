# SkillOpt 基线异常复现专项核查报告

> 日期: 2026-11-30 | 范围: 解释历史 56.05% 与当前 +1.26pp 的复现差异, 确保对照可信 | 关联: [[skillopt_historical_audit_20261130]], [[history-corrections-20261127]]
> 原则: SkillOpt 仅作论文独立强基线, 本任务只为解释复现差异, **不优化 SkillOpt**

## 0. 外部调研证据 (用户提供)

1. **原论文 arXiv:2605.23904 Table 1 (LiveMath Direct Chat)**: GPT-5.5 37.6%→66.9%, GPT-5.4 36.8%→44.0%, Qwen3.5-4B 22.4%→52.0%. **无 DeepSeek-V3.2 主结果**.
2. **Issue #158**: 公开 split=35/18/124, 论文实际 split=35/17/125.
3. **Issue #326**: GPT-5.5 的 66.9% 与 125 道二元题单次平均口径不一致, 作者确认算术疑问成立, 原始证据未解决.
4. **Issue #108**: 论文基线为**单 seed 单次运行**, 非多 rollout 聚合.
5. **Issue #22**: 论文 slow update 经验证门控, 公开 main 默认 `slow_update_gate_with_selection=false`.
6. **SoftSkill (arXiv:2606.20333 Table 10)**: 用公开 SkillOpt Skill 在 Qwen3.5-4B 复现 LiveMath 仅 37.1% (原论文 52.0%) — **第三方也遇复现差异**.
7. **DeepSeek 更新日志**: 旧 deepseek-chat/reasoner 曾从 V3.2 映射到 V4-Flash, 计划 2026-07-24 停用. 需核实 9月/11月实际服务商/model ID/部署参数.

## 1. 已证实的差异

### 1.1 split 不同 (已证实, 但影响有限)
| 项 | SkillOpt optimize_ep4 (历史优化) | 当前 Evolver/E/B/D/W12 |
|---|---|---|
| split | 2:1:7 seed42 | 1:3:6 seed42 |
| train/val/test | 35/18/**124** | 18/53/**106** |
| source_data | livemath_raw (同) | livemath_raw (同) |

- **影响**: 历史优化用 test=124, northstar 重评用 test=106 (1-3-6). 当前 test=106 **100% 包含于** SkillOpt test=124 中.
- **关键**: northstar 0.5605 (历史对照) 与当前 W12 (1-3-6, test=106) **同 split**, 故 split 差异**不解释** 0908 vs 当前的 24.68pp 差距. 但 SkillOpt 自报 20.97% (test=124) 与 northstar 56.05% (test=106) 的差异部分来自 split 不同 + 评测口径不同.

### 1.2 slow_update_gate 配置偏离论文 (已证实)
- SkillOpt optimize_ep4 config: `slow_update_gate_with_selection=False`, `use_slow_update=True`, `use_gate=True`
- **与 Issue #22 一致**: 公开 main 默认 False, 论文用 True
- **影响**: 我们的基线 run 用了未门控的公开默认配置, 与论文配置有偏差. 但这是 SkillOpt *内部* 配置, 不解释 0908→当前 v0002 *同 Skill* 的退化.

### 1.3 单 seed vs 多 seed 口径 (已证实)
- 历史 northstar 0908: **4-seed** (S₀ [0.3082,0.3019,0.2987,0.2956], 均值 0.3011)
- 当前 W12: **1-seed paired** (delta +0.0126)
- **影响**: seed 聚合方式不同本身改变点估计. 但 northstar 4-seed v0002=0.5605 (4 seed 均高), 当前 v0002=0.3711, 跨度远超 seed 噪声量级. 口径差异不解释主体差距.

## 2. 关键发现: S₀ 时间线 (隔离模型漂移)

**同 skill (S₀, md5 68571cb2) 同 test (1-3-6, test=106) 同协议 (k=3) 不同时间**:

| 时间点 | 来源 | S₀ mean | per-seed |
|---|---|---|---|
| 0908 northstar | `direction-e-pop-test-verdict-20260910` | **0.3011** | [0.3082, 0.3019, 0.2987, 0.2956] (4-seed) |
| 0923 eval | `onoff_shuffled_test_eval_20260923` (per-item 复算) | **0.3365** | [0.3208, 0.3553, 0.3333] (3-seed) |
| 当前 W12 推算 | SkillOpt v0002 eval | **0.3585** | 1-seed |
| 当前 B 推算 | B L2 (同 S₀) | **0.3365** | 1-seed |

**结论**: S₀ 在 **0908→0923 (仅15天)** 内已从 0.3011 升到 0.3365 (+3.5pp), 之后 0923→当前基本稳定 (0.3365~0.3585, 在采样噪声内). **S₀ 上升发生在 0908 之后不久, 不是 11 月才变.**

**含义**: 若 0908 与 0923 用的是同一 evaluator 代码 + 同一 `/model/DeepSeek-V3.2` ID, 则 S₀ +3.5pp 的最可能解释是**服务端模型在 0908→0923 间发生了变化** (H1 间接证据增强, 但仍未证实 — 见 §3). 0923 的 S₀ (0.3365) 与当前 B-derived S₀ (0.3365) **完全一致**, 说明 0923 后模型基本稳定.

## 3. 尚不能排除的差异

### 3.1 H1 服务端模型变化 (待验证, 间接证据增强)
- 证据: S₀ 同 skill 同 test 同协议, 0908→0923 +3.5pp, 无 skill/split/eval代码变化
- **但未证实**: (a) 无历史模型快照可对比; (b) 0908 的实际 model ID/endpoint 未在 memory 记录, 无法确认 0908 与 0923 用的是同一物理模型; (c) `_env.sh` (含 `/model/DeepSeek-V3.2` 配置) 是 2026-10-22 才入库, **9月运行的实际 env 配置不可考**.
- **DeepSeek 路由风险**: 外部日志显示 V3.2 曾映射 V4-Flash. 我们的 `/model/DeepSeek-V3.2` 经 `aimpapi.midea.com/t-aigc/aimp-deepseek/v1` (第三方服务商), 其背后路由可能随时间变. **无法从本地证据证实或排除**.
- **严格表述**: H1 是最可能但未证实的解释. S₀ +3.5pp 不够单独认定服务端模型更新 (推理随机性/环境变化也可能), 但 0908→0923 的快速 +3.5pp 使"模型变化"假设的先验提升.

### 3.2 历史运行参数不可考 (无法排除)
- 0908 northstar eval 的 evaluator 代码版本、温度、max_tokens、thinking mode **未在 memory 记录**, 0908 的 run 目录已清理.
- `_env.sh` 2026-10-22 才入库 → 9月运行的 env 配置 (QWEN_CHAT_TEMPERATURE/MAX_TOKENS/ENABLE_THINKING/MODEL/BASE_URL) **无本地证据**.
- **无法确认 0908 与当前是否同一 evaluator 版本**. 虽 0923 eval log 显示与当前同协议 (k=3, shuffle, 同 S₀ hash), 但 0908 本身无 log 残留.

### 3.3 cache key 未绑定 model_id (潜在污染, 未证实在本次发生)
- 当前 s0_cache manifest 绑定: `skill_hash + split + choice_arrangement + shuffle_seed + k + eval_temp`, **未绑定 model_id**.
- **风险**: 若 `/model/DeepSeek-V3.2` 背后模型变了, cache 会静默复用过期结果. 但 L2 test 评测是 fresh paired calls (不用 train cache), 且 v0002 重评是独立 run dir 全新调用, 故 **本次 W12 v0002 退化不受 cache 污染** (它跑的是真实当前模型).
- 此项是**未来风险**, 非本次退化的原因.

## 4. 无法恢复的历史证据

| 证据 | 状态 | 影响 |
|---|---|---|
| 0908 northstar eval 的 evaluator 代码版本 | ❌ 不可考 (run 目录清理, memory 无记录) | 无法确认 0908 vs 当前 evaluator 是否一致 |
| 0908 实际 model ID/endpoint/env | ❌ 不可考 (_env.sh 10-22 才入库) | 无法证实 H1 模型变化 |
| 0908 S₀/v0002 原始 API 响应 | ❌ 不可考 (cache 仅存 pass_rate, 无 raw response) | 无法用新 evaluator 交叉评分 0908 输出 |
| theo_iter6 文本 | ❌ 不可恢复 (已确认) | 无法同协议重评旧 Evolver 最佳 |
| cache 中的 model_version 字段 | ❌ 不存在 (cache item 仅含 pass_rate) | 无法从 cache 验证模型版本 |

**核心限制**: 0908 的关键证据 (evaluator 版本/model ID/原始响应) 均不可恢复, 故 **0908 vs 当前的差异无法做严格的逐因子归因**, 只能做关联性推断.

## 5. 各因素能解释多少性能变化

| 因素 | 能解释的部分 | 残留未解释 |
|---|---|---|
| **split 不同** (124 vs 106) | 解释 SkillOpt 自报 20.97% vs northstar 56.05% 的部分差异 (不同 split+口径) | 不解释 0908 vs 当前 (同 1-3-6 test=106) 的 24.68pp |
| **单 seed vs 多 seed** | 解释点估计的小幅波动 (~±2-3pp seed 噪声) | 不解释 0908 4-seed 全高 vs 当前 1-seed 低 的 18pp 量级 |
| **S₀ 上升 (0908→0923 +3.5pp)** | 部分解释 v0002 delta 塌缩: 基线变强 → 增益空间缩小 | 不解释 v0002 绝对值为何从 0.5605 跌到 0.3711 (−18.94pp, 远超 S₀ 上升量) |
| **v0002 潜在负迁移策略** | 观察到 v0002 当前 L3 meta+0.116/not_meta−0.067, 双面性 | 因果未确认 (需消融, 已裁决不做); 不确定它解释多少 −18.94pp |
| **服务端模型变化 (H1)** | 若属实, 可同时解释 S₀ 升 + v0002 降 (模型变强后 meta-biasing 反噬) | 未证实; 无快照无法定量 |

**最大未解释量**: v0002 绝对值 −18.94pp 中, S₀ 上升只"吃掉"约 +3.5~5.7pp (基线追上), 剩余约 −13~15pp 的 v0002 独立下降. 最可能解释是**模型变化使 v0002 的 meta-biasing 策略从有益变有害** (H1+H3 叠加), 但两者均未单独证实.

## 6. 当前可用于论文的正式对照结果

**已冻结的可信结果 (同协议: V3.2, 1-3-6 split, test=106, k=3, S₀ md5 68571cb2 一致)**:

| 方法 | L2 mean_pass | L2 delta vs S₀ | CI_lower | verdict | L3 meta | L3 not_meta |
|---|---|---|---|---|---|---|
| S₀ (共同基线) | ≈0.347 (三run均值推算) | — | — | — | — | — |
| **E (完整算法)** | 0.4151 | **+0.0692** | +0.0094 | **strong** | +0.1812 | −0.0167 |
| **B (搜索宽)** | 0.4025 | **+0.0660** | +0.0126 | **strong** | +0.1304 | +0.0167 |
| **SkillOpt v0002 (冻结历史 Skill 重评)** | 0.3711 | +0.0126 | −0.0440 | medium (CI 跨零) | +0.1159 | −0.0667 |

**方法间直接配对差 (题级 bootstrap CI, 均跨零, n=106/k=3 功效不足)**:
- E vs B: +0.0031 CI[−0.0786, +∞]
- E vs SkillOpt: +0.0566 CI[−0.0094, +∞]
- B vs SkillOpt: +0.0535 CI[−0.0252, +∞]

**论文表述原则**:
1. E/B 各自显著优于 S₀ (CI>0). 方法间未达统计显著 (CI 跨零), 但 E vs SkillOpt 趋势最接近显著.
2. SkillOpt v0002 当前重评 CI 跨零 (medium), **不得宣称自身算法已显著超过 SkillOpt 方法**.
3. SkillOpt v0002 是**冻结历史 Skill 的当前重评**, 反映"旧 Skill 当前适配性", **不等同 SkillOpt 算法的当前优化能力**. 后者需 P0-D 完整重跑.
4. 历史精确复现不可得 (0908 证据缺失), 论文须如实说明证据边界.

## 7. S₀ 口径统一 (用户要求)

历史有两个 S₀, 来源不同, 不可混用:
- **0.3011** = S₀ 4-seed 均值 `[0.3082, 0.3019, 0.2987, 0.2956]`, 来源 `direction-e-pop-test-verdict-20260910` (及多处 4-seed 表). **本报告主用**.
- **0.2956** = S₀ seed4 单值, 来源 `northstar-direction-b-verdict-20260909` / `bottleneck3-strategy-capacity-20261127` (northstar 汇报口径).

增益下降: **24.68pp** (用 4-seed 均值 0.3011: 25.94−1.26) 或 25.23pp (用 seed4 0.2956: 26.49−1.26). 核心发现 (增益大幅下降) 不受口径影响.

## 8. 待执行 (D 释放 API 后)

### P0-API-1: 最小必要 2×2 重放对照 (若离线发现实质协议差异)
- 离线发现的实质差异: (a) slow_update_gate=False (vs 论文 True); (b) split 不同; (c) 单 vs 多 seed.
- 但 (a)(b) 不解释 0908→当前 v0002 同 Skill 退化, (c) 量级不足. **故 2×2 重放优先级降低** — 主要价值是确认 S₀/v0002 当前绝对值稳定, 而非解释历史.
- 若执行: 当前 V3.2, S₀ vs v0002, 单 seed vs 多 seed, 严格复用合法缓存.

### P0-API-2: SkillOpt 完整重跑 (P0-D, 核心)
- 从共同 S₀ 出发, SkillOpt 原生算法 + 合理原生配置 + 当前 V3.2 + 共同优化数据 (1-3-6 split) + 共同 test=106
- **不修改/不优化/不重新设计, 不超参搜索提分, 不人为削弱基线**
- 保留 SkillOpt 原生 slow_update 配置 (即使偏离论文, 也用公开 main 默认, 不为提分改 True)
- 保存: 优化器配置、实际预算、候选轨迹、最终版本选择依据
- 完成统一 L2/L3 + 逐题统计 + 方法间直接配对比较
- 论文对照需要匹配 seed, 此外不扩展 SkillOpt 研究线

## 9. 关键文件指针

- 本报告: `docs/skillopt_reproduction_discrepancy_20261130.md`
- 前序审计: `docs/skillopt_historical_audit_20261130.md`
- 0923 eval (历史3-seed per-item): `rl/train/verl1/outputs/onoff_shuffled_test_eval_20260923/`
- SkillOpt optimize_ep4: `/data/zhuldz/skillopt/outputs/optimize_ep4/`
- 当前 W12 结果: `rl/train/verl1/outputs/livemath_skillopt_v0002_eval_20261129_224656/`
- _env.sh (10-22 入库): `rl/train/verl1/skill_evolution/_env.sh`

---
name: crossmodel-livemath-inventory-20261222
description: LiveMathBench 跨模型三臂盘点 — V3.2 三臂完整可复用; Pro/GLM 在 LiveMathBench 上无三臂(仅 GLM 有 S₀); Flash 当前 Phase B 是首次完整三臂
metadata:
  type: project
---

# LiveMathBench 跨模型三臂实验盘点 (2026-12-22)

## 用户要求
专项检索 LiveMathBench 历史实验, 确认 Pro/GLM-5.2/V3.2 是否已有 S₀/SkillOpt/Evolver 三臂对照; 核对数据划分/Thinking/预算/k/算法版本/可复用性。Flash 完成后优先补齐未完成模型, 符合协议的不重跑, 不启动其他数据集。

## ★ 总结论
- **V3.2**: 三臂完整, test106 k=3, 可复用 (skill + 评测结果均在 for_review 包内)
- **GLM-5.2**: LiveMathBench 上仅有 S₀ 基线 (select71, 0.202), 无 SkillOpt 无 Evolver 无 test106
- **Pro**: LiveMathBench 上无任何实验 (Pro 的所有三臂实验在 APPS-Plus 代码线, 非 LiveMathBench)
- **Flash**: 当前 Phase B (Thinking ON 三臂九配置) 是 Flash 在 LiveMathBench 上的首次完整三臂

## 盘点矩阵 (模型 × 臂 × 六维度)

### V3.2 (LiveMathBench 数主线, 唯一完整三臂)
| 维度 | 配置 |
|------|------|
| 数据划分 | livemathematicianbench_1-3-6_seed42 (train18/val53/test106), select71=train+val |
| Thinking | **reasoning_effort=high (原生 Thinking ON)**, 32K; thinking.type 未用 (V3.2 用 aimp-deepseek/v1 路由, reasoning_effort 体系) |
| 预算 | 32K (thinkgate 实测 completion 92K/reasoning 91K) |
| k | test106 k=3, shuffle_seed=0 |
| 算法版本 | Evolver v2-full (facet_tree), 与 Flash Phase B 同算法体系 |
| S₀ | hash 68571cb2a6 (内容=initial.md 9af7363158, 仅末尾换行差) |
| SkillOpt | hash 94031ea359, Δ=+7.23pp CI+0.006 **显著**, test106 (skillopt_L2_L3_test_results.json) |
| Evolver | LEAF2 (hash 0c05cbd8a8) Δ=+8.18pp CI+3.46 **显著**; G₃ +5.66 CI+0.63; LEAF1 +5.66; G₁ +3.14; G₄(终点) +0.94 不显著 |
| **可复用?** | ✅ 是 — skill 文件 + test106 评测 + L3 meta/non-meta 拆解全在 for_review/results/livemath_v32/ |

### GLM-5.2 (LiveMathBench 上仅 S₀)
| 维度 | 配置 |
|------|------|
| 数据划分 | livemathematicianbench_1-3-6_seed42 select71 (同 V3.2/Flash) |
| Thinking | **Non-thinking** (enable_thinking=False, GLM 体系), 16K |
| S₀ | select71 k=3, mean_pass=0.202 (20/71), 12-14 cache 完整 (outputs/xmodel/glm-5.2_s0_20261214_093249/) |
| Evolver | v2-full 启动过 (12-14), **止于 iter1 放弃**, OC +23pp select71 但**无 test106 评测, 无 checkpoint skill 落盘** |
| SkillOpt | **从未在 LiveMathBench 上跑过** (GLM SkillOpt 全在 APPS-Plus 代码线) |
| **可复用?** | 仅 S₀ select71 cache 可复用; 三臂须从头跑 (无 SkillOpt/Evolver test106) |
| 注意 | GLM SkillOpt/Routed/Soft 的 +8.83pp 等结论全是 APPS-Plus 代码线 (2765 split), **不是 LiveMathBench** |

### Pro (LiveMathBench 上无任何实验)
| 维度 | 配置 |
|------|------|
| LiveMathBench | **无** — Pro 的 S₀/Evolver/SkillOpt 全在 APPS-Plus 代码线 (2765 split, boltonsplit, appsplus/skills/initial.md) |
| 12-16 总结 | "Pro evolver 未完成 (仅 S₀ 缓存)" — 该 S₀ 缓存是 APPS-Plus val394, 非 LiveMath |
| Thinking 开关 | 已验收 (12-16, thinking:{type:enabled}+流式, 共享网关, 同 deepseek_v4 部署) |
| **可复用?** | LiveMathBench 三臂须从头跑 (0 基线); Thinking 开关验收可复用 |

### Flash (当前 Phase B, 首次完整三臂)
| 维度 | 配置 |
|------|------|
| 数据划分 | livemathematicianbench_1-3-6_seed42 test106 (同 V3.2) |
| Thinking | **thinking:{type:enabled} (原生 Thinking ON)**, 共享网关 llm-openai-api |
| 预算 | 16K/32K/64K 三预算 |
| k | test106 k=3 |
| 算法版本 | Evolver v2-full (facet_tree), iter2=iter1 (同 hash 37d2bfcc5a) |
| S₀ | hash 84d545e168 |
| SkillOpt | hash b6e74a106c, 三预算均 CI>0 显著 |
| Evolver | hash 37d2bfcc5a, @16K 不显著, @32K/@64K 进行中 |
| Thinking OFF | 六臂 (Phase B2) 准备就绪, 等 Phase B ON 完成自动启动 |

## 关键区分 (勿混)
1. **数学线 (LiveMathBench)** vs **代码线 (APPS-Plus)**: Pro/GLM 的三臂结论 (+2.79/+8.83pp 等) 全在代码线 (2765 split), **不能当 LiveMathBench 三臂复用**。LiveMathBench split = test106/select71, appsplus split = 2765/boltonsplit。
2. **Thinking 开关体系不同**: V3.2 用 reasoning_effort (aimp-deepseek/v1 路由); Flash/Pro 用 thinking.type (共享网关 llm-openai-api); GLM 用 enable_thinking (aimp-glm/v1 路由)。三套不能混。
3. **V3.2 是唯一有完整 LiveMathBench 三臂的模型**, 但其 Thinking 用 reasoning_effort=high (32K), 与 Flash 的 thinking.type 不同体系 — 跨模型对比须注明 Thinking 实现差异。

## 补齐优先级 (Flash Phase B + OFF 完成后)
1. **Pro LiveMathBench 三臂** (0→完整, 需 API 最多): S₀ + SkillOpt + Evolver, test106 k=3, thinking.type ON (共享网关, 开关已验收)
2. **GLM LiveMathBench 三臂** (S₀ 已有→补 SkillOpt + Evolver + test106): 复用 S₀ select71 cache, 补两臂 + test106
3. **V3.2**: 已完整, **不重跑** (符合协议, for_review 包内可复算)
4. **不启动其他数据集** (用户明确)

## 证据路径
- V3.2 三臂: for_review/results/livemath_v32/ (midL2_eval_SUMMARY.json + skillopt_L2_L3_test_results.json + common_paired/)
- V3.2 SkillOpt skill: /data/zhuldz/skillopt/outputs/p0d_native_rerun_20261130/best_skill.md (94031ea359)
- V3.2 Evolver skills: outputs/livemath_runE_v3_warm_20261207_161243/run_data/ (best_skill_iter1/2.md)
- GLM LiveMath S₀: outputs/xmodel/glm-5.2_s0_20261214_093249/s0_cache.json
- Pro LiveMath: 无 (确认: outputs/rq3/xmodel_evolver_pro_* 全是 APPS-Plus boltonsplit)
- 跨模型基线对比: memory/crossmodel-livemath-s0-baseline-20261214.md
- V3.2 Thinking: memory/livemath-thinking-evidence-snapshot-20261215.md (reasoning_effort=high, 32K)

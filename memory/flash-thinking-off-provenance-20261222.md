---
name: flash-thinking-off-provenance-20261222
description: 溯源核验 — 不存在 Flash+LiveMathBench+Thinking OFF 三臂; 当前 Phase B 是首次且仅 Thinking ON
metadata:
  type: project
---

# Flash Thinking OFF 历史对照溯源 (2026-12-22)

## 用户要求
全面检索历史 Flash 实验记录, 确认此前是否有真正关闭原生 Thinking 的 LiveMathBench S₀/SkillOpt/Evolver 三臂实验. 若存在则复用, 只补测缺失.

## ★ 结论: 不存在 Flash + LiveMathBench + Thinking OFF 的三臂实验
当前 Phase B (Thinking ON) 是 Flash 在 LiveMathBench 上的首次三臂实验, 无历史 Thinking OFF 对照可复用.

## 溯源矩阵 (模型 × 数据集 × Thinking × 三臂)

| 时段 | 模型 | 数据集 | Thinking | 三臂? | 可复用? |
|------|------|--------|----------|-------|---------|
| 11-02~11-10 | Flash | AIME24/25/LCB | **OFF** (enable_thinking=false) | 是 (S₀/SkillOpt/Evolver) | ❌ 数据集不同 (非 LiveMathBench) |
| 11-26~11-29 | **V3.2** | LiveMathBench | Non-thinking (V3.2 无原生 Thinking) | 是 (Run A/B/E) | ❌ 模型不同 (非 Flash) |
| 12-14 | Flash | LiveMathBench (3题探针) | **ON** (reason_chars 38K~126K) | ❌ 仅探针 | ❌ 非三臂 |
| 12-14 | Flash | LiveMathBench (select71×5) | **ON** (xflash_s0_k5, reason_chars 非零) | ❌ 仅 S₀ | ❌ 非三臂, 无逐样本台账 |
| 12-16 | Flash | LiveMathBench (select71×3) | **ON** (S₀ baseline k=3@32K) | ❌ 仅 S₀ | ❌ 非三臂 |
| 12-17~18 | Flash | LiveMathBench | **ON** (SkillOpt 臂) | ❌ 仅 SkillOpt | ❌ 非三臂 |
| 12-16~22 | Flash | LiveMathBench (test106) | **ON** (当前 Phase B) | **是 (三臂九配置)** | = 当前实验本身 |

## 关键证据
1. **11-04 Flash AIME/LCB = Thinking OFF**: `memory/flash-skills-eval-launch-20261104.md` 行17 "thinking=disabled 非有效兜底 (实测关了输出仍长仍截断)"; `memory/b1-flash-skillopt-lcb-launch-20261106.md` 行45 "enable_thinking=false: qwen_backend L294-295 仅 enable_thinking=True 发 chat_template_kwargs". 但数据集=AIME/LCB.
2. **11-26~29 LiveMath = V3.2 非 Flash**: `memory/livemath-fullrun-launched-20261126.md` 行13 "后端: DeepSeek-V3.2 (aimpapi.midea.com)".
3. **12-14 Flash LiveMath 探针 = Thinking ON**: `flash_livemath_think_16384/32768_20261214.jsonl` reason_chars=38K~126K (非零=Thinking 生效).
4. **12-14 select71×5 = Thinking ON**: `xflash_s0_k5_20261214.jsonl` n_reason_chars=191763 (非零). summary mean_pass=0.2366.
5. **无 Flash nothink LiveMath 探针**: `find outputs -name "*flash*nothink*"` 无结果; `diag_glm_nothink` 是 GLM 不是 Flash.
6. **xflash_s0_plateau.py 支持 --thinking 0**: 但历史调用记录显示均为 thinking=1 (ON), 无 thinking=0 的 LiveMath 产物.

## 12-14 Phase3 结论背景 (为何 Flash 一上来就 Thinking ON)
`memory/phase3-thinking-usable-20261214.md`: 12-14 评估 Flash Thinking ON 在 LiveMath 定理题上 "16K/32K 全截断发散, content 空, 0 分". 这是**旧路由/旧 patch** 的问题. 12-15 修后 (`flash_thinking_patch.py` 顶层 thinking:{type:enabled}+流式) Flash Thinking ON 才正常产出 (select71×5 23.66%). **Flash 的 LiveMath 研究从一开始就是为了研究原生 Thinking 行为**, 故无 Thinking OFF 基线.

## 含义
- 当前 Phase B 三臂九配置 (Thinking ON) **无历史 Thinking OFF 对照**, 不能复用历史数据.
- 若要 Thinking OFF 对照: 需新跑 Flash + LiveMathBench + enable_thinking=false 的三臂 (或至少 S₀), 用 `xflash_s0_plateau.py --thinking 0` 或 unified_eval_3arm.py 改 enable_thinking=False.
- 但须注意: 11-04 实测 "thinking=disabled 非有效兜底 (关了输出仍长仍截断)" — Flash 关 Thinking 后仍把 CoT 写进 content, 截断行为可能不同, 需先验证 Thinking OFF 真的生效 (reason_chars=0).
- 11-04 的结论 "Flash 关了 thinking 输出仍长" 暗示 Flash 的 chat_template_kwargs.enable_thinking 可能不被部署尊重 (与 12-15 发现的 "reasoning_effort 被忽略" 同型). **Thinking OFF 是否真关掉推理需独立验证**, 不能假设.

## 历史可复用的部分 (协议一致)
- LiveMathBench split: livemathematicianbench_1-3-6_seed42 (train18/val53/test106, select71=train+val) — 与当前 Phase B 同 split, 可复用.
- S₀ skill: initial.md (hash=84d545e1, 1018B) — 与当前同, 但历史未在 Flash+Thinking ON 下跑过完整三臂.
- V3.2 LiveMath 三臂 (Run A/B/E) 的 Evolver/SkillOpt skill 与当前 Flash 三臂 skill **不同** (Flash SkillOpt best_skill.md hash=b6e74a10, Flash Evolver hash=37d2bfcc, 均为 Flash 上重新优化产出).

关联 [[flash-phaseb-audit-20261222]] [[flash-phaseb-frontier-shift-20261222]] [[phase3-thinking-usable-20261214]] [[aime-saturation-closeout-20261105]] [[livemath-thinking-evidence-snapshot-20261215]].

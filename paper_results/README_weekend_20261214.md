# 周末研究证据总表 (2026-12-14) — 严格口径区分

> ⚠️ 本表用于论文写作, **不同实验协议的数字严禁混用**。每行明确标注: 实验类型/口径/是否本次新测。

## 1. LiveMath × DeepSeek-V3.2 (历史线, DeepSeek-V3.2, k=3, test106)
| Skill | Δ vs S₀ | CI 下界 | verdict | 口径 | 来源 |
|---|---|---|---|---|---|
| G₁ 987b015dfc | +3.14pp | −2.52 | medium | test106 | livemath_skill_evolution/ |
| G₃ d60bba73bf | +5.66pp | +0.63 | strong | test106 | 同上 |
| LEAF1 89c7e17765 | +5.66pp | +0.31 | strong | test106 | 同上 |
| **LEAF2 0c05cbd8a8** | **+8.18pp** | **+3.46** | **strong** | **test106 (历史补评)** | 同上 |
| G₄ cbab480ae4 | +0.94pp | −4.40 | medium | test106 | 同上 |
- ⚠️ LEAF2 +8.18 是**历史 test106 补评**, 非 Run F 重测。

## 2. Run F (LeaF2 Fork, select71 择优, DeepSeek-V3.2)
- 12 候选全 KEEP-PARENT, Best=Last Global=LEAF2 (select71 mean_pass **0.3192**), test106_used=false.
- 口径: select71 绝对 pass (与历史 test106 不同, 不可混用). 来源: runF_evolution_tree/README.md

## 3. Flash V4.1 Thinking Failure-evo (探索, 6 题, 32K) — 本次新测
- 5 候选评估全 Δ=0, 0 晋升, best=S₀. 全截断.
- **根因: 无 skill 对照 2/2 题打满 32K 全截断 → 模型自身推理长度, 非 skill**. (flash_thinking_rootcause)
- ⚠️ 仅 6 题探索, **无有效 71 题全量基线** (71题全0 cache 因非流式BUG作废).

## 4. GLM-5.2 跨模型 (APPS-Plus 代码题, 本次正式) — 本次新测
| 比较 | Δ | 95% CI | verdict |
|---|---|---|---|
| routed vs S₀ | +4.12pp | [+2.7, +5.6] | **strong** |
| routed vs soft | +4.09pp | [+2.7, +5.6] | **strong** |
| soft vs S₀ | +0.03pp | [−1.5, +1.5] | cross0 |
- 口径: APPS-Plus test 2761, GLM-5.2. 来源: glm_livemath_rq3/README.md

## 5. 跨模型 LiveMath S₀ 基线对比
| 模型 | 配置 | select71 S₀ mean_pass |
|---|---|---|
| Flash V4.1 | Thinking 32K | 0.000 (全截断) |
| GLM-5.2 | Non-thinking 16K | 0.188-0.202 (可答) |
- GLM LiveMath 正式 v2-full 进化进行中 (S₀ 0.1878 → 待 2 轮结果).

## 口径铁律
1. test106 ≠ select71 ≠ APPS-Plus test2761 — 三套题集绝不混用.
2. LEAF2 +8.18(test106历史) ≠ LEAF2 0.3192(select71 RunF) — 不同 Skill? 同一 Skill 不同测集! 引用须标测集.
3. Flash 探索(6题) ≠ 全量基线 — 仅探索性.
4. DeepSeek-V3.2 ≠ GLM-5.2 ≠ Flash V4.1 — 模型不同.

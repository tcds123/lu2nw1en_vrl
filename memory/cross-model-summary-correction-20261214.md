# 跨模型结果更正 + GLM Routed vs SkillOpt 直比 (2026-12-14)

## 🔴 2026-12-15 二次更正 (用户质疑 "1639 疑为 Soft 误用" → 坐实)
**根因**: `outputs/rq3/glm-5.2/formal_test_20261211/arm_skillopt_test_summary.json` 的 `skill_path`
实指 `_gate_study/glm_arms/soft_traj_v2/run_20261210_142600/best_skill.md` (soft 臂, 2711B, 1640/2765=0.5931),
被下游误当作 "GLM SkillOpt"。真正的 GLM SkillOpt 在 `rq3_test_20261207` (skill_bytes 17598, md5 `4c28dfd6...`,
产物 `skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md`, 1886/2736=0.6893)。
→ 下文"更正2/3"表中的 1639 是 **Soft 臂**, 不是 SkillOpt; 表中 "Routed vs SkillOpt +4.93pp" 实为 **Routed vs Soft**。

**0-API 同集合逐题配对实测 (McNemar exact + bootstrap 5000, seed42)**:
| 配对 | n | hard_rate | Δ(pp) | 95%CI | b/c | p |
|---|---|---|---|---|---|---|
| GLM **SkillOpt(真)** vs S₀ | 2752 | .6864 / .5981 | **+8.83** | [+7.12,+10.54] | 418/175 | 6.6e-24 |
| GLM SkillOpt(真) vs Soft | 2752 | .6864 / .5956 | +9.08 | [+7.34,+10.86] | 458/208 | 1.6e-22 |
| GLM Routed vs S₀ | 2761 | .6429 / .5962 | +4.67 | [+3.04,+6.37] | 341/212 | 4.6e-08 |
| GLM Routed vs **SkillOpt(真)** | 2748 | .6452 / .6874 | **−4.22** | [−5.93,−2.51] | 233/349 | 1.7e-06 |
| GLM Routed vs Soft(误标) | 2761 | .6429 / .5936 | +4.93 | [+3.22,+6.63] | 360/224 | 2.0e-08 |
| GLM Soft vs S₀ | 2765 | .5931 / .5957 | −0.25 | [−1.88,+1.37] | 271/278 | 0.80 |
→ **真实排序 (GLM): SkillOpt(.686) > Routed(.645) > S₀(.596) ≈ Soft(.593)**。
  **Routed 比真 SkillOpt 显著低 −4.22pp** (与旧报反号)。旧结论"Routed > SkillOpt 显著"**撤销**。

**Pro (n≈2672 三组, s0=test_s0_cache / evolved=_recover_20261214 / skillopt=_recover_20261214)**:
| 配对 | n | hard_rate | Δ(pp) | 95%CI | b/c | p |
|---|---|---|---|---|---|---|
| Pro Evolver vs SkillOpt | 2689 | .8033 / .7754 | **+2.79** | [+1.38,+4.20] | 229/154 | 1.5e-04 |
| Pro Evolver vs S₀ | 2673 | .8051 / .7972 | +0.79 | [−0.52,+2.13] | 179/158 | 0.28 (n.s.) |
| Pro SkillOpt vs S₀ | 2688 | .7772 / .7954 | **−1.82** | [−3.27,−0.37] | 169/218 | 0.0146 (显著↓) |
→ Pro 排序: **Evolver(.805) ≈ S₀(.797) > SkillOpt(.777)**。Evolver 胜 SkillOpt 显著;
  Evolver 仅与 S₀ 持平(+0.79, CI 跨 0); SkillOpt **显著低于 S₀**。与下文"更正3"(Evolver +71 / n=2672)方向一致但口径/分母不同
  (旧 2672 为旧合并池;此处为 _recover_20261214 现存缓存, n 略有差)。
> 脚本: 同会话内联 python (load cache → `_state` 同口径 hard → 同集合配对)。

---
## (原 2026-12-14 文本, 其中更正2/3 的 SkillOpt=1639 已被上方更正) 

## ⚠️ 更正 1: 缓存分母口径 (前报口径混用了不同 n)
各臂 n 不同, 早期"全局 hard_rate"用了各自分母 (2765/2761/2726/2694) → 不可直接横比。
**正确口径 = 三臂共同有效题 (common-valid), 逐题配对**, 分子/分母同集合。

## ⚠️ 更正 2: GLM —— 救回/回归贡献 + 补 Routed vs SkillOpt 直比
GLM 正式 test, common-valid n=2761:
| 臂 | hard pass | vs SkillOpt |
|---|---|---|
| S₀ | 1646 | — |
| SkillOpt | 1639 | 基线 |
| **Routed** | **1775** | **+136 = +4.93pp** |

- Routed vs SkillOpt 配对: McNemar b(+routed)=360 / c(+sk)=224, **p=2.0e-8**; bootstrap 95%CI **[+3.26, +6.56]pp**。
- 救回/回归贡献 (以 SkillOpt 为基准): rescue 360/1122=32.1%, regress 224/1639=13.7%, net +136。
- Routed vs S₀: b=341 c=212 p=4.6e-8。
- **GLM 直接比较结论**: Routed 显著优于 SkillOpt **和** S₀ (同向 +~4.9pp), 与 [[formal-test-routed-beats-s0-20261212]] 一致。
  此前"Routed vs SkillOpt"是缺口, 现补齐: Routed > SkillOpt 显著。

## ⚠️ 更正 3: Pro —— 胜负方向 + 分母
Pro common-valid n=**2672** (s0=2694 / evolved=2693 / skillopt=2726 合并后交集):
| 臂 | hard pass |
|---|---|
| S₀ | 2130 |
| **Evolver** | **2151** |
| SkillOpt | 2080 |

- **Evolver vs SkillOpt = +71 (Evolver 胜), McNemar b=223 c=152 p=2.9e-4** (显著)。
- 救回 223/592=37.7% / 回归 152/2080=7.3% (以 SkillOpt 为基准)。**Evolver 回归率远低于 GLM (7.3% vs 13.7%)**。
- 方向更正: Pro 上 **Evolver > SkillOpt 显著** (不是早前模糊的"+2.7pp 不显著"——按共同有效题配对后 p=2.9e-4 显著)。
- 分母注意: 早期 n_hard 用的 2695/2765 等不同池; 此表统一为 2672 共同有效题。

## 关联
[[resguard-gate-and-regression-finding-20261214]] · [[formal-test-routed-beats-s0-20261212]]

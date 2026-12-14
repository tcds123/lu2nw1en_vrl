# 跨模型结果更正 + GLM Routed vs SkillOpt 直比 (2026-12-14)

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

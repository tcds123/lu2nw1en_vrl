# GLM-5.2 · APPS-Plus 跨模型正式实验 (RQ3 B-line, 2026-12-14)

> 独立于 LiveMath 线。这是 APPS-Plus 代码题 (stdin/stdout) 上 GLM-5.2 跨模型技能进化正式配对比较。
> 协议: test=2765 (boltonsplit), k=? (per hard/soft), thinking-off, 16K, GLM-5.2.

## 主结果: Routed vs SkillOpt vs S₀ 配对比较 (n=2761, bootstrap 4000, seed=0)

| 比较 | Δ (配对) | 95% CI | verdict |
|---|---|---|---|
| **routed vs S₀** | **+0.0412** | **[+0.0269, +0.0563]** | **strong (CI>0)** |
| **routed vs soft** | **+0.0409** | **[+0.0266, +0.0555]** | **strong (CI>0)** |
| soft vs S₀ | +0.0003 | [-0.0148, +0.0148] | cross0 (无效) |

绝对均值: S0=0.6507, soft=0.6510, routed=0.6920.

## 结论
- **routed arm 显著优于 S₀ (+4.1pp) 和 soft arm (+4.1pp)**, 95% CI 不跨 0。
- **soft arm 相对 S₀ 无显著效应** (cross0)。
- 这是 GLM 跨模型实验上的**真实正向信号**: routed skill 策略有效, soft 无效。

## 数据来源
- outputs/rq3/glm-5.2/formal_test_20261211/ (soft: arm_skillopt_test_cache.json; routed: routed/arm_skillopt_test_cache.json; S0: test_s0_cache.json)
- 配对比较: paper_results/glm_livemath_rq3/soft_vs_routed_paired.json
- ⚠️ 口径: 软 vs routed 的 skill 均来自 GLM arm 轨迹 (soft_traj_v2 / routed_traj_v2), 非 LiveMath/Flash 结果。

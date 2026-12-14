# GLM Routed 臂显著超 S₀ + 跨模型正式 Test 配对结果 (2026-12-12, 收官 12-14)

## 头条结果
**GLM routed 臂是周末自主推进中唯一显著超过 S₀ 的进化臂**：正式 Test 2761 题
S₀ 0.5962 → routed 0.6429，**Δ=+0.0467，95%CI [+0.030,+0.063] 跨零外，McNemar exact p=4.6e-8**。
rescue 341 / regress 212。S₀-fail 子集净增益 +0.306（救回率 341/1115）。

## 四臂正式 Test 配对总表 (0 API, hard=单测通过, per-item cache 配对)

### GLM-5.2 (S₀=test_s0_cache.json, 2765)
| arm | skill md5 | n | S₀ | arm | Δ | 95%CI | McNemar | resc/reg |
|-----|-----------|---|----|-----|---|-------|---------|----------|
| soft (committed) | b55b174ccb84e3df | 2765 | .5957 | .5931 | -0.0025 n.s. | [-.019,+.014] | p=.80 | 271/278 |
| routed (chain) | 21ea76e3fdc69ebb | 2761 | .5962 | **.6429** | **+0.0467 SIG** | [+.030,+.063] | **p=4.6e-8** | 341/212 |

- routed 缺 4 题 (2726/7091/6692/3844)，cache 内 agent_ok=False=0，连续性可忽略。
- soft done 12-11 18:27；routed done 12-12 02:40（watchdog 60254 自动衔接）。

### Pro (S₀=test_s0_cache_rebuilt_20261211.json, 2728)
| arm | skill md5 | n_common | S₀ | arm | Δ | 95%CI | McNemar | resc/reg |
|-----|-----------|----------|----|-----|---|-------|---------|----------|
| skillopt | 4b054c26ba70484b | 2691 | .7949 | .7759 | **-0.0190 SIG↓** | [-.033,-.005] | p=.011 | 168/219 |
| evolver_iter3 | 06ed548f7126c46b | 2671* | .7978 | .8057 | +0.0079 n.s. | [-.005,+.021] | p=.28 | 180/159 |

- *Evolver 完测中（2673/2765 上报，5xx 重试量大），最终 n 会变；当前 Evolver 略正不显著。
- rebuilt(2728) 与原(2694) 两基线结论一致：SkillOpt 均显著负于 S₀。
- Pro S₀ 仍缺 37 条 api-fail（s0_missing_37_20261211.json），待网关空闲补跑。

## 核心结论 & 算法信号
1. **soft-net 选择口径失败**：GLM soft (-0.25pp n.s.) 与 Pro SkillOpt (-1.9pp SIG↓) 都不超 S₀；
   Pro 甚至显著负（regress 219 > rescue 168）。
2. **routed/hard 选择口径有效**：GLM routed (+4.7pp SIG) 唯一显著正。S₀-fail 上救回率 routed 0.306 > soft 0.242。
3. **门控口径是瓶颈核心**：到底是"全有效对 mean soft delta"选择(soft-net) 还是"hard S₀-fail 上救回"(routed/A_routed)
   决定进化能否净正。→ Stage 4 算法研究主线。

## 三门离线复算 (valc2_soft.json 早期候选, 0 API) — 判定分歧证据
对同一候选，三门在 net 符号上分歧：
| 候选 | hard net | A_net | A_routed mean | A_soft mean | 三门分歧 |
|------|----------|-------|---------------|-------------|----------|
| b6ee11ee | +0 | REJ | +0.192 | +0.023 | A_net 拒 vs 另两门收 |
| 931d957d | +1 | ACC | +0.250 | +0.021 | 三门一致收 |
| 5a3b4728 | +0 | REJ | +0.280 | +0.026 | A_net 拒 vs 另两门收 |
| 5284cf0c | **+5** | ACC | +0.262 | +0.020 | 三门一致收 |

**关键**：hard net=0 的候选（b6ee/5a3b），A_routed/A_soft 均显著正（+0.19~+0.28），
但 A_net 因 rescue==regress 判拒。→ **hard net 符号与 soft/routed 符号系统分歧**：hard net 对
"net=0 但救回不同分布"的候选过于保守。这正是"门控选择噪声"机制的定量证据。

## soft_gate 接受源码机制 (tf_skill_optimizer_appsplus.py:1976)
- gate=soft 判据：`accept ⇔ soft_net > best_soft`（对比 running best，非对比 0；tie 取更短 len）。
- 已提交 run (run_20261210_142600) soft_net 逐轮：iter1 +0.0213 ACC、iter2 +0.0257 ACC、iter3 +0.0198 REJ。
- iter3 被拒**不是**因为 soft_net<0，而是 soft_net 0.0198 < best(iter2) 0.0257 → **低于 running best 而非低于 0**。
  同时 iter3 hard net=+5（最高）但 soft_net 最低 → hard 与 soft 符号分歧的活体案例（与上表一致）。
- expc2_soft.json 经验池 217 条，空经验=0 ✅（无空转）。

## 直接配对结果 (优先级交付物, 2026-12-14 收官)

### Pro: Evolver vs SkillOpt 直接配对 (共同有效 n=2660)
| 对比 | SkillOpt | Evolver | Δ | 95%CI | resc/reg | McNemar |
|------|----------|---------|---|-------|----------|---------|
| Pro 共同集 | 0.7801 | 0.8071 | **+0.0271 SIG** | [+0.0132,+0.0414] | 222/150 | **p=2.2e-4** |
- S₀-fail 子集 n=534: SkillOpt 救回 164 (0.307) → **Evolver 救回 178 (0.333)**，Evolver 多救 14。
- **Evolver 显著胜过 SkillOpt (+2.71pp)**。注意：Evolver 略高于 S₀、SkillOpt 显著低于 S₀，二者差距真实但绝对水平 Evolver 仅 +0.8pp 超 S₀(不显著)。

### GLM: Routed vs Soft 直接配对 (共同有效 n=2761)
| 对比 | Soft | Routed | Δ | 95%CI | resc/reg | McNemar |
|------|------|--------|---|-------|----------|---------|
| GLM 共同集 | 0.5936 | 0.6429 | **+0.0493 SIG** | [+0.0322,+0.0666] | 360/224 | **p=2.0e-8** |
- S₀-fail 子集 n=1115: soft 救回 271 (0.243) → **routed 救回 341 (0.306)**。
- **routed 口径显著胜过 soft 口径 (+4.93pp)**，挽救能力系统性更强。

## 缺失敏感性 (#202 缓存复用核实)
- 缓存 S₀ 全部为合法复用 (GLM test_s0 mtime 12-11 13:52, 2765 完整; Pro rebuilt 12-11 18:13 从 calls 重建 2728)。
- 缺口全是「臂缺题」(非臂多/坏题)：GLM soft miss=0, routed miss=4 (2726/7091/6692/3844); Pro skillopt miss=37, evolver miss=57 (只少不多)。
- 配对集取交集，缺失不引入选择偏差；两侧 agent_ok 均 True 计入。结论稳健。

## 关联
[[weekend-autopilot-20261211]] · [[glm-formal-test-20261211]] · [[pro-test-reflush-201-20261211]]

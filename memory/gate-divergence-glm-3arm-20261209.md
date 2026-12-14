# 门控首次晋升分歧 (0-API, 12-09)

裁决 12-09 第2/3条核心结论。产物: `outputs/rq3/_gate_study/glm_arms/glm_three_arm_trajectory.json`; 报告 `docs/xmodel_gate_unified_report_20261209.md` §3.2/§4/§5.2b。

## 结论 (推翻旧报告 "routed≈net_gate 等价" / "净在±7题内→换门控无效")

1. **两门只在 g=0 (候选在 S₀-pass 题从不退步) 时代数等价。** g 持续 6–7% (Pro 24/390, GLM 40/207)? → 真实候选下两门给出**不同晋升判定**。
2. **Pro 181351 iter1 首次分歧**: 同冻结候选 rescue=25 / regress=24 → net=−1 **拒绝**; routed Δ=25/96=+26pp **接受** (24 题回归对它结构不可见)。
3. **GLM 三臂 0-API 预判** (run 20261207_012501, 同候选逐步复算):

| iter | rescue | regress | A_net | A_routed | A_soft |
|---|---|---|---|---|---|
| 1 | 33 | 40 | 拒 (−7) | 接受 (+23pp) | 拒 (−1.5) |
| 2 | 38 | 39 | 拒 (−1) | 接受 (+30pp) | 接受 (+0.9) |
| 3 | 34 | 34 | 拒 (0) | 拒 | 接受 (+1.5) |

→ **iter1 即分叉**: routed 每轮恒 ACCEPT (回归盲), soft 与 net iter1 同拒、iter2 起 soft 接受。

## 报告勘误
- §4 反对1 "净收益±7题内→门控无区分力" **撤回** (不同候选的独立 net≠同候选换门判定)。
- §4 反对5 "改变观测量而非判定阈值" **撤回** (改变观测量恰恰改变准入集合)。
- §3.2 旧 "routed≈net 等价" 推翻, 换为两口径精确定义 + 首次分歧证据。

## 由此决定的因果实验 (裁决第3条, 授权内)
- GLM 优先, 三臂 A_net/A_routed/A_soft **复用共同候选与搜索前缀**, 仅真实分歧后开独立轨迹。
- A_routed 从 iter1 分叉起开 (≈1800 调用); A_soft 从 iter2 起 (≈1200, 可缓); Pro A_routed 0-API 先判。M1–M4 关闭。
- 合计增量 ≈3000–3600 调用。

## 执行进展 (12-09 下午, 授权内)
- **Pro 基线 S₀ 控制**: PID 92714 `xmodel_s0_control_pro.py` (val 394 + test 2765) 运行中 → 供 A_routed 判定用的 Pro S₀ 缓存。
- **GLM 三臂 forward 可复现性**: #197 — net run `run_20261207_012501` **只落 val 产物, 未落训练题 id**; covering 切题与净判据在 forward **前**, 无法从盘上逐字节核对候选来源。写 `scripts/xmodel_glm_arm_traj.py`, 含 `--dry`(0 API 预算预演) / `--consistency`(1 call: 在复刻 forward 上合成 S_new 对比 skill_iter1.md)。**未通过 consistency 前, 三臂对 net run 是三条独立 forward, 而非严格"同候选"**。已在 docs/phase2_issues_20261209.md #197 记录, 因果结论须显式声明此局限。
- **LiveMath 共同配对**: 旧 PID 93224 在 S₀ k3 后 `NameError: S0` 崩溃 (#198, 浪费 300 calls); 已修 (键名 `out['s0']` + **逐 pass 落盘 `s0_raw_k3.json` 断点续跑**), 重启 PID 1994 (`livemath_common_paired_20261209_150149`)。

## 在跑 (不 hot-edit)
- 74615 Pro frozen iter2 eval_net
- 92714 Pro S₀ 无 skill 控制 val+test
- 18140 Pro A_routed (frozen_routed, 2939c)
- 1994 LiveMath 共同 S₀ k=3 配对 (替代死掉的 93224)

## 12:30 更新 — 启动闸门 0/API 就绪 (0 新 forward; 3 compose 调用)
- **闸1 一致性**: `--consistency` 改为 `extract_experiences` + topic 余弦 (逐字串对 compose 温度0.3 无效)。最终 `new→pool 0.50 ≥ ref→pool 0.417` → `forward_input_structural_ok__compose_stochastic`。per-item forward 盘上无存档 → 仅间接检验, 非逐字节 (#197)。
- **闸2 隔离**: train S₀-fail 326, iter1 取 70 (确定性); train∩val id = **0** (隔离成立)。原"≥60 交集"判据口径错 — 正是隔离才该为 0。
- **闸3 缓存/续跑**: 已实现 `exp_cache_{arm}.json` (键含 exp-pool md5) + `val_cache_{arm}.json` (键含 skill md5); dry 通过。
- **闸4 stall**: 启动时 30min 看门狗。
- 三臂预算不再重复: 见 `docs/glm_gate_causal_budget_20261209.md` §3 (≈2460–2700 calls)。**等 §9 决定 (A/B, 并发, soft★) 再发 API**。

## 12-10 14:40 — GLM 实跑 iter1 (软臂, compose 修复后首轮)
前置修复: #203 流补丁静默跳过 / #204 空经验入缓存 / #205 compose 喂错池(用上轮input而非本轮merged) → iter1 曾产出==S₀ 空转。三处均已修 (见 `docs/phase2_issues_202611.md`)。
**串行 launcher** `/tmp/glm_bline_launch2.sh`: soft→routed 各3轮; 软臂 PID 44182, run_20261210_142600。forward 缓存 77 条保留 (只重做 compose+val)。

软臂 iter1 实测 (真进化, 非 S₀ 噪声):
- parent S₀ `3a1d3d4cd343`(1796c) → S_new `6dfb8bb70087` **2351c** ✅
- exp_pool 0→9591c (forward 真实蒸馏)
- soft_net=+0.0213; rescue=35 regress=34 net=+1; mean_delta +0.0213 (n=130)
- **accepted=True** (基于真实候选)
- iter2 以 exp_pool=9591c 启动

注意与上面 0-API 预判 (iter1 软门拒、routed 接受) 的差异: 实跑软门 iter1 **接受**。原因: 预判基于 net run 旧候选, 实跑是独立 forward 轨迹 (tier_match=False → A_net 非严格受控对照), 候选不同故门判不同 — 符合 #205-验证 与 frozen-check 设计。

## 12-10 iter1 同步三口径 (同一候选 6dfb8bb70087, 离线, 0-API)
用软臂 iter1 实际候选的逐题 `per_item` (n=337 有效对, S₀-fail 130) 同步复算三门, 不 spawn 调用:
| 门 | 计算 | 判定 |
|---|---|---|
| A_net | rescue 35 − regress 34 = +1 | **ACCEPT** (net>0) |
| A_routed | Δ=+0.2692 (n=130) | ACCEPT |
| A_soft | mean=+0.0030 (n=337) | ACCEPT |
soft★: unsigned=signed=0.2692 (仅诊断)。
**结论**: 本轮 hard net=+1>0 → **相同候选下 net_gate 同样会 ACCEPT**。iter1 "晋升" 不能归因于 Soft 门; +1 只是单题翻转的净差。三门在 iter1 同向 ACCEPT, 非分歧点。分歧须看 iter2/iter3 (rescue/regress 拉开后)。
口径注: runtime 软门日志 mean_delta=+0.0213 是 n=130 S₀-fail 子集口径; A_soft 定义(全 337 有效对)为 +0.0030, 两者分母不同, 不矛盾。

# Stage 4 算法瓶颈新发现 + A_resguard 门控实现 (2026-12-14)

## 🔑 核心新发现: 进化收益胜负在「救回率」, 不在「回归率」

用 GLM 正式 Test 逐题实测拆解完成臂的 rescue/regress 率 (hard=单测通过):

| 臂 | n_s0pass | regress率 | n_s0fail | rescue率 | net |
|----|----------|-----------|----------|----------|-----|
| routed | 1646 | **12.9%** (212) | 1115 | **30.6%** (341) | +129 |
| soft   | 1647 | **16.9%** (278) | 1118 | **24.2%** (271) | −7 |

**结论修正** (推翻早期"soft 因回归高而败"假设):
- 两臂回归率**相近且都非零** (routed 12.9%, soft 16.9%) — 都真实在破坏 S0-pass 题。
- 胜负**几乎全在 S₀-fail 救回率**: routed 30.6% ≫ soft 24.2% (+6.4pp 救回差)。
- net = rescue − regress: routed +129 / soft −7。回归是次要对冲项, 救回是主导项。
- **这解释了为何 routed 显著正 (+4.9pp)、soft 不显著**: 不是 soft 回归太多, 是 soft 救回不足。

## val 回归率被证实是真的 (非噪声)
valc2_soft 4 候选在全 val (337 有效对) 的回归率 **11.1%–18.4%, 95%CI 下界全部 >0** (显著)。与 test 上 12.9-16.9% 一致 → **val 回归信号真实可迁移**, 不是小样本噪声。

## ⚠️ 由此引出的门控设计约束
- 早期担忧 "routed 在 val 上回归盲" **部分成立**: routed 集只评 S₀-fail, 结构性看不到 S0-pass 回归。
- **但 tok tau=0 的严格回归保护会误杀全部救回型候选**: 连 Test 上 +4.9pp 的 routed(12.9%回归)都过不了 tau=0。→ 回归保护须设**相对上限**(可容忍 12-15%), 主序仍是救回率。

## A_resguard 门控 (已实现 + mock 验证, scripts/resguard_gate.py)
设计目标 — 修 A_net 的"净和对消"与 routed 的"回归盲":
```
rescue_frac  = rescued / n_s0fail      # S0-fail 救回比例 (主信号)
regress_frac = regressed / n_s0pass     # S0-pass 回归比例 (硬约束)
accept ⇔ rescue_frac > best AND regress_frac <= tau ; tie→更短skill
```
- **区别于 A_net**: 救回/回归分离, 回归是一票否决上限, 不参与净和对消。
- **区别于 routed**: 全 val 评估 → 回归真实可观测 (S0-pass 也跑候选)。
- 5 个边界 mock 全过; 关键用例: net=+1 但 regress>tau → A_resguard 否决 (A_net 会误 ACC)。
- 4 个真实候选在 tau=0 全拒 (因 val 回归 11-18%); tau 扫描: tau=0.13 时 1/4 收, tau=0.17 时 3/4 收。

## 局限 & 下一步
- 历史三轮候选的**逐题 val 评分未落盘** (routed_set 只存题号), 无法离线做 A_resguard 反事实选择对历史轨迹重判。
- 故 A_resguard 的**选择效果**须在下阶段实验实测验证 (val→test 一致性), 不能仅靠离线 mock。
- tau 取值需在 **val** 上调 (不得用 test), 做 {0.10, 0.13, 0.15, 0.17} 消融。

## P1a 生产接入完成 (2026-12-14, 0 API)
- 在 `tf_skill_optimizer_appsplus.py` 加入 `_gate_mode == "resguard"` 分支 (复用 eval_net 整 val per_item) +
  `--resguard_tau` 参数 (默认 None=OFF, 行为字节不变; TF_GATE_MODE=resguard 但缺 tau → SystemExit 防静默误配)。
  分支同调 `scripts/resguard_gate.compute_resguard_stats / resguard_decision` (单源, 防漂移)。
- 父本比较: accept → best_net 持久化 {rescue_frac, regress_frac, tau}; 逐轮打印/落盘 cand vs parent(best);
  resume 经 best_net 自动继承父本态。逐题明细照旧落 net_val_iter{t}.jsonl。
- 单测 `test_resguard_gate_integration.py` 9/9 过: (a)回归上限否决高救回 + 边界 tau; (b)救回驱动 vs 净和对消;
  (c)父本比较 keep/tie-短/链式推进; (d)infra 双侧排除 + OFF 解析不变量。
- **tau 扫描 (valc2 4 候选, 父本推进)** — tau 是回归-救回权衡的单一旋钮:
  - tau≤0.15: 仅收 b6ee (rescue 0.18 / reg 0.11) —— 避回归但丢掉最高救回候选。
  - tau≥0.17: 收 5284 (rescue 0.31 / reg 0.17) —— 与 A_net / routed(回归盲) 选同一候选。
  - 翻转点 ~0.16。**正式 Test 发现胜负在救回率(routed 30.6% vs soft 24.2%), 支持 tau≈0.17 而非 0.13**。
  - 推论: tau 过紧(0.13)会把 routed 型高救回候选全部误杀 → 退化成保守低救回臂。tau 须在 val 上做
    {0.13,0.15,0.17} 消融定档 (不得用 test), P1b 受控对照即在 val395 上比较 A_resguard(tau 定档) vs routed。

## 关联
[[formal-test-routed-beats-s0-20261212]] · [[weekend-autopilot-20261211]] · [[next-items-20261214]]

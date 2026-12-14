# P1b — A_resguard 生产接入验证 + 证据闭环 (2026-12-14, 渐进进行中)

## 背景 / 为什么不是"直接跑新单轮"
审查键问题: **A_resguard 是否真的比 net 降回归?** 生产 Pro netgate run
(`xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036`) 已给关键线索:
- 原 log 报 iter1 net=**−210** rescue=11 regress=**221**, iter2 net=−221 rescue=10 regress=231。

## 🔑 关键发现 1: 那 221/231 个"回归"几乎全是 **wall-clock 崩溃误计**, 不是真回归
逐题复核该 run 的 net_val_iter{1,2}.jsonl (val390, S₀-pass 子集):
- iter1: S₀-pass 题候选中 **212/212 全是 `wall-clock-timeout`** (cand_agent_ok=False), 真回归
  (cand_ok & cand_fail) 仅 **9** 题。
- iter2: crash=**224**, 真回归仅 **7** 题（⚠️ 此为基于 per_item 内已落盘非崩溃题的估计；下方**实测单侧复核**得真回归=**17**题 / preserved=205 / infra=2，以实测为准）。- iter3: 只有 1 crash, 真回归 **24**。
=> net _gate 把 infra 崩溃**保守计入回归** (`eval_net`: agent_ok=False → 计 regress), 导致 net=−210。
   **A_resguard (本会话 `p1b_paired_ab.py` 的 `cand_status=_state(...) if agent_ok else None`) 对 infra
   返 None → 不计回归**。所以 A_resguard 在**真实回归口径**下, 这 2 轮的 net 实际是 **+2 / +3**, 不是 −210/−221。

## 🔑 关键发现 2: 0-API 同缓存 A/B (scripts/p1b_paired_ab.py) — 三门控在冻结候选上选**同一迭代**
同一批冻结候选 (不重生成, 非 oracle 组合), 各门控按己逻辑选择:
| 门控 | 选择 | iter3 证据 |
|---|---|---|
| net (infra=回归) | iter3 | 原生产迭代 |
| routed (回归盲) | iter3 | rescue_frac 0.297/0.278/0.315 |
| A_resguard τ∈{0.13,0.15,0.17} | iter3 | regress_frac(真)=0.110/0.100/0.082 全 ≤τ |

- **干净 S₀ 缓存 vs endogenous 缓存, S₀ 状态逐题 diff=0** → 之前的"缓存脏"担忧在这条 netgate run **不成立**
  (残留 issue #152 的 65/99 是早期口径), A_endogenous ≡ B_clean_s0 输出完全一致。
- 三门控选**同一** iter → 在**这条真实 run**上 net vs A_resguard 的选择差异不显 (都被 iter3 的 +5 净收益吸引);
  A_resguard 的真实价值在 **rollout 更不稳定的 run** (大量真回归) 与 **net 把 infra 当回归** 时被 A_resguard 纠正。

## 🔑 关键发现 3: iter3 **Pareto 支配** iter1/iter2 → τ 在本 run **不 binding** (τ 定档的安全侧证据)
逐轮 (真实回归口径) rescue_frac / regress_frac:
| iter | rescue_frac | regress_frac(真) |
|---|---|---|
| 1 | 0.297 | 0.110 |
| 2 | 0.278 | 0.100 |
| 3 | **0.315 (最高)** | **0.082 (最低)** |
iter3 同时**救回最多且回归最少** → 三门控各自逻辑都指向 iter3, τ∈{0.13,0.15,0.17} 全放行 (0.082 ≪ 0.13)。
=> 本 run 上 **τ 默认非 binding, 无过度收紧风险**。τ 仅在 "更高 rescue 但 regress>τ" 的候选出现时才改变裁决,
   即 A_resguard 设计目标场景 (noisy rollout 多真回归), 而非本 run。τ 取值 (0.13/0.15/0.17) 在本 run 不可分辨。

## 🔧 复核首跑全 401 (PID 38160 白跑 2h45m) → 根因=import 顺序, 已修 (Issue #209)
首跑 224 题**全 agent_ok=False/pass_rate=-3** = HTTP 401。根因非 role 前缀, 而是 **`TARGET_CONFIG.api_key`
在 `import skillopt.model` 时冻结**: 原 `_inject_pro()` 在 import **之后**才设 `os.environ['QWEN_CHAT_API_KEY']`,
单例已冻结为空 → 每次 401。修: 把注入前移到 import **之前** (模块级)。修后 py-spy 见 worker 在 `ssl.recv_into`
真实等流式、0 个 401。修复版 PID 78351 重跑 (grep 401=0, 题号真实轮转, 但吞吐 ~3 题/min, 预计 ~75min)。

## ✅ iter2 单侧复核完成 (224 题, PID 78351, 16:57 自然结束)
`scripts/p1b_rollback_eval.py --iter 2 --infra_retries 2` 对 iter2 的 224 个崩溃题用**同一冻结 skill**
单侧重评 → `outputs/rq3/p1b_recover_20261214/rollback_iter2_fixed.json`。
- **agent_ok=222/224**（2 题 7330/3416 网关在 `getresponse._read_status` 半开停滞 → 派生墙钟 2400s 兜底判 infra,
  不计入分母, 遵循"不强行重试"）；其余 222 有效题: **preserved(pass)=205 / 真回归(fail)=17**, McNemar(b=205,c=17) p=3.75e-42。
- => 原 net 口径的 224 "崩溃=回归" 实为 **205 真pass + 17 真回归 + 2 infra**。真回归极少, 再次印证 infra 误计是真问题。

## ✅ 离线合并 + 三门判定完成 → **三门一致选 iter3 → A_resguard 无独立收益证据, P1 诊断结束**
产物: `merge_verdict_iter2.json`; 独立派生产物 `net_val_iter2_merged.jsonl` (原始 `net_val_iter2.jsonl` 未改动)。
仅覆盖复核覆盖的 224 题 (全部覆盖, 缺失=0), 未触及其他题; 仅替换"明确恢复"的 infra 记录。
统一 valid_ids (n=390) 同题集逐轮 (复核后真实值):
| iter | net(infra排除) | net(infra计入) | rescue | regress | rescue_frac | regress_frac |
|---|---|---|---|---|---|---|
| 1 | +2 | −210 | 11 | 9 | 0.297 | 0.110 |
| 2 (复核) | **−14** | −16 | 10 | 24 | 0.278 | 0.082 |
| 3 | **+5** | +4 | 29 | 24 | **0.315** | **0.082** |
- 三门控全部选 **iter3**：net(infra排除)=3 / net(infra计入)=3 / routed=3 / A_resguard τ∈{0.13,0.15,0.17}=3；
  缺失敏感性两界 (sens_best/worst) 下 τ 仍全部=3。iter3 rescue_frac 最高、regress_frac 并列最低 → 仍 Pareto 友好。
- **裁决**: 三门仍选 iter3 → **A_resguard 在本 run 上无独立收益证据** (被 iter3 的净收益吸引, 与 net 同结论)。
  τ∈{0.13,0.15,0.17} 不可分辨、非 binding。**结束本轮 P1 诊断, 不再扫描阈值**。A_resguard 的价值仅在
  "net 把 infra 当回归 + noisy rollout 多真回归" 的场景显现, 本 run 无此场景 → 不在本 run 找证据。
- 修复: `scripts/p1b_merge_recovery.py:159` 原 `json.load(open(...) if abs else join(...))` 三元丢了 `open()`
  (relative 路径传 str 给 json.load 报 `'str' has no attribute read`) → 已改为先算 path 再 `open`。

## P2 候选多样性 (并行, 0 API 已就绪)
`scripts/p2_build_candidates.py` — 同父本 S₀、同训练池、同 g/预算, **N 个不同演化视角各产 1 候选**
(C1 完整全重合成 / C2 完整+批次错位 / C3 v2 证据锚定 / C4 v2+错位)。对比"单次 evolution 的 4 冗余候选"
(valc2 两两 Jaccard 0.28, 独特贡献 39%): 本设计把多样性放到**候选层** (完整 skill, ~2.6M token/run)
而非单次内部 4 变体 (4.5M/re-run)。A_resguard 从候选集裁决 = 非 oracle 组合。单测 5/5 过。
**支付验证暂缓, 待 P1b 证据稳后再决定是否启动**。

## 文件
- `scripts/p1b_paired_ab.py` — 0-API 同缓存三门控 A/B (跑通)
- `scripts/p1b_rollback_eval.py` — 单侧崩溃复核 (✅ 完成, rollback_iter2_fixed.json)
- `scripts/p1b_merge_recovery.py` — 离线合并复核 → 三门/τ 重选 (✅ 完成, merge_verdict_iter2.json)
- `scripts/p2_build_candidates.py` — 候选多样性 builder (未启动, 付费)
- `tf_skill_optimizer_appsplus.py` — device: `TF_CAPTURE_CAND_CODE` 钩子 (默认 OFF, 字节不变); iter done checkpoint 追加 `per_item_agg`

## 关联
[[resguard-gate-and-regression-finding-20261214]] · [[p2-candidate-diversity-20261214]] · [[cross-model-summary-correction-20261214]]

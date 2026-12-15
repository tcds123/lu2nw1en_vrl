# Pro 门控因果三臂: A_net / A_routed / A_soft (12-09, 裁决 2/3)

裁决 12-09 第2条: "routed≈net 形式相似"**≠**"晋升行为等价" → 需在 Pro 上核实**真实**路由行为与首次晋升分歧。第3条: 门控因果优先 GLM, Pro 先做 0-API 判定。本文件记录 Pro 侧可做部分。

## 同一冻结候选 (裁决第1条: 原始优先)
iter2 冻结候选 = `pro_restart_174036_recompose/iter2/skill_iter2.md` (**2939c**, frozen 原样, `RECOMPOSE_MODE=frozen` 写出)。这是**原始冻结候选**, 与 recompose 合成的 (若做 iter2 RK 复算会得 2376c, **不同文本**) 严格区分。三臂必须共用**同一 2939c**。

## S₀ 基座 (已核实, 修正 §6 残留措辞)
- 正式基座 = `_cache_work/s0_cache_val_d5_pro.json` (394 题): **hard 294 / 软分和 310.83→311 / 有效 390 / 4 infra**。与 §3.7 一致。`eval_net` 用的 s0_status 即 `_state(pass_rate>=1)=hard=294`。
- ⚠️ **可复用 raw 只有 iter1 的 390 行** (`iter1/net_val_iter1.jsonl`, eval_net 自身产出)。**iter2 无 salvage 产物** (`_salvage_iter2` 不存在 — 早期摘要误记)。因此 iter2 任何 net/routed/soft 臂都需对候选实跑。

## 三臂的 API 成本 (同一 2939c 候选)
| 臂 | 方法 | 需跑的题 | 调用 ≈ |
|---|---|---|---|
| A_net | `eval_net` 全 390 候选直跑 | 390 | 390 |
| A_routed | `eval_on_routed` 仅 S₀-fail (`hard==0`, 96 题) | 96 | 96 |
| A_soft | 与 A_net **同一批**逐题结果 → 0-API 重算 (soft = mean(cand−s0)) | 0 | 0 |

→ A_soft 不额外烧 API: net 的逐题 (cand_pass_rate, s0_pass_rate) 直接给出 soft。**A_net/A_routed 可并行** (不同 API 端点压力)。

## 预期分歧 (GLM 三臂 0-API 的 Pro 类比)
- routed 对 S₀-pass 题**复用 cache 不调候选** → 回归结构性不可见。只要 2939c 候选在 S₀-pass 题上出现回归 (Pro iter1 已有 33 例 regress), A_routed 必高估、A_net 必更保守。
- 这是"真实路由 vs 真实净收益"的**同候选**对照, 不依赖 forward 复现 (候选是冻结文件) → 比 GLM 三臂更干净 (GLM 受 #197 forward 不可复现限制)。

## 落盘 / 在跑
- A_routed: **PID 18140**, `RECOMPOSE_MODE=frozen_routed python scripts/xmodel_pro_recovery_recompose.py --iters 2`, 日志 `outputs/rq3/_recovery/pro_frozen_routed_iter2.log` → `iter2/net_val_iter2.jsonl` + `iter2/iter2_state.json`。
- A_net: **PID 74615** (frozen, 2939c, eval_net 全 390) → 同目录 `iter2/net_val_iter2.jsonl`。**与 18140 写同名文件冲突** → 74615 结束后 A_routed 结果须先备份再被覆盖 (或拷到 `iter2_routed/`)。⚠️ 启动顺序已串行 (18140 后起), 但两进程都用 `--iters 2` 会重复评 iter1 (浪费 ~390 calls); 已知, 不 hot-edit 去改。
- A_soft: 待 A_net 逐题落盘后 0-API 算。

## iter1 三臂结果 (已可得, 同一 recomposed 2732c 候选 / S₀ 294-pass base)
| 臂 | 量 | 值 | 判定 (accept 规则: net: net>0 or (net==0 and shorter); routed: Δ>0; soft: soft>0) |
|---|---|---|---|
| A_net | rescue 30 / regress 33 | **net=−3** | 拒 (无 best → 拒) |
| A_soft | mean(cand−s0) over 384 valid | **−0.0135** | 拒 |
| A_routed | routed mean − S₀ = 0.8650−0.7970; S₀-fail 子集 Δ +0.2760 (vs 96) | **+0.0679 (全 390)** | **接受** (回归结构性不可见) |

**首次真实分歧 = iter1**: A_routed 晋升那个 A_net/A_soft 都拒的候选 — 与 GLM iter1 分叉**方向一致**(routed 盲于回归 → 恒更宽松)。`pro_iter1_routed_offline.json` (0-API, 从 net 逐题 recon: S₀-pass 复用 cache, S₀-fail 取 keep_better(S₀,cand))。
- 这是 **0-API 真实评价**: net 的逐题已含候选在 S₀-fail 题的结果, routed 的 keep_better 对该子集与原 eval_on_routed **逐题等价**; S₀-pass 题 routed 直接复用 S₀ (与候选无关) → 故 18140 实跑 A_routed 只用于**验证**这一 offline 等值, 不是唯一来源。
- soft 方向已核: 0.0 / 0.33 / 0.67 / 1.0 各 n=2 → 同一 `_state` 混合过滤比会引入 +0.0017 偏差, 故 soft 用 **numeric mean** (n=384), 不用 `_state`, 避免稀疏假象。

## 处理 74615 的双 iter 浪费
74615 是 `--iters 2` 会**再评 iter1** (已评过, net=−3)。这是已付出的重复成本; 不再重启。A_routed (18140) 同理会评 iter1 routed (~154 S₀-fail 调) — 留作 A_routed iter1 参考 (Pro 首次分歧点候选即 iter1)。

## 更新 (16:20): 18140 死亡 → A_routed 改 0-API 重构; 74615 半成品重评 (Issue #199)
- **18140 (A_routed 真实轨迹)** 自 15:10 起零输出、零 API → 进程已不在, 但不留任何产物。**放弃真实轨迹 A_routed**, 改用 `/tmp/pro_iter2_routed_offline.py` 从 74615 逐题 net 做 0-API 等值重构 (iter1 已证明 offline keep_better 与 eval_on_routed 逐题等价, 见上)。报告须标注"离线重构"。
- **74615** forward 落盘的 `net_val_iter2.jsonl` 有 288/394 行 `cand_agent_ok=false` (284 wall-clock + 4 no_candidate_result), salvage 将其当 infra 整批重评。当前处于重评第 2 批 (1/6)。**问题**: 若两批采样口径不同 (前 106 题来自第 1 批), 最终 net 是"混合批"; 需在记录时标注并优先用配对口径 (S₀ 缓存对每个 id kb/状态一致)。
- **两路并发共享 aimpapi 链路**: LiveMath 48min 仅 1300 请求 (~0.45 RPS), 远低于 28RPM 理论 → 并发争用是长尾主因。18140 释放后预期 74615 加速。
- **预算**: A_net 真实消耗 ≈ 106 (第1批) + 288 (重评) ≈ 394 calls, 与理论 390 基本持平 (未额外浪费; 只是重复了 106)。总闸 budget_guard 不含本次 run (脚本内自带 wall)、故未计入。

## iter2 三臂结果 (16:38, 同一 2939c 冻结候选 / S₀ 294-pass 基座, valid=390)
| 臂 | 量 | 值 | 判定 (accept 规则同 iter1) |
|---|---|---|---|
| A_net | rescue 31 / regress 29 (28 hard + 1 uncertain) | **net=+2** (net_matched=+3, gate 用 net=+2) | **晋升** (net>0) |
| A_soft | mean(cand−s0) over 386 valid | **+0.0035** | **晋升** (soft>0; 仅超 0 一点点) |
| A_routed | S₀-pass 复用 + S₀-fail keep_better; 全 390 routed_mean 0.8654 vs S₀ 0.7970 | **Δ=+0.0684** (S₀-fail 子集 +0.2778/96) | **晋升** (Δ>0, 回归不可见) |

**与 iter1 的差异**: iter1 首次分歧 (routed 独晋升, net/soft 拒); **iter2 三臂同向晋升**, 但量级差 34 倍: routed 报 +0.068 的正位移, net 只承认 +2 题净、soft 只有 +0.0035。→ "routed≈net 形式相似" 但**晋升后行为不等价**: routed 以 routed-mean 为晋升依据, 会持续把"回归恰好被 net 抵消"的候选当成强候选; net/soft 在边界处只给弱支持。**首次真实分歧点从 iter1 移到"边界弱支持"**, 这恰是裁决第2条关心的问题。
- A_routed 为 **0-API 离线重构** (`outputs/rq3/_gate_study/pro_iter2_routed_offline.json`), 非真实轨迹; 其 routed_pool 用 S₀ cache hard==0 判定 (100 题, 其中 4 题 infra 被 net 计入 cand_infra, 故 S₀-fail 有效 96)。
- **pre-registered 口径 vs 数据的注记**: 候选含 4 个 `exception: Qwen chat call failed after 5 retries` (7330/4977/5551/2513) 与 4 个 no_candidate_result。按引擎口径计 cand_infra=4 且 regress(requested pass_rate=-3 的 7330 计为 regress_uncertain) → 若这 4 个 exception 全部是 infra 而非真实失败, net 可上浮至 **+6**; 若是真实失败则 net=+2 已乐观。**不重跑**, 按引擎口径记录 net=+2, 把 +6 写为"infra 敏感性上界"。
- 混合批注记: 前 106 题来自提前落盘的第 1 批, 其余带重评; 同一 S₀ cache, 但 cand 侧两次独立采样, 存在评测噪声; s0 mean 0.712 vs 0.829 的批内分布差提示不能把 284 题 wall 解释为难度。
- format_arbitrage 诊断: fa_net=+12, algo_net=+21, al_regress=10, fa_regress=19 (state json)。
- **A_soft 在引擎里是真实晋升判据** (TF_GATE_MODE=soft 时用 soft_net 与 best soft 比, 见 engines L1964), 此表复用 net 逐题 0-API 计算, 与真实 soft 门控逐题等价。

## 18:00 更新: S₀ 基线不稳定 (Issue #202) — 三臂 iter2 结论的 S₀ 敏感性 (0 API)

**动机**: s0_control_pro (92714) 今日新采 val 与正式基座逐题 hard 翻转 **46/394 (12%)** → 检查 iter2 三臂结论对"用哪份 S₀"是否稳健。

| 口径 (iter2, 同一 2939c 候选) | 正式基座 (390/311) | 今日控制 S₀ (382/302) |
|---|---|---|
| A_net (rescue−regress) | +2 | **+5** (rescue 30 / regress 25→etc) |
| A_soft (mean cand−S₀) | +0.0035 | **+0.0158** |
| A_routed (routed−S₀ mean, 全 val) | +0.0684 | **+0.0759** |

**方向不变**: 三臂都 晋升, 且 routed 量级 ≫ net/soft 的量级不变; 分歧结构 (routed 对回归盲、net 边界弱) 稳健。
**量级移动**: net 从 +2 到 +5 是**同一候选在另一份 S₀ 采样下的不同 net** → **单次 S₀ 采样下 net 的绝对值不可作为"win by 2 items"的证据**, 与 LiveMath k1≈抛硬币一致。
**处置**:
1. 报告须显式写: iter2 A_net=+2 是**单批 S₀** 下值; 跨批 S₀ 重采后 +5; 因此 **net 的"是否 >0"方向稳健, "多大"不稳**。
2. 三臂比较的"胜者"如需 CI, 必须用同批 k≥3 S₀, 单次采样 CI 会低估。
3. 不据此改 A_net 判定为"晋升" — 因为原有运行日志里 iter2 的 A_net 值已是 +2, 规则 net>0 → 晋升, 新版 +5 也晋升 → 结论一致。
4. 但 routed 的"胜 routed×34"仍应是 "routed 产出大幅正位移" 视作 routed 的**假设选择偏差**, 不是 routed 比 net 更准。

**在跑**: 92714 进入 test split (2765 题) 阶段, 预计 30–60min; test 结果仅供持有, 不参与候选选择 (用户约束)。

## 2026-12-09 晚 — GLM B 线 harness 状态 (Task #10)

`scripts/xmodel_glm_arm_traj.py` 已升级 (0-API 验证通过, `--dry` 正常工作):
- **身份完整缓存键**: `_exp_key` 含 arm/t/id/qhash/S₀ md5/引擎协议(含 engine_sha)/endpoint+model/max_tokens/g/温度表/num_exp/经验池 md5; `_val_key` 含 arm/S_new md5/val S₀ md5/端点/模型/engine_sha。旧 bootstrap 缓存 (`expc_*/valc_*`) 不再读, 新写 `expc2_{arm}.json` / `valc2_{arm}.json`。
- **血缘**: 每臂 `manifest.json` (model/endpoint/env 非密钥/split/S₀ 哈希/train_n/g/iters/max_pool/num_exp/温度表/gate 阈值/引擎协议/切题 seed) + `iter{t}_state.json` (input_committed/output_committed/input_experience_pool_md5/S_new_md5/accepted/scalars/forward.candidates[id+exp_cache_key+parent_skill_md5+input_pool_md5]) + `lineage.json` + 逐题 `{arm}_evalnet_iter{t}.jsonl` + `routed_set_iter{t}_*.json` (routed 集合指纹)。
- **soft★ 离线诊断**: 每轮用 eval_net 逐题算 `mean max(0,c−s0)` on S₀-fail, 记入 `softstar_offline_history`; 不作晋升门。
- **分歧感知**: iter1 三臂同 S₀/同 forward; routed 在 iter1 即接受 (Δ+0.231), net/soft 拒 → first_divergence=iter1; 之后各臂独立 committed。
- **串行/防挂**: flock 锁 + 30min 无进展 watchdog (`STALLED.txt` + exit 97); run 目录 `*_traj_v2/run_<ts>/`。
- 引擎接口修正: `rollout_group` 实际返回 `(qid, variants)` 二元组。

**未启动 paid run**: PID 92714 (`xmodel_s0_control_pro.py --splits val,test --workers 8`) 仍在跑 (val 394 完成, test 进行中) — 遵守"实验间串行, 避免网关切竞争"。待其退出后按 `--arm soft` → `--arm routed` 串行启动 (B 线是 A_routed=iter1 accept, 但 forward 与 net 完全相同, 三臂均需各自 forward; 估算 ~1470 calls/arm)。

## 晚补: 46/394 口径更正 + routed 敏感性 (2026-12-09, 0 API, `scripts/xmodel_s0_flip_and_routed_sensitivity.py`)

- **46/380 (12.1%)** 才是正确口径 (双方均合法的 380 题上的 hard 状态翻转); 全文 "46/394" 的 14 题是 infra 不可比。46 是**逐题翻转率**, 不是 net ±12 题。
- 换 S₀ 基线 (候选固定 iter2): soft_net +0.0220(base)→+0.0444(control), soft★ +0.2407→+0.2632 — 方向不变, 量级移动。
- routed 集合 base↔control: Jaccard 0.55 (各有 ~25-29 题独有) → routed Δ 的分子分母都依赖 S₀-fail 集合来自哪一批。
- routed 离线 0.0684 vs 实跑 0.0778 的 0.94pp: 分母/集合口径差异 (net jsonl 284/394 候选 wall-timeout, 不能借值), 不是候选/evaluator 不一致; recompose frozen-routed 实跑逐题复算 0.0795, 与实跑一致 (差 0.17pp)。
- 详见 `docs/phase2_issues_202611.md` Issue #202 「更正」段。

## 2026-12-09 晚 (续) — 4 条调整落地 + 串行 launcher 已起 (Task #12)

按用户 4 条 GO 调整完成:
1. **共同起点一致性**: dry 预演确认首次晋升分歧 = iter1 (routed Δ+0.231 A; net −7 K; soft −0.0153 K)。运行时 `_frozen_candidate_check` 在 soft/routed 各自 iter1 val 逐题重算 DEAD/REVIVE/both, 与 net run iter1 落盘计数比对: 一致→A_net 复用为单变量对照; 不一致→本臂独立轨迹, 修正对照设计(不冒充单变量)。结论写 `frozen_candidate_check.json` + lineage。
2. **Test 复用**: `memory/glm-test-s0-20261209.md` 已更正 — GLM test S₀ (2765 有效) 与 SkillOpt test cache 均存在, 冻结候选后复用, **不重跑 2765 题**。
3. **soft★**: `offline_softstar` 现返回 `{softstar(无符号 mean max(0,c-s0)), softstar_signed(有符号 mean(c-s0) over S₀-fail), n}`; 两者均不参与晋升, 记入 lineage `softstar_offline`。
4. **预算/看门狗**: `docs/glm_gate_causal_budget_20261209.md` §3b 更新 (test 不计入; search 阶段 soft+routed ≈2940 calls; A_net 复用 0; soft★ 离线 0)。看门狗 progress hook 改为**组合**(保留引擎 `_on_progress` 喂派生墙钟 + 叠看门狗心跳), 限流排队/退避不触发 1800s 空闲中止, 避免重复请求。
- `--dry` 复验通过 (0 API): first_promotion_divergence_iter=1, est 1470 calls/arm。
- **串行 launcher 已起**: PID 89405 (`/tmp/glm_bline_launch.sh`), 阻塞等 PID 92714 (Pro S₀ control test) 退出 → soft → routed, 各 `timeout 86400`, 日志 `/tmp/bline_{soft,routed}.log`。

## 2026-12-09 晚 (续2) — 二次 GO + 严格受控降级 + 每轮成绩记录

用户二次 GO, 维持 launcher 89405 / 串行。补充裁决已落地:
- **严格受控降级**: DEAD/REVIVE/both 计数一致 ≠ 候选一致。`_strict_identity` 核实 s0 向量、实际 Skill 哈希、父本、经验池、逐题 cand 证据。net run 落盘**无** Skill 哈希/父本/经验池 md5/候选文本 → `strict_match_possible=False` → **A_net 标记为"非严格受控对照"**, 不重跑, 所有三门差异按非严格单变量解读 (`frozen_candidate_check.json` 强制该结论)。
  - tier 阈值修正为合法定义: REVIVE=S₀-fail 候选完整通过(0→1, d≥1.0); DEAD=S₀-pass 题回归(s0==1 未保留); 其余=both。
- **每轮成绩**: `_iter_metrics` 每轮记 rescue / regression / net_gain / partial_revive / mean_delta(有符号) / n_scored; 经验池 chars in→after_merge; 写进 iter_state.json 的 `metrics` 段并打印。
- **不早停/不加轮**: 各臂固定 3 轮 (循环无早停), 不据中间成绩调整。
- **冻结后独立 Test**: 复用合法缓存 + 补未命中题; 费用见 docs §3b。
- `--dry` 复验 pass (0 API); 92714 仍在跑 → GLM 尚未发任何付费调用。

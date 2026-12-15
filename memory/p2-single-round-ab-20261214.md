# P2 单轮机制桶 A/B (2026-12-14, 付费 Pro, 仅 Train/Val)

## 目的 (用户裁决口径)
候选多样性 = 单轮机制桶 (用户选定: **"单轮机制桶（预算=基线）"**)。
- 保持候选数量 (g=4) 及预算 (= 基线单轮) 一致; 固定所有其他机制; **唯一变量 = `TF_MECH_HINT`**。
- 验证新增候选的 **有效救回 / 真实回归 / 净收益** (net = rescue − regression)。
- 区分**冻结候选离线重选** (P1b, `p1b_paired_ab.py` / `p1b_merge_recovery.py`) vs **完整在线进化轨迹** (本 A/B: 真跑 rollout→合成→val net 评测)。
- **仅用 Train/Val**; P3 暂缓; 不重复审计; `--skip_test 1` (无 Test 调用)。

## 实验设计 (两臂, 单变量)
| 项 | 值 | 两臂是否同 |
|---|---|---|
| `TF_MECH_HINT` | A=1 (机制桶) / B=0 (旧 "slightly different angle") | **唯一不同** |
| train_n | 70 | 同 |
| iters | 1 (单轮) | 同 |
| g | 4 | 同 |
| 门控 | `--net_gate 1` | 同 |
| covering / seed | 1 / 42 | 同 |
| S₀ skill | `skillopt/envs/appsplus/skills/initial.md` (1811 B) | 同 |
| S₀ cache | train 777 / val 394 (`xmodel_evolver_pro_20261203`) | 同 (0 API 复用) |
| split | `data/appsplus_seed42_boltonsplit` | 同 |
| skip_test | 1 | 同 |
| 模型 | deepseek-v4-pro (Pro route) | 同 |
| out_dir | 每臂独立新目录 | — |

## 预算 (每臂 ≈ 基线单轮)
- rewriter: g×train_n = 4×70 = **280** calls (每候选 1 次 rewrite)。
- per-item 训练评测: 每题候选代码生成 (B) + 评测。
- val net 评测 (`--net_gate 1`): 完整 val394 路由 (rescue 在 S₀-fail, regression 在 S₀-pass) — 给逐题 net。
- ≈ 基线单轮量级 (~560 calls/臂)。两臂串行 (共享 Pro 网关, 不并行抢配额)。

## hint 机制 (已实现, `tf_skill_optimizer_appsplus.py:811-826`)
- 机制桶 (TF_MECH_HINT=1, 默认): 每候选显式指派不同失败机制桶 (INPUT&EDGE / ALGORITHM&COMPLEXITY / NUMERIC&TYPE / OUTPUT-FORMAT / ANTI-LOOP&ROBUSTNESS), 并点名 sibling 覆盖的桶, 要求不重复。
- 旧 hint (TF_MECH_HINT=0): `"Produce variation #{i+1}: take a slightly different angle on the failure modes."`
- 仅改写每槽 hint 文本, g / 预算 / 生成逻辑完全不变 → 干净单变量。
- 单测: `test_diversity_hints.py` 5/5 过 (同 g/预算、桶互异、g>nb 循环、具体非泛化、离线 valc2 对照 28/71=39%)。

## 判据 (预注册, 不看 Test)
- 主指标: 两臂末轮 val `net` (rescue − regression) 及 rescue_frac / regress_frac。
- 机制桶臂预期: 若多样性有效 → 单轮 net ≥ 旧 hint 臂 (救回↑ 且 回归不显著增)。
- 净收益 = net差; 若机制桶臂 net 更高且回归率不恶化 → 多样性在候选层有效; 否则记为无效/无显著。

## 结果
### Arm A (TF_MECH_HINT=1, 机制桶) — ✅ 完成 2026-12-15 06:18
run `run_20261214_184933` (setsid 重启版, PID 13225, 首跑 [14/70] 死亡见 #210 后重做)。
- log net_gate 保守口径 (infra 计入): net=+13 rescue=34 regress=21 (valid=390, cand_infra=2)。
- **统一 resguard 口径 (infra 排除, 与 P1b 一致)**: **net=+15, rescue=34, regress=19,
  rescue_frac=0.354, regress_frac=0.065** (n_s0pass=292 n_s0fail=96 rescued=34 regressed=19, mean_soft_delta=0.0387)。
- best_skill 2860 chars (S₀=1796, +1064)。iter1 ACCEPT (net↑ vs S₀ +0)。
- 产物: `net_val_best.jsonl` (394 行) / `skill_iter1.md` / `iter1_state.json` / `experience_iter1.md`。

### Arm B (TF_MECH_HINT=0, 旧 generic hint) — 运行中 2026-12-15 08:59 启动
run `p2_mechbucket_arm_20261215_085901`, PID 65519 (setsid), log `armB_generic_20261215_085901.log`。

## 状态
- **首跑静默死亡 (Issue #210)**: Arm A 首发 (PID 380, `p2_mechbucket_arm_20261214_170302`) 推进到 `[14/70]`
  (log mtime 18:40) 后被父会话清理静默杀掉, log 无 traceback/401/OOM; iter 内不落 checkpoint → **不可 resume**,
  ~10 题 Pro 额度作废。详见 `docs/phase2_issues_202611.md` #210。
- **重启 (setsid 加固)** — 进程 SID=sid (自管 session, 脱离父会话):
  out_dir `outputs/rq3/p2_mechbucket_arm_20261214_184931`, log `.../armA_mech_20261214_184931.log`。
  已进入 `Iter 1/1` (从 iter1 头重跑, 前 14 题重做)。401=0。
- 坑: launcher passthrough 不要带 `--` 分隔符,直接跟 `--net_gate 1 ...`(首跑带 `--` 被当字面 arg,argparse exit 2,0 API)。
- 坑: 付费长跑必须 `setsid nohup ... </dev/null &` + disown, 单纯 nohup 扛不住父会话清理。
- Arm B (TF_MECH_HINT=0: 旧 generic hint): 待 Arm A 结束后**串行** setsid 启动 (不抢 Pro 配额)。

# P1-6 最小净收益门控实现 (2026-12-04, 0 API)

## 状态
代码改动完成 + Mock 22/22 PASS。**未启动 API**。运行中 PID 35094 (Iter3) 不受影响。

## 改动文件
`rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py` (旧 SHA `8b6023fc` = git HEAD `ed9b2e4` → 新磁盘 SHA `7022c6f5…`, +146/−10)

### 1. 失败池契约过滤 (`--net_gate 1`)
L1288 段: 旧 `hard==0` 单条件 → 加 `agent_ok==True & pass_rate>=0` (去重)。剔 infra/哨兵。
**关键**: TestFormatError 题 `agent_ok=True`, 单靠 agent_ok 剔不掉, 必须 pass_rate>=0 (issues #179)。

### 2. eval_net (新增, keep_better/eval_on_routed 之后)
完整 val 集 S₀ 有效题**全部**评候选 (不只 S₀-fail) → 回归可观测。
- rescue = S₀-fail(0)→cand-pass(1); regression = S₀-pass(1)→cand-fail(0); net = rescue − regression
- 双侧 infra (任一 pass_rate<0 或非数值) 整体不计
- `_state(pr)`: >=1→1, [0,1)→0, <0/None→None (infra)

### 3. 门控 (`--net_gate 1`)
`accept = net > best_net  OR  (net==best_net AND len(S_new)<len(best_S))`
net 更高接受; 相等偏好更短 skill (减少上下文负担); 更低拒绝。best_net 初值 {net:0} (S₀ 自比)。
不做逐轮硬显著性门 (val n≈390 CI 宽会误杀), 保救回能力。

### 4. 逐题落盘
- `net_val_iter{t}.jsonl` — 每轮逐题 (含被拒候选)
- `net_val_best.jsonl` — accepted best 逐题明细
- 字段: id, difficulty, s0_status, cand_status, s0_pass_rate, cand_pass_rate, event(rescue/regress/both_pass/both_fail/s0_infra/cand_infra), fail_reason
- 可离线复算任意轮 net = count(rescue)−count(regress)

## 向后兼容
`--net_gate` 默认 0 → 旧 rescue-only 路径 (L1504-1510) **逐字保留**。磁盘改动不影响已在内存的 PID 35094。

## Mock 测试 `scripts/mock_net_gate_p1_6.py` (22/22 PASS)
- T1: rescue=3/regress=2/net=1, n_valid 排除 2 infra, 落盘复算一致
- T2: **rescue+10 / regress−30 → net=−20 → 拒绝** (核心要求)
- T3: net 相等 → 短 skill (200<300) 接受, 长 (500) 拒绝
- T4: 池过滤剔 infra(#3)/agent_ok=False(#4), 保留真实失败, 4→2

## 下一步
1. Iter3 完成 → 门控 ACCEPT/KEEP → 冻结 best。
2. 启用 net_gate: (a) 离线回放 iter1/iter2 (~780 次补评, 需批准启 API) 或 (b) 下一轮 Evolver 直接 `--net_gate 1` 跑。
3. 需用户批准启 API; 本轮已完成代码+Mock。

详见 issues #180, 报告 `for_review/p1_6_net_gain_gate_audit_20261204/REPORT.md` §4。

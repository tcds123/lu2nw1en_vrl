# GLM B 线正式 Test (2026-12-11)

## 目标 (用户指令 2026-12-11)
冻结 Soft iter2 与 Routed iter3 的实际 committed Skill，各做 2765 题独立 Test 评测，复用合法 S₀ / SkillOpt 缓存，报告共同有效集合上的通过率、配对净增益、CI、真实 rescue/regress。可断点续跑，保留逐题产物。不训练、不补评中间候选、不新增机制。

## 冻结的 Skill (逐字节 md5[:16], 与 committed best_skill.md 一致)
- Soft iter2: `b55b174ccb84e3df` (2728B, soft_traj_v2/run_20261210_142600/best_skill.md)
- Routed iter3: `21ea76e3fdc69ebb` (2067B, routed_traj_v2/run_20261210_234854/best_skill.md)

## 评测配置
- runner: `scripts/rq3_run_eval_test_s0.py --model glm-5.2 --arm skillopt --skill <frozen> --max-tokens 16384 --stream 1 --thinking-off 1 --workers 4`
  (注意: `--arm skillopt` 只是"跑 --skill 独立评测"的 runner 路径；Soft/Routed 两个 SkillOpt-cache 无关的中立候选都用它跑，输出 per-arm cache。)
- out-dir: `outputs/rq3/glm-5.2/formal_test_20261211/`
- 预算: `outputs/rq3/xmodel_budget_20261202/budget_xmodel_glm_test.json` cap=3318 (2765×1.2, user directive 20261202 APPROVED)。两臂串行，臂1首试=2765，臂2仅补 ≤553。

## 合法 S₀ (复用, 0 API)
- `test_s0_cache.json` (2765/2765 agent_ok, 来自 rq3_test_20261207, 12-07 跑).
- #201 截断审计 (离线, calls_test_s0.jsonl): 2716/2765 ct>=16384, 0 条 fail 'truncated('。
  → 该 S₀ 评测早于 #201 闸门 (12-07), 未走截断降级。但 pass_rate 是真实单测结果、hard=0 全是模型真实失败 (无 agent_ok=False)，故作为**共同有效集合的合法基线**可复用；不重跑 (用户: 复用合法 S₀)。

## 进度追踪
(session 内实时; 完成后补最终指标)
- 13:53 soft(skillopt-path) 启动 pid 46577; 14:01 95/2765 final, ~1.5s/题/4worker → ETA ~2h/臂。
- 16:34 soft 1660/2765, 健康推进中 (吞吐受 Pro 并跑轻微拖慢)。

## ⚠️ #205 交叉影响 (2026-12-11 发现)
- 本 GLM Test 运行 (pid 46577 soft / routed chain) 用的是**修复前** runner+run_one, 故其逐行 `truncated=0`、`completion_tokens=0` 是 #205 跨线程 TLS **假阴性**, 非"真的无截断"。见 docs/phase2_issues_202611.md #205。
- **不影响 S₀ 基线合法性**: S₀ (test_s0_cache 2765, 12-07 跑) 的截断审计来自**旧离线 calls_test_s0.jsonl** (有真实 ct: 2716/2765 ct>=16384), 且 #202 另证 S₀ 不在截断时段 → S₀ 作合法基线可复用。
- **但 arm 实跑的截断证据需在最终分析时用离线回放复算** (对 calls_arm_skillopt.jsonl 的真实 ct 跑 trunc_gate 透镜), 不能信 online truncated 计数。不重启 GLM (保留 1660+ 进度、不扰动)。

## 待办
- soft 完成 → 跑 routed → 共同有效集合 (s0 & both arms agent_ok) 上算 pass/fail, 配对净增益, bootstrap CI, rescue/regress(逐题 hard flip)。
- 口径注明: soft_net/routed_delta 是 val 口径, 与 test pass rate 不同, 不混。

# Pro #201 真实重刷验证 + 正式 Test 恢复 (2026-12-11)

## 用户指令 (2026-12-11)
GLM 正式 Test 保持运行; 同时推进 Pro。核实 #201 修复进度 → 完成**真实 reflush 验证** → 正式 Test 离线启动准备 → 网关允许后在既有授权内完成**最小真实验证**, 通过后恢复 Pro SkillOpt + 冻结 Evolver Iter3 完整 Test, 复用合法 S₀。不重训、不重复全量基线、不干扰 GLM、暂不新增 Soft/Routed。

## #201 修复进度核实 (已闭环 → 本文件)
- 代码级: `scripts/trunc_gate.py` (is_truncated/apply) + runner `rq3_run_eval_test_s0.py` 在 `_one()` 内 run_one 返回后消费 `trunc_capture_patch.last()` → apply → 降级者计 `truncated` 并 resubmit(≤3), 用尽落盘 `agent_ok=False/pass_rate=-3`。
- 离线验证: selftest 5 断言 + 回放既有 `calls_arm_skillopt.jsonl` 630 题 demoted=139/hard1_kept=474/clean=17 零误伤。
- **未完成的一步**: 在真实重刷上跑通并给出"干净覆盖率 = clean/2765"。
- **关键新证据 (12-09 Pro probe `_probe/_logs/inject_ab_20261209_011959.jsonl`)**: 当前时时段 Pro 已**无注入** (ct 数百~1.2万); 但长题自然触及 ct=16384 `finish_reason=length` (3 行)—— 这正是 #201 闸门设计的真实触发场景 (非注入, 是真实长度截断)。→ 真实长度截断 vs 注入长流 (#196) 是**两种不同现象**, #201 闸门两者都能堵: `finish_reason=length` 或 `ct>=max_tokens` 判截断, 且截断+hard!=1 才降级、不翻 hard1。

## 合法 S₀ / 冻结 Skill
- Pro Test S₀: `outputs/rq3/deepseek-v4-pro/test_s0_cache.json` (2694 题, 全 agent_ok; Nov25-27, 早于 12-03 SkillOpt 实验 → 合法文本 S₀ 基线)。**注意**: 全量 2765 中缺 71 题 → 共同有效集合 = ∩(S₀, arm), 分母 ≤2694。
- Pro SkillOpt 冻结: `outputs/skillopt_appsplus_deepseek-v4-pro_20261203_140259/best_skill.md` (5944B, md5 4b054c26ba70484b)。
- Pro Evolver Iter3 冻结: `outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036/skill_iter3.md` (3552B, md5 06ed548f7126c46b; iter3_state accepted=True)。
- **旧盘上 `arm_skillopt_test_cache.json` (99 题) 是 #201 污染缓存 → 不复用，必须新 out-dir 重刷。**

## 最小真实验证设计 (网关允许后执行)
- 24 题确定性样本 (sorted test ids 等距): `100,1277,1565,183,2115,...,7400` (见 launch 命令)。
- out-dir: `outputs/rq3/deepseek-v4-pro/formal_test_20261211_verify/` (全新, 不撞污染 cache)。
- 命令: `--model deepseek-v4-pro --arm skillopt --skill <Pro SkillOpt best_skill.md> --only-ids <24> --stream 0 --max-tokens 16384 --workers 2 --rpm 6` (`--stream 0`: #201 口径要求非流式, 注入/截断表现为明确 Timeout/length 而非假成功)。
- 判据: (a) 跑完后 calls 里 `truncated` 计数与 `finish_reason=length`/ct≥16384 落盘行一致; (b) 截断行 `agent_ok=False` 不进有效 cache; (c) 给出 clean/24 覆盖率; (d) 无 agent_ok=True 且 ct≥16384 的"假成功"(零漏网)。
- 通过 → 恢复 Pro SkillOpt 全 2765 (新 out-dir, 复用合法 S₀) + Pro Evolver Iter3 全 2765, 共同有效集合配对分析。
- 预算: pro_skillopt/pro_evolver/pro_test budgets APPROVED (cap 3800/3500/3318)。

## 进度
- [x] #201 修复进度核实
- [x] **真实重刷前发现并修复 #205 (跨线程 TLS 假阴性)**: 原验证每行 finish_reason=null/ct=0/tokens=0 → 根因是 run_one 的 `_call_with_wall_clock` 把 chat 派生到 `wall-*` 线程, 而 trunc_capture_patch 是 threading.local, 外层 _one 读恒空。修复: `_work` 内在同线程读 last()/totals() 回填 `res["_trunc"]`, runner 改读 `r["_trunc"]`。旧 buggy 目录 → `formal_test_20261211_verify_buggy_pre_tlsfix/`。详见 Issue #205。
- [x] 修复后 24 题真实重刷 (pid 13323, --out-dir 显式指定, 新 24-id 等距样本): **通过**。24/24 agent_ok (clean coverage 24/24), 全部 finish_reason='stop', 真实 ct (min 201/max 5502/mean 1006), **0 零token行、0 ct>=16384、0 假成功 (agent_ok&ct>=16384)**; pass rate 20/24=0.833。长尾 338(643s)/6409(449s) 正常完成无截断。样本内无截断事件 (max ct 5502 << 16384) → 验证的是**捕获/消费链路 + 干净覆盖率记账**, 降级逻辑另由 trunc_gate selftest + 离线回放覆盖。
- [x] 真实重刷最小验证**结论**: #205 修复后 #201 闸门在真实并发路径上生效; 验证通过。
- [ ] Pro SkillOpt 全 Test + Evolver Iter3 全 Test (复用合法 S₀, 新 out-dir)
   - [x] 全 Pro SkillOpt Test 启动 (pid 44174, 2765/2765, --stream 0, workers 3, rpm 9, 新 out-dir `formal_test_20261211/`; 合法 S₀ 2694 已 symlink 入该目录)。首行实测 finish_reason='stop'/真实 ct → 修复在生产路径生效。与 GLM soft(1660/2765) 并行, GLM 用 4 worker, 本臂 3。
- [ ] Pro Evolver Iter3 全 Test
- [ ] 三方法配对分析

## 样本 (24-id 等距, 来自 test_s0_cache 2694 keys)
2,338,643,962,1307,1647,1958,2282,2599,2913,3242,3540,3823,4159,4467,4780,5081,5406,5721,6072,6409,6723,7057,7410

## 关联
- Issue #201 / #196; [[pro-skillopt-test-blocked-196-20261208]] [[pro-iter-recovery-197-20261209]]

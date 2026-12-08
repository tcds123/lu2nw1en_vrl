## 覆核观察: distill_experiences 主线程无显式墙钟 (非阻塞, 暂不改)

py-spy 确认 Pro [1/70] 时期的挂起是**合法 Pro thinking 等待**: MainThread `distill_experiences(:754) → llm(:222) → chat_target → _read_status(http/client.py:279)`。`distill_experiences` (def :737) 在主线程 `main:1698` 调用, **不在** `_call_with_wall_clock` 包裹的 `run_one` 内 → 无 evolver 层的墙钟保护; 但内部 `llm()` 走 `_chat_messages_impl` 自身 retries/socket timeout, 且异常被 `try/except` 兜底返回 `(distill failed: ...)`, 不会死锁。结论: #185 三处修复覆盖 eval_net/run_one 主风险面; distill 是串行单 call, 慢但非死锁, **本轮不改** (用户: 不扩范围/保稳定)。若将来 distill 也出现长时间冻结, 再考虑套 `_call_with_wall_clock`。
- Pro 实测进度: 17:48 [1/70] → 巡检时 [2/70] (1035 best_delta=+0.000), 正常推进, 进程 10556 存活。

## 推进 #58 GLM 正式 Test (2026-12-07, 用户指令: 不等 Pro)

**关键事实核对 (0 API)**:
- GLM Evolver 冻结 `tf_global_skill.md` (1810B, sha 88db15dc) 与 SkillOpt/S₀ 起点 `initial.md` (1811B, sha 40c8886c) **仅差末尾换行** (rstrip 后逐字节相同) → Evolver final Skill **== S₀**, 推理配置一致。
- boltonsplit test 与 capped test 的 id 集**完全相同** (2765, 交集无差) → 数据集口径一致; 但 boltonsplit 未 truncate test_code, capped 已 truncate (Issue #152)。**评测用 boltonsplit(truncate=True), 与 Oracle 口径一致** (S₀/Val runner 的 truncate_test_code 是正常格式化非丢数据)。
- GLM 权威评测口径 (从 launch log 实测): `max_tokens=16384, stream=True, enable_thinking=False, temperature=0.0, boltonsplit` (rq3b1 val/evolver 训练即此口径; SkillOpt config qwen_chat_max_tokens 亦 16384)。

**新 runner** `scripts/rq3_run_eval_test_s0.py` (0 协议改动): 复用 val runner 的 stream+thinking-off+trunc_capture 补丁 + 计数/降级/熔断/resume; 支持 `--arm s0|skillopt|evolved`; **evolved 且 skill==S₀ → 直接复制 S₀ cache, 0 请求, summary 标 `EQUIVALENT_TO_S0` + "本版本未实现 Skill 更新"**。serialized 已 dry-run 验证正确 (glm 端点/thinking off/stream/cap16384)。

**已启动**:
- `GLM S₀ Test (PID 55490)` → `outputs/rq3/glm-5.2/rq3_test_20261207/test_s0_cache.json`, rpm12/workers4, 2765 题。前 12 题实测 agent_ok 全 True, 无 429/5xx, ~15s/题, 4 并发 ≈ 15-20 题/min ≈ 2.5h。
- 下一步 (S₀ 完成后自动衔接): `--arm skillopt --skill outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md` (独立实跑, sha ec52b415), 再 `--arm evolved` (= S₀, 0 请求)。
- 之后 `rq3_c_paired_eval.py` 对 (skillopt vs s0) 配对; evolved vs s0 = 零差 (报告明确 Evolver 未更新 Skill)。

## Pro 线正式 Test 现状盘点 (2026-12-07, 0 API; 无需大量重烧)

**关键发现**: Pro **已有**上一轮 Evolver 冻结 skill 的全量 test 评测, 三线正式 Test 数据大多现成:
- **Evolver/arm1**: `arm1/run_20261125_154821/test_independent_results.json` 2765 题, **agent_ok 2707, hard_pass 2131**; 冻结 skill `tf_global_skill.md` sha **5be5cdf5** (上一轮 Pro Evolver 产物, 非本次 #185 重启版; 当前 PID 10556 是该 skill 的 workflow 重跑, 仅 net_gate 在 val 上)。
- **S₀**: `test_s0_cache.json` 2694 题 agent_ok (hard 2143), 71 题 HTTP500 未决 (finalized undetermined, 决策B 停止补跑)。
- **配对 (arm1 vs S₀, valid=2676 两侧 ok)**: arm1 **0.7911** vs S₀ **0.7982** → arm1 略低于 S₀ (~ -0.7pp), 即**上一轮 Pro Evolver 在 test 上未超过 S₀**。S₀ 缺的 71 题非同题失败, 缺失剔除而非计 0。
- **SkillOpt**: `outputs/skillopt_appsplus_deepseek-v4-pro_20261203_140259/best_skill.md` (best_step 8, sel_hard 0.5354), **test 段未跑** (test_hard null) → 唯一需补跑实测评测的 Pro arm。
- arm1 56 题非 infra (exception RuntimeError Qwen chat call) 可重试; S₀ 71 题 HTTP500 未决。

**免重复烧钱策略 (不重跑已有冻结 skill)**:
- (A) 统一口径下, content 不同但都是真实冻结 skill → 直接用现有 arm1 结果 + 现有 S₀ 结果跑 `rq3_c_paired_eval.py` 得 (evolved vs s0) 配对报告 (0 API, valid=2676)。注明 Evaluator 版本差异若有。
- (B) 补跑 Pro SkillOpt best_skill 的正式 test (2765, 独立实跑) → 后与 S₀ 配对。
- (C) 考虑重试 arm1 56 infra + S₀ 71 HTTP500 以扩大配对覆盖 (可选, 小量)。

待用户对 (B) 实跑口径 (是否用 [新 rq3_run_eval_test_s0.py] 含 stream/thinking-off; Pro 当前无 thinking) 拍板; 已先把 (A) 跑出报告放盘。

## (A) Pro paired 复跑 — BLOCKED (Issue #122 守卫, 0 API, 2026-12-07)
- 修 `rq3_c_paired_eval.py` SyntaxError (`global SPLIT_DIR` 在 argparse default 之后引用 → 改用局部 `split_dir`), SYNTAX OK。
- 复跑 (A): `arm1 test_independent_results.json` (2765) vs `test_s0_cache.json` (2694) → **BLOCKED 覆盖不完整**: n_split 2765, n_s0 2694, missing_s0=71 (即 #52 HTTP500 undetermined 集, 628/898/899...)。Issue #122 禁止在部分交集出显著性 → 守卫正确生效。
- 按 #52/#175/#180 定案: 该 71 题在旧 legacy 缓存下**无 code 无法补**, 且旧缓存非 v2 不续接; Pro Test 归入**最终统一 v2 Test 阶段**全量新采样。
- 现有 0-API 可复用的 (A) 配对只能落在 2694 共同题 (两侧 agent_ok): 需传 `--allow-partial` 并在论文标注丢失数, 或等 v2 Test 重跑闭合 2765。当前不擅自放宽守卫, 留待用户对最终 Test 口径统一拍板时决定。
- 并行进行中: GLM S₀ Test (PID 55490) 90/2765 agent_ok 全 True; Pro net_gate Evolver (PID 10556) Iter1 [5/70] 健康推进 (无死锁, 首个 net_gate 决议待 Iter1 eval_net 完成)。

## 夜间巡检 tick (2026-12-07 18:25, 幂等, 无新阶段转换)
- `overnight_orchestrate.sh`: GLM train785+val+SkillOpt 均完成 (skillopt_done=Y), 失败池已构建=**326 合法失败** (infra/sentinel/BAD 全 0 leak), master `outputs/rq3/glm-5.2-s0-thinkingoff_20261206/{train_s0_cache,glm_train_fail_pool}.json`。GLM Evolver 未运行 (其 frozen run 已收尾 per [[glm-netgate-evolver-final-20261207]]), 本轮 tick 不重启 (符合"不因 driver 无需再启而停正式评测")。
- `_driver.log` 末尾仍 17:25 "ALL DONE + driver exit" (旧状态, 无害不再 tick); 真实 GLM 前沿在 #58 S₀ Test (PID 55490) 独立推进, 非 driver 管辖。
- Pro 旧 log `pro_netgate_20261206_181350/_logs/pro_netgate.log` 末 70/70 + S_new 2800 chars (Iter1 forward 完成) 后停在 eval_net — **即 #185 死锁点, 旧 PID 93890 已终止**。重启 PID 10556 现 Iter1 forward 6/70, 末项 ~46s 前 (≈2min/项), eval_net 尚未到达, 无死锁迹象。
- 无报错。两线均健康推进中。

## 夜间巡检 tick (2026-12-08 12:23, ★阶段转换: Pro Iter1 KEEP PREV + Iter2 forward 完成→Iter2 eval 进行中)
- **Pro PID 10556 (restart run_20261207_174036) 实况**: 进程 alive (Sl, CPU 0% 等待 I/O), 8 个线程全在 `poll_schedule_timeout` 等 socket 可读, 8 条 socket 均 ESTABLISHED 连 `aimpapi 10.247.120.142:443` → **Iter2 eval_net 正在活跃跑** (非卡死)。run.log mtime 12:18 停; eval 批次完成才落 net_val_iter2.jsonl, 故日志暂不刷新属正常。
- **Iter1 正式决议 (run.log L94, 以此为准)**: `iter 1: [net_gate] net=-210 (rescue=11 regress=221, valid=390, cand_infra=271, net_matched=+2, cand_pass=11/390) vs best +0 → KEEP PREV (net↓)`。S_new=3447→KEEP PREV, best 仍 S₀。
- **⚠ 墙钟超时大面积触发**: eval_net 两批各报 `_FUT_WALL=600.0s` 超时 (319→271 题), 271/394=**69% 候选题按 infra 计并排除有效配对**。其中 212 题 s0_status=1 (S₀ 本来过) 被抹成 regress_uncertain→infra, 59 题 s0 也挂 (both_fail)。有效 390 里仍 net=-210 (regress 远大于 rescue) → 即便超时全计 infra, Iter1 skill 在可判题上仍大幅回归。#185 wall-clock 防死锁对外层死锁有效, 但对**候选单请求长尾**误伤严重, 削弱 net_gate 信息量 —— 待补记 issue。
- **✅ 已核清: iter1_state.json 非 bug (撤回先前怀疑)**: 代码 L1721-1781 显示 `iter{t}_state.json` 记的是 **运行态 best 快照**(供 --resume), 非本轮结果。本轮 net=-210<best 0 → accept=False → best_net 不更新(保持初值 {net:0,...}), best_S 仍 S₀; accepted:false 正确。本轮真实 net=-210/valid=390 落在 `log["iters"]`(_it_log L1768-72)与 run.log, 不落 state 文件属设计如此。断点续跑/审计以 run.log+net_val_iter1.jsonl 为准。
- **Iter2**: forward 完成 S_new=2939 (S₀=1796, +1143); `iter2_state.json` 仍 `phase:pre_eval`; eval_net 进行中 (见上)。等 Iter2 eval 决议。
- **⛔ 重要归属修正 (推翻 #186 04:22 更正段, 12:25 取证)**: #186 "更正" 段称 restart PID 10556 的 Iter1 是 `net=-1 (rescue=25 regress=26, cand_infra=8)`、"infra 污染未复现"——**错误**。全仓库 grep 证实 `net=-1/cand_infra=8` **仅**出现在**旧进程 1781350** (`...pro_netgate_20261206_181350/_logs/pro_netgate.log:90` 及两 snapshot), 系旧进程 Iter1。**restart 进程真实 Iter1 = `net=-210, cand_infra=271`** (restart/run.log L94, 全仓库唯一), 且其 `net_val_iter1.jsonl`(mtime 02:27, 394 行, agent_ok=False 275 / wall-clock 271 / regress_uncertain 212) 与该决议逐项吻合。→ **restart 进程 Iter1 同样重度 infra 污染 (69%), 非 "未复现"**; #186 原始记录反是对的, 04:22 更正段把旧进程干净数据错安给 restart。已写 `docs/phase2_issues_202611.md` #186 二次更正。
- 未动 PID 10556/107221。GLM SkillOpt 补评 PID 107221 仍 alive (上次 2752/2765 + 13 slow retry)。

## 夜间巡检 tick (2026-12-08 12:28, ★GLM skillopt test 主评 DONE + ★Pro Iter2 eval 持续活跃)
- **GLM SkillOpt 正式 Test 主评已完成** (`arm_skillopt_test_summary.json`, ts 00:07 UTC=08:07 CST): n_cache=**2736/2765**, n_agent_ok=2736, n_agent_fail=0, **hard_pass=1886, hard_rate=0.6893** (timeout246/conn46 均在 runtime 重试吞掉, 最终 0 infra 落盘)。`skillopt.launch.log` 末 `DONE arm=skillopt cache=2736/2765 agent_ok=2736 hard_pass=1886 rate=0.689 → ...arm_skillopt_test_summary.json`。
- **对 S₀ (0.5957, n=2765 全覆盖) 的正式 Test 差**: +0.0937 (skillopt 0.6893 vs s0 0.5957), 覆盖 2736 vs 2765 (缺 29 题见下)。**注意**: skillopt 的 29 缺失**非同题丢失判定**, 须看 #187 backfill 是否补齐。
- **#187 backfill (PID 107221) 仍在跑**: 只补 29 道缺口, 当前 `2752/29`(已收 2752, 目标 29?), **已 inflight=9~14, conn 错误爬到 20** (submitted=49,resubmits=20,timeout=91,conn=20)。进展缓慢 (3h27m elapsed), conn 反复重试; 这是这 29 题在 skillopt 主评里 timeout/conn 失败的题, backfill 用 2 workers 小批补。cache 行数当前仍显示 1 (cache 在 finalize 时整批 flush, 非逐题落; 勿以 wc -l 判进度, 以 launch log 的 `X/29 final` 为准)。
- **Pro Iter2 eval_net 持续活跃**: PID 10556 alive, fd 10 sockets, `ss` 显示 ESTABLISHED 多条连网关 → 在跑 Iter2 eval (180s+ 未落 net_val_iter2.jsonl, 正常, 批次完成才写)。`iter2_state.json` 仍 pre_eval; run.log mtime 12:18 (Iter2 forward 末行 S_new=2939)。无死锁迹象。
- **无新报错**。两线续跑健康; 待 Pro Iter2 决议 + GLM #187 backfill 闭合后再出最终 (skillopt vs s0) 配对报告。未动 10556/107221。

## ★阶段转换 (2026-12-08 12:52): Pro Iter2 KEEP PREV + Iter3 forward 启动
- **Iter2 决议** (run.log L174): `iter 2: [net_gate] net=-221 (rescue=10 regress=231, valid=390, cand_infra=284, net_matched=+3, cand_pass=10/390) vs best +0 → KEEP PREV (net↓)`. accepted=false, best 仍 S₀。`iter2_state.json` phase=done, accepted=false, s_new_chars=2939。
- **net_val_iter2.jsonl** (12:38, 394 行): event = regress_uncertain 224 / both_fail 86 / neither 63 / rescue 10 / regress 7 / s0_infra 4; cand_agent_ok=False **288** (wall-clock-timeout 284 + no_candidate_result 4)。→ cand_infra=284/394=**72%**, 与 Iter1 (69%) **同模式重度 infra 污染, 复现且更重**。588/788 Iter1+2 有效配对里 net 大幅负但 net_matched 仍 +2/+3 (匹配子集 S_new 略优), -210/-221 主要是 infra 伪影。
- **Iter3/3 已启动** (12:42 run.log, experience_pool=9733 chars, train_n=70; 当前 [1/70])。说明 Iter1/2 均未被接受 (best 仍 S₀), Iter3 是最后一轮。
- **观察结论 (待用户裁决)**: 墙钟 _FUT_WALL=600s 在 net_gate 候选单请求长尾上误伤持续存在 (两个迭代 69%→72%), 使 net_gate 决议信息量低、无法据此判 S_new 真劣。**不改运行中进程**; Iter3 跑完后须以 "infra 护栏" 视角复核三迭代, 而非直接采信 KEEP PREV 为"S_new 真回归"。已记 `docs/phase2_issues_202611.md` #186 二次更正 (Iter1) — Iter2 同源, 不再单列 issue。
- GLM #187 backfill PID 107221 仍 alive, 日志未刷新 (`2752/29 final`, inflight 9), 进展缓慢, 持续监控。未动 10556/107221。

## 夜间巡检 tick (2026-12-08 13:22): 无新阶段转换; ⚠ GLM backfill 实况核清
- orchestrate 幂等 tick 正常 (失败池 326 不变, Pro alive [3/70])。Pro Iter3 forward [3/70] 健康推进 (best_delta +0.67/+1.0)。无报错。
- **⚠ 纠正"日志停滞"误判 — GLM #187 backfill 进展实况 (从 `calls_arm_skillopt.jsonl` 逐行核, 非看 launch.log 陈旧行)**:
  - launch.log 显示 `2752/29 final` 是**汇总行陈旧**, 真实进度看 jsonl: total 2858 记录, **distinct item_id=2765, 其中 29 题有多尝试 (主评 infra-fail 的缺口), 26/29 已由某次尝试成功救回** → 真实 **agent_ok 覆盖 2762/2765, 仅剩 3 题未决**。
  - **仍缺 3 题**: id **6812 / 5857 / 7158**, 各已尝试 **7 次, 全部 `wall-clock 900s` 超时**, 最近一次 ts ~04:48-05:03 UTC (12:48-13:03 CST)。`completion_tokens` 反复冲到 **~55736 / ~2.27M(异常大值, 似坏 token 汇总)**, 疑似这 3 题 GLM 持续产出超长/失控输出直到 900s 墙钟被杀 → 网关侧或模型侧死循环输出, 非偶发延迟, 长尾极可能不收敛。
  - 进程 107221 alive 但 **此刻 0 live socket (已无活跃连接), 0% CPU, 无子进程** — 处于"循环提交新尝试/退避等待"态而非已退出。jsonl 仍在增长 (2858 行, mtime 13:18)。
- **判断**: GLM SkillOpt Test 实质已到 **2762/2765 (99.89%)**, 剩 3 题是长尾失控输出 (900s 墙钟), 继续重试性价比极低且消耗 API。**建议 (待用户裁决, 不擅自停进程)**: 接受 3 题为 infra-undetermined (按 #123/#52 口径剔除, 非计 0), 用 2762 口径出 (skillopt vs s0) 配对终报; 或允许我 kill 107221 停止无谓重试。当前不擅自动手。
- 未动 PID 10556/107221, 未改冻结配置。

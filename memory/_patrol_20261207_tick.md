# 巡检 tick 缓冲 (2026-12-07 夜)

> 临时追加缓冲, 满 200 行前并入 `rq3-overnight-status-20261207.md` 或里程碑文件。

## 22:22 tick — GLM S₀ Test 完成 (阶段转换)

- **GLM S₀ Test 全量完成**: 2765/2765 全 agent_ok, n_hard_pass=1647, **hard_rate=0.5957**。
  - api_errors: timeout=22, conn=4 (runtime 重试吞掉, 0 落盘 infra); 429=0, 5xx=0。
  - skill=initial.md (1797B), thinking_off=True, stream=True, max_tokens=16384, split=boltonsplit。
  - summary: `outputs/rq3/glm-5.2/rq3_test_20261207/test_s0_summary.json`。
- **SkillOpt 独立评测已启动** (Phase: S₀→SkillOpt):
  - PID 37873, `--arm skillopt --skill outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md`
    (17598B), 2765 题, rpm=12 burst=2 workers=4, 复用 S₀ cache 作配对基线。
  - log: `outputs/rq3/glm-5.2/rq3_test_20261207/skillopt.launch.log`。
  - 完成后: evolved arm == S₀ (三轮 KEEP PREV, 0 请求, 明确报告未实现 Skill 更新) → `rq3_c_paired_eval.py` skillopt vs s0。
- **Pro Evolver (PID 10556)**: Iter1 forward **[40/70]** (22:22), 健康, eval_net 未到; run.log mtime 22:20。
- 失败池幂等: GLM train+val+SkillOpt 完成 → 326 合法失败 (0 infra/哨兵/BAD)。

## 02:21 tick — Pro Iter1 forward 完成 + eval_net 大批墙钟超时 (阶段转换, 见 Issue #186)

- Pro Iter1 forward 完成: 70/70, **S_new 3447 chars** (S₀ 1796, +1651); 02:07:02 落 `skill_iter1.md`/`experience_iter1.md`/`iter1_state.json(phase=pre_eval)`。
- 进入 `eval_net(tf_val)` (390 题): `71/390` 内返回, **319 题触发 _FUT_WALL=600s 超时 → 按 infra (agent_ok=False, -3.0)**。
- 判断: #185 watchdog 正常生效 (非旧死锁, 主流程可继续); 暴露网关/网络瞬时劣化 (同段 GLM SkillOpt timeout 亦上升)。319 infra 按设计不入 rescue/regress, 但 n_valid 缩水 → Iter1 net gate 若在残缺集出结论则不可靠。
- 待观察: infra_retries=1 第二轮 _batch 是否救回部分; 若大面积仍 infra → Iter1 verdict 标 infra-degraded, 不用于冻结。
- 处置: 不擅自改运行中实验; T+5~10min 复查最终 Iter1 verdict。详见 `docs/phase2_issues_202611.md` #186。
- GLM SkillOpt: 1416/2765 (同期 timeout 40→75, conn 12), 健康。

## 02:51 tick — Pro Iter1 net_gate 决议出 (KEEP PREV, 但 infra 污染不可采信) → 已进 Iter2

- **Iter1 verdict**: `net=-210 (rescue=11 regress=221, valid=390, cand_infra=271, net_matched=+2) → KEEP PREV (net↓)`。02:27 落 `net_val_iter1.jsonl`(394行)/`iter1_state.json(phase=done, accepted=false)`。
- **数据构成 (net_val_iter1.jsonl)**: event: both_fail85, neither73, rescue11, regress9, s0_infra4, **regress_uncertain212**; cand_agent_ok=False 275 (wall-clock-timeout 271); empty fail_reason 84 是 stdin 判题非 infra。
- **缺陷**: 候选 infra 且 S₀-pass 的 212 题被保守规则记 regress → regress 真实 9 被抬到 221 → net −210 为 infra 伪影。**net_matched=+2 (rescue11−regress9) 才是真实**，S_new 略优于 S₀。
- **结论**: Iter1 决议 **infra-degraded 不可用于冻结**；但流程印证 #185 修复有效 (watchdog 触发、主流程继续、落盘 done、进 Iter2), 死锁已解决。
- **已进 Iter2/3** (experience_pool 9977 chars, train_n70), PID 10556 健康, 02:51 [4/70]。网关似在恢复。
- **待用户裁决**: infra 主导轮 (cand_infra/valid>~30%) 的 net gate 应标 degraded 跳过判定 / 用 net_matched 口径 / infra 超阈值中止本轮延后重评。Iter1 建议记 degraded 排除, 重跑口径待确认。
- GLM SkillOpt: 1553/2765, 健康。
- 详见 `docs/phase2_issues_202611.md` #186 后续。

## 04:22 tick ⚠ 数据归属更正 — 当前进程 Iter1 实际干净, #186 未在 restart 版复现

- **PID 10556 真实归属** (经 `/proc/10556/cmdline` 确认): `--out_dir .../restart_20261207_174034 --net_gate 1 --covering 1 --skip_test 1`。
  **它写的是 restart 目录 `run.log`, 不是旧进程 `1781350/_logs/pro_netgate.log`**（后者 mtime 15:27 已冻结, 属已停止的午间进程）。
- **更正前几次巡检的归属错误**: net=−210 / cand_infra=271 是**旧进程 1781350**（午间网关风暴）的 Iter1, 与运行中的 restart 进程无关。
- **restart 进程真实 Iter1** (02:27 落盘): `net=-1 (rescue=25 regress=26, valid=390, cand_infra=8, net_matched=+1) → KEEP PREV` —— **干净轮次, infra 仅 8/390**。S_new 3026 chars 在 rescue25/regress26 下几乎打平, 无净增益 → 按"更短或更优"保持 S₀。
- **#186 结论修订**: "infra 污染 net gate" 在当前 restart 版**未复现**; 系旧进程 1781350 专属。不作为当前版本冻结阻碍。见 `docs/phase2_issues_202611.md` #186 更正。
- **旧进程 Iter2 残留挂起**: 1781350 Iter2 forward 70/70 (S_new=2800) 后 eval_net 阶段无进展, 进程已不在。与 #185 同形态; watchdog 未让其逃逸。restart 进程正从头重跑, Iter2 forward 进行中。
- **当前进度**: restart 进程 **Iter2 forward [16/70]** (04:21:52, 健康); GLM SkillOpt **2073/2765** (timeout 116, 429/5xx=0, 健康)。
- **关键待观察**: Iter2 forward → eval_net, 验证 restart 版是否重复旧进程挂起及 infra 比例。

## 08:07 tick — GLM SkillOpt 完成 + 配对评测 (显著占优, 但有 29 题缺口, 需裁决)

- **SkillOpt Test 完成**: cache=2736/2765 (29 题 3-resubmit 用尽后落 infra 被丢, summary `missing:[]` 但 n_cache 差额即丢失), agent_ok=2736, hard_pass=1886, **hard_rate=0.6893**。api_errors timeout=246/conn=46 (runtime 重试吞, 仅 29 落盘)。summary: `outputs/rq3/glm-5.2/rq3_test_20261207/arm_skillopt_test_summary.json`。
- **主报告 BLOCKED** (Issue #122, 缺 29 题): `rq3c_paired_skillopt_vs_s0.json` status=BLOCKED。
- **有界证据 (PARTIAL)**: `rq3c_paired_skillopt_vs_s0_PARTIAL.json` (--allow-partial, 在有效配对 2736 上):
  - arm1_rate=0.6893 vs s0_rate=0.6005; McNemar rescue=416/regress=173, **p=4.5e-24**。
  - **net_gain=+0.0888, 95% CI [0.0722, 0.1045] (全 > δ=0.03)** → 达到预设实际有用增益。
  - retention: S₀-pass 子集保持 0.8947 (regress 173/1643), 新增 416。
- **29 题缺口方向 = 对 SkillOpt 保守**: 这 29 题 S₀ 侧仅 4 pass/25 fail。补回敏感性: 最不利(29全记 skillopt fail) net=+0.0864; 最乐观(29全记 pass) net=+0.0969 —— **两端均 ≫ δ**。缺口不改变结论方向。
- **待用户裁决**: (a) 接受 2736 满覆盖有效配对口径为主结论 (缺口保守)、论文报告丢失 29 题; (b) 补评这 29 题补齐 2765 再出主报告。按"不静默宽化协议"未擅自采用 --allow-partial 作主报告。
- **Pro restart (PID 10556)**: Iter2 forward [47/70] (08:22), 健康 14:42。
- evolved arm = S₀ (三轮 KEEP PREV), 0 请求复用, 本版本未实现 Skill 更新。

## 08:55 tick — #187 裁决 (b): 29 题定向补评启动 (后台, 不阻塞)

- **用户裁决 (b)**: 仅补评 29 道缺失题的 skillopt 臂 (S₀ 侧已全覆盖 2765, 复用), 低并发+退避+断点恢复, 不影响 Pro。若仍 infra 缺失→共同有效集配对+全量敏感性; 题目本身不可评测→统一规则排除不强凑。完成后自动衔接 #58。
- **备份**: `arm_skillopt_test_cache.pre_187backfill.json` (2736 题血缘保全)。
- **启动**: PID 107221, `rq3_run_eval_test_s0.py --arm skillopt --only-ids <29> --rpm 6 --burst 1 --workers 2 --min-workers 1`; resume 已有 2736, 仅 29 题 todo。配置与正式评测逐字一致 (glm-5.2/16384/stream/temp0/thinking-off/best_skill 17598B)。
- **29 题**: 528,628,884,1114,1180,1469,1859,2726,2916,3282,3320,3422,3660,4254,4844,5027,5481,5805,5857,5930,6201,6330,6406,6635,6721,6812,6985,7111,7158。
- **py-spy**: 2 worker 在 `_read_status` (网关慢 #184, 非死锁); 每题墙钟 900s 兜底, 30+ min 0 flush 属正常 (慢题重试中)。watcher `/tmp/watch_187.sh` (PID 119454) 90min 兜底。
- **Pro (PID 10556)**: 同时段 Iter2 forward 进行中, 网关共享, 补评放低并发不抢。

## 09:21 tick — 常规进度 (无阶段转换/无报错, 简报)

- **Pro (PID 10556) 真实状态: Iter2 forward [55/70]** (restart/run.log 09:10 mtime, 健康)。
  - ⚠ 巡检指定读的 `xmodel_evolver_pro_netgate_20261206_181350/_logs/pro_netgate.log` 是**旧进程 1781350 冻结残留** (mtime 2026-12-07 15:27, 显示 70/70+S_new2800 属旧进程), **不可采信**。经 /proc/10556/fd 确认真实 stdout/stderr → `restart_20261207_174034/run.log`。
  - restart run.log: Iter1 net=-210 是历史头(旧), line97=Iter2 start(池9977), 当前 Iter2 forward [55/70]。
- **#187 GLM SkillOpt 补评 (PID 107221)**: 运行 20:55, cache 仍 2736/2765 (29 慢题重试中, 未 flush≥5, 正常), 无 done marker。
- orchestrate tick: 幂等, GLM 失败池 326 稳定, 无重复启动。evolved≡S₀ 已冻结 (见 glm-3round-keepprev-rootcause-20261208.md)。
- 无新 net_gate 决议, 无报错 → 不写 _inprogress, 不更新 MEMORY 索引 (更新为噪声)。继续巡检。

# Pro (deepseek-v4-pro) SkillOpt + Evolver 启动 — 2026-12-03

用户指令 (两个决策点统一批准): Pro S₀ 验收通过 → 立即推进 Pro SkillOpt + Evolver (不等待 GLM/SkillOpt)；
Evolver 覆盖式轮换，禁止固定 21 截断；GLM 优先 B (16384+流式)，工程不可行则预先批准切 C (8192+流式)。
所有已批范围工程修复/启动直接执行，阶段预算仅预警。Flash 暂缓。

## 已启动 (并行后台, 14:02 / 14:17 起)

### Pro SkillOpt
- 命令: `python scripts/xmodel_skillopt_launch.py --model deepseek-v4-pro --budget-proposal outputs/rq3/xmodel_budget_20261202/budget_xmodel_pro_skillopt.json -- --config configs/appsplus/default_pro.yaml`
- 配置 `configs/appsplus/default_pro.yaml`: Train785 (boltonsplit, 0 BAD_IDS) / Val99 选择 / eval_test=false / 20 步 (num_epochs=1×ceil(785/40)) / 每步 checkpoint skill_v{step:04d}.md / model=deepseek-v4-pro qwen_chat / temperature 省略 / thinking=server_default (与 S₀ 同口径)。
- 启动确认: `train=785 val=394 test=2765 (from boltonsplit)`, `steps/epoch=20 total_steps=20`, 基线阶段 99 selection items。预算 cap=3800, ledger `outputs/rq3/p0_xmodel_deepseek_v4_pro/_budget/xmodel_deepseek_v4_pro_skillopt.jsonl`。
- 日志: `outputs/rq3/xmodel_evolver_pro_20261203/_logs/pro_skillopt.log`

### Pro Evolver
- 命令: `python -u scripts/xmodel_evolver_pro_launch.py --train-n 70 --iters 3 --g 4`
- shim `scripts/xmodel_evolver_pro_launch.py`: 注入 Pro route/key (env only, 不打印/不落盘), QWEN_CHAT_MODEL=deepseek-v4-pro, AIGC_USER 不设 (Pro 不发), thinking=server_default, TARGET/OPTIMIZER_BACKEND=qwen_chat。
- S₀ skill = 共享 scaffold `skillopt/envs/appsplus/skills/initial.md` (Pro/GLM/Flash 同款)。
- 数据: split=boltonsplit; `--s0_cache_train`=train_s0_cache.json (777, 已去 infra), fail 池=184 合法失败 (8 infra 已剔, 0 BAD_IDS); `--s0_cache_val`=pro_val_s0_cache.json (394 list 形态); test 占位空 list (Test 冻结, iter 后 test 评测须人工停)。
- 覆盖式轮换: 每 iter 轮换 70 题, 3 iter 覆盖 192 池 (Train785 D5 后 S₀-fail=192, 含 8 题 D5 fn-call 复判回升)。启动确认: `S₀-fail=192, train_n=70/池=192 共3轮`, val baseline pass=0.7970 (hard=294/394)。
- 日志: `outputs/rq3/xmodel_evolver_pro_20261203/_logs/pro_evolver.log`

## 本轮启动修的问题 (工程, 已修)
1. **SkillOpt launcher passthrough bug**: `--config` 在 `--` 后被 argparse 位置参数 `extra` 吞掉, `passthrough` 为空 → train.py 缺 --config 报错。修: `passthrough = list(args.extra) + list(passthrough)`。
2. **SkillOpt launcher NUL env bug**: `"\x00".join(passthrough)` 写进 env → `ValueError: embedded null byte`。改为 `\x1f` 分隔 (SKILLOPT_LAUNCH_EXTRA 本就未消费)。
3. **Evolver D5 复判非确定**: 同 S₀ response 重跑 fn-call harness, recovered 6→0 / hard 288→294→294 漂移 (run_140601 vs run_141709)。不影响 fair 口径 (delta 只比较 cache 内), 但含义: 失败池 = D5 当前 cache hard==0 (192)。
4. **Evolver val cache list pass_rate**: Pro val 4 道 infra (4001/4232/5445/7218, agent_ok=False) response 的 pass_rate 是 `[-3.0]` list → `r["pass_rate"]>=0` TypeError。修 (两条): (a) base_pass / eval_on_routed 的 deltas/mean_pass 加 `isinstance(pass_rate,(int,float))` 护栏 (infra 不进均值); (b) pro_val cache 这 4 条 pass_rate 归一为 -3.0 (numeric sentinel, 所有 >=0 过滤器自然排除)。
5. **Evolver stdout 全缓冲**: nohup 非 tty → stdout 块缓冲, 启动 ~3min 看似"卡死"(实则 idle 等 API/lock)。改 `python -u` 后立即可见。

## 运行态 (2026-12-03 15:00 快照)

- **SkillOpt**: 步 1/20 accept_new_best 0.4848→**0.5051** (1211s)；步 2 accept_new_best →**0.5152** (1141s)。单步 ~19min（rolled-out 40 + 99 题 selection eval 主导）；20 步 ETA ~6.5h。ledger ~538 调用 / cap 3800。
- **Evolver**: Iter 1/3, 覆盖式轮换池 184, 已跑 [1~3/70]；单题 **~15min**（与 SkillOpt 共享 20 RPM 端点排队）。3 iter × 70 × 15min ETA **~50h 墙钟**（预算内，调用 ~2100 < cap 3500）。详见 issue #172/#173 修订。
- 监控: `_logs/_monitor_both.out`（5min 心跳，两者结束退出）。

## 实际耗时构成分解 (指令 #3, 2026-12-03 16:30 快照, 0 API)

**关键发现: 真实瓶颈是 20 RPM 全账号共享的限流等待, 不是模型生成、串行依赖或重试。**

### SkillOpt (Pro)
- Budget ledger `_budget/xmodel_deepseek_v4_pro_skillopt.jsonl`: 7 步累计 ~1172 调用, **重试 = 0** (无 HTTP 错误/无 429→重试; 限流由 token-bucket 提前阻塞, 不计重试)。
- slot 构成: `target:rollout` 1105 (B 模型生成 + rewriter) : analyst 41 : merge 20 : ranking 6。
- 单步墙钟 ~1100-1212s (~19min), 其中 rollout=A 模型 40 次 + 99 题 selection EVALUATE (每次=A 模型生成 1 次) 为主; 受 20 RPM 限流约束 (**~99+40+~3=~142 调用/步 ÷ 20 RPM ≈ ~7min 纯 API 下限**, 余下为生成 token 时延与本地评测/单测执行)。
- local eval (单元测试执行) 串在 rollout 线程池内 (max_workers=8), 与 API 重叠。

### Evolver (Pro)
- 单题 **实测 9.4min/题 (与 SkillOpt 并发时)**; 整轮 ≈ **32.9h** (并发) → SkillOpt 完成后约占满 RPM 降至 ~4-6min/题 → 整轮 **~17.5-21h**。
- 构成: 4 rewriter (g=4, 经 _TEMP_MUTEX 串行) + 4 B 模型候选生成 + 4-7 candidate 评测; 4 rewriter 串行 + ~8-12 调用/题 ÷ 20 RPM ≈ **~0.4-0.6min 纯限流下限**。实测 9.4min vs 下限 ~0.5min → **模型生成 token 时延 (16384 max_tokens, Pro thinking) + 与 SkillOpt 争抢 20 RPM 排队** 为主导, 非串行依赖本身。
- 重试: 干净 (若 Typer rot 会看到 300s×n 卡顿, 当前无)。
- 重试: 干净 (若 Typer rot 触发会看到 300s×n 卡顿, 当前无)。

### GLM 端点共享判定 (指令 #5, 0 API)
- GLM (`aimp-glm/v1`, aigc_user="midea") 与 Pro (`llm-openai-api`, aigc_user 空) 路由不同但**同一网关 host**。进程内速率限制器 (`QWEN_CHAT_MAX_RPM=20`) 是**每进程 token-bucket** (`qwen_backend._get_rate_limiter`, 模块全局, 不跨进程), 它拦的是本进程自限, 不等于服务端账号配额。
- **结论 (据现有证据)**: 服务端满额/限流行为**无法离线证实 GLM 与 Pro 是否为独立服务资源**。保守假设**共享网关容量** → GLM 与 Pro 共跑会互相争抢, 实际吞吐不翻倍 (仅可能 deadline 鲁棒性不同)。按指令 #5 原文"若共享瓶颈, 则进行统一调度": **暂不与 Pro 并发启动 GLM**, 待 Pro Evolver 完成或 SkillOpt 释放份额后统一调度, 并优先用 B 流式 (缓解 deadline 截断, 不改协议)。首次 GLM 调用若出现 429 即视为共享瓶颈证据, 记 issue。

### 结论 / 动作
- 串行依赖真实存在 (rewriter g=4 经全局温度锁串行) → 已实现 `--rewriter_parallel` (默认关) 让 4 rewriter 并发、每题 thread-local 独立温度、不触全局; 语义等价仅吞吐不同; 离线 fake-post 自检三档 (串行/并行/并发) 温度均正确。**不重启当前运行** (指令 #4/#6)。
- 限流是硬上限: `--rewriter_parallel` 只减少串行空隙, 不会突破 20 RPM; 真正的墙钟缩减来自 (a) SkillOpt 完成后释放其占用的 RPM 份额给 Evolver, (b) 减少无效重试。参数缩放 (降 g/iters) 按指令 #2 禁止。
- ETA: SkillOpt ~还剩 12 步 × 19min ≈ **~3.8h** 至 20/20; Evolver 并发 32.9h → SkillOpt 完成后独立约 17.5-21h。Test 阶段须人工停 (test cache=空占位)。

## 未完成 (待 Pro 跑完)
- Pro Evolver iter 1→3 总调用 ≈ 3×(70×4 + val rescue) ≈ 900~1000, 预计数小时; SkillOpt 20 步 × (40 target + ~ edits) 预计数小时。
- GLM SkillOpt/Evolver 待 Pro 完成或并发余量 (GLM 走 B 流式, 预先批准切 C)。GLM S₀ 仍待 (#36)。
- Test 阶段冻结; Pro Evolver test 占位文件须在正式 Test 解冻时用真实 Pro test S₀ 全量 (2765) cache 替换 (Issue #123 守卫会 ABORT 若 ≠2765)。

## SkillOpt (Pro) 完成 + 冻结 (2026-12-03 20:16, 指令 #1)

- **20/20 步跑满**, `wall=21835s (~6.1h)`, `total tokens 12.52M`, `calls=2955` (ledger n=2956/cap3800, 未触 cap)。
- `accept=3 reject=17 skip=0`。
- 逐步 selection_hard (99 题口径, 分母含 2 道 val-infra 仍跑出结果): 1=0.5051 2=0.5152 3=0.5051 4=0.5152 5=0.4949 6=0.4545 7=0.4848 **8=0.5354** 9=0.5152 10=0.5152 11=0.5354 12=0.5051 13=0.5051 14=0.5354 15=0.4646 16=0.5051 17=0.4848 18=0.5051 19=0.4848 20=0.4949。
- **预注册规则冻结 best**: `best_step=8`, `best_score=0.5354` (0.5353555) → `best_skill.md` (5944B, 与 `skills/skill_v0008.md` 字节一致 md5=4b054c26)。
- **平局处理核对**: step 8/11/14 三者 selection_hard 并列 0.535354。冻结实现为**严格 `>` 才更新**(平局保留最早 step),故 best_step=8。**且 v0008 与 v0014 字节完全相同**(md5 一致),即 step 11/14 未改动 skill 文本 → 选 step 8 与实际优化后的 skill 内容无损、无歧义。
  - 注: `history.json` 的 accepted 字段是 optimizer 内部 `accepted = new_delta >= best_val_delta` 门 (`tf_skill_optimizer_appsplus.py:1382`, `>=` 含等号) 的逐步记录 (3 个 accepted 应即 step 8/11/14 的平局触发),与最终 best 冻结严格 `>` 口径不同但**结论一致指向 step 8 的本质内容**。
- **重要口径 (见 `memory/val99-s0-vs-skillopt-init-20261203.md`)**: SkillOpt 的"变好"是从初始 render-skill 0.4848 的低点回升到 0.5354,但 **S₀ Val99 同口径 = 0.6289 (97 有效题)**,即 **SkillOpt 冻结 best (0.5354/99) 仍未追平 S₀**。三方法评测必须把 S₀ 作显式一臂。
- 产物: `outputs/skillopt_appsplus_deepseek-v4-pro_20261203_140259/{best_skill.md, skills/skill_v0008.md, history.json, runtime_state.json}`。
- **SkillOpt 进程已结束 (20:16 Final Summary 后完全退出, 无残留 proc), Evolver 单独运行** (PID 35094)。指令 #3 自动释放端点资源已达成。
- ⚠️ **修正预期 (实测 20:26-20:36)**: SkillOpt 退出后 Evolver 单题仍 ~6-7min/题 (item 45=7277, 46=3296),**未出现此前预期的"并发态 9min → 独立态 ~4-6min"显著提速**。根因: 客户端速率限制器 `qwen_backend._get_rate_limiter` 是**每进程 token-bucket (QWEN_CHAT_MAX_RPM=20, 模块全局, 不跨进程)**, Evolver 进程本就独占自己那份 20 RPM bucket; SkillOpt 进程的 bucket 独立, 退出并不给 Evolver 额外 RPM。真实瓶颈是 **(a) Evolver 自有 20 RPM 客户端上限 + (b) Pro thinking 16k max_tokens 的 token 生成时延**, 二者均不因 SkillOpt 退出改变。→ Evolver ETA 仍按 ~6-9min/题估 (3 iter×70 ≈ 剩余 25 题 iter1 + 140 题 iters2-3 ≈ ~20-30h 墙钟, 预算内)。不缩放参数 (指令 #2)。

## Evolver (Pro) Iter 1 门控结果 (2026-12-04 01:03)

- **Iter 1 全部 70 题完成** (`train_n=70`), 合成 `S_new=3874 chars` (S₀=1796, +2078), `experience_pool=9915 chars`。
- **val 路由门控 PASS/ACCEPT**: `val routed delta=+0.0771 vs best +0.0000 (pass=0.8685)` → **ACCEPT**。
  - 门控 = `accepted = new_delta >= best_val_delta` (`tf_skill_optimizer_appsplus.py:1382`), `>=` 含等号。Iter1 是首轮, baseline best=0.0 → 任何 rescue≥0 即 ACCEPT。
  - 口径: `eval_on_routed` 仅对 **S₀-fail val 题**调 candidate (S₀-pass 复用 cache=零 regression), delta = 纯 rescue。pass=0.8685 是**路由组合系统**分 (S₀-pass 复用 + rescue), **非 Evolver 独立能力**, 不等于 S₀ 真提升。
  - 对照: S₀ val394 cache hard=294/394=**0.7970** (log 重打印基线)。routed 0.8685 = 0.7970 + 0.0771 ✓ 自洽。
- 冻结仅在 3 iter 全完后: `best_S` 取历轮 accepted 中 best_val_delta 最大者; 末轮写 `tf_global_skill.md`。
- 门控耗时: Iter1 题完成后 (00:00:33) → gate 行出现 (01:03) ≈ **62min** (含 val S₀-fail 题 candidate rescue + Issue #177 偶发慢题)。进程健康 (13 线程, 2 poll 等网络, 其余 futex)。
- 下一步: Iter 2 运行中 (`experience_pool=9915 chars, train_n=70`), 继续 monitor → Iter3 → 冻结。

## Evolver (Pro) Iter 2 门控结果 (2026-12-04 13:08)

- Iter 2 全部 70 题完成, 合成 `S_new=3142 chars` (+1346 vs S₀)。
- **val 路由门控 KEEP PREV**: `val routed delta=+0.0651 vs best +0.0771 (pass=0.8642)` → **KEEP PREV** (Iter2 劣于 Iter1, 不晋升)。
  - 门控 `accepted = new_delta >= best_val_delta`: 0.0651 < 0.0771 → reject。当前 best 仍为 Iter1 的 S (3874 chars, delta +0.0771)。
- 时序: Iter2 train 12:14 完 → gate 13:08 出 ≈ 54min (8 并发 rescue)。
- 下一步: Iter 3 运行中; 全完后写 `tf_global_skill.md` = 历轮 best_val_delta 最大者 (当前 Iter1)。

## A.2/A.3 源码级核实 (2026-12-04, 0 API, 指令 Gemini P0-2/P0-3)

判定对象 = 运行时 `tf_skill_optimizer_appsplus.py` SHA `8b6023fc…cb2b` = git HEAD `ed9b2e4` (干净), PID 35094。**不改冻结算法**。详见 `docs/a2_a3_source_verdict_20261204.md` / issue #178。

- **A.2 哨兵(-3.0/agent_ok=False)**: 均值/delta 侧全 `>=0` 过滤 → 不进均值。但**训练失败池构池仅 `hard==0` (L1288), infra 可进池 (结构缺口)**; keep_better 平局哨兵可残留 routed 列表 (惰性)。实盘 val394: 有效 390, 哨兵 4 (4001/4232/5445/7218), 失败率 25%≫infra 1% → **实盘几乎全真失败, 未证实污染**。
- **A.3 门控目标**: `eval_on_routed` = **只对 S₀-fail 调候选 + S₀-pass 复用 (零退化盲区) + soft pass_rate + comparator=S₀**; 晋升 `new_delta>=best_val_delta`。mock 验证: "救多但退化多" 候选门控误判为正 → **确认 rescue-only Oracle 上界, 非独立净收益**。
- **影响边界**: A.3 **仅影响 iteration 内 Val 选方向**; #48 最终 Test 走 `eval_independent` 全 2765 独立非路由 (带 #123 守卫) → **最终 Test 数值无 A.3**。
- **修复 (阶段边界后, 非本轮)**: (1) 失败池加 agent_ok 过滤; (2) P1-6 独立部署净收益门控 (net=rescue−regress, 无每轮硬显著门, mock 先验), Iter3 产物保留→离线回放复评, 不重训。
- **Evolver 不暂停**: 末轮 Iter3 进行中 ([14/70]), 产物可保留, 修复后离线回放即可。**Test 阶段仍须人工停 (test cache=空占位)**。

## Evolver (Pro) Iter 3 门控结果 + 三轮冻结 (2026-12-05 01:10, PID 35094 正常退出)

- Iter 3 全部 70 题完成, 合成 `S_new=2990 chars` (+1194 vs S₀)。
- **val 路由门控 KEEP PREV**: `val routed delta=+0.0530 vs best +0.0771 (pass=0.8423)` → **KEEP PREV** (0.0530 < 0.0771, 不晋升)。
- **三轮 gate 汇总**:
  | iter | val routed delta | vs best | 判定 |
  |------|------|------|------|
  | 1 | +0.0771 | +0.0000 (pass=0.8685) | **ACCEPT** |
  | 2 | +0.0651 | +0.0771 (pass=0.8642) | KEEP PREV |
  | 3 | +0.0530 | +0.0771 (pass=0.8423) | KEEP PREV |
- **最终冻结 best skill = Iter1 `f7afcb54…4254`, 3874 chars** (S₀=1796, delta +2078)。`tf_global_skill.md` 逐字节 == `skill_iter1.md` (cmp IDENTICAL)。
- **口径声明 (用户 2026-12-06 裁决)**: 上表 routed delta 是 **rescue-only Oracle 上界 (零退化盲区 + comparator=S₀)**, **不作为真实独立部署净收益**。真实净收益以新 net_gate Evolver (rescue−regress 配对) + 冻结后正式 Test (valid-only, 共同有效子集) 为准。
- **进程退出原因**: 末段 `[#48] ABORT: test S₀ cache 缺 2765 题 (见 Issue #123)` — run_dir `s0_cache_test_d5.json` 为 `{}` 空占位, final_test 阶段被 #123 守卫主动中止。**这是设计内防御, 非 Iter3 失败、非协议异常**。Iter3 本身完整、best skill 已落盘。
- **产物冻结** (run_dir `run_20261203_141709` → `for_review/audit_runtime_20261204/`):
  | 文件 | SHA256 | chars |
  |------|--------|-------|
  | `tf_global_skill.md` (=best=skill_iter1) | `f7afcb54886fe6c82779d6766a1fec3fbb60f901ab8e1d0aec0cceb654652254` | 3874 |
  | `skill_iter3.md` | `d9185573ca98a925302f15f7c5ed5f812f56d1aee7e009632f7eaf446526036d` | 2990 |
  | `experience_iter3.md` | `882f75e9774f66fe4638af6c14696122b99332013be03bf8d88dc672c6e5400c` | — |
- 下一步: 启动新 net_gate Evolver (`--net_gate 1 --skip_test 1`), 从 S₀ 出发, 干净 170 池, **不继承旧三轮 (受哨兵假奖励污染) 经验**。

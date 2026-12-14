# 夜间巡检 — 活跃记录 (Evolver 时代, 2026-12-07 01:21 起)
# 前段 (#1~#12) 已归档至 _superseded/_inprogress_20261204_part1_steadyticks.md
# 原文件: memory/_inprogress_20261204.md (持续追加); 超 200 行时再次拆分。

## 2026-12-07 01:21 夜间巡检 #13 — ★阶段转换: SkillOpt 完成 + 失败池 + Evolver 启动崩溃 → 已修重启
- **GLM SkillOpt 完成** (PID 78483 退出): STEP 20/20 结束, 末步 action=reject。**最终 best selection hard = 0.5354** (step15 accept 0.5354 后 step16-20 全 reject)。产物 `outputs/skillopt_appsplus_glm-5.2_20261206_202150/`: `summary.json` + `best_skill.md` 均在。budget 用 ~3100/3800。
- **失败池构建**: 编排打印 `[fail] 合法失败池 (agent_ok & pass>=0 & hard0): 326` → `glm_train_fail_pool.json` 写出, 干净池 326/785 (59.5% 失败率)。
- **★Evolver 启动崩溃 (Issue #183)**: net_gate Evolver 启动即崩 `tf_skill_optimizer_appsplus.py:1346 TypeError: string indices must be integers`。根因: L1346-47 按 list 解包 cache, 但 GLM S₀ cache 是 **dict**(id→row), Pro 是 list 故未早暴露。
  - **修复**: L1345-55 `_load_cache_as_dict()` 兼容 list/dict → 归一 dict。(数据边界兼容, 非算法改动; 仅动加载块, Pro PID 93890 内存态不受影响)
  - **次生**: launcher 引用的 `_test_split_placeholder.json` 无人创建 → 写空 `{}` 占位 (skip_test=1 下 Test 块跳过, 缺 id 由 L1369 自动注入)。
  - **验证**: 重启 PID 64337 通过加载 + D5 重建 (run_20261207_012501 写出 val/test d5), 进入迭代循环, `poll_schedule_timeout` 正常评测中。
  - 崩溃日志归档 `outputs/rq3/glm-5.2-s0-thinkingoff_20261206/_superseded/`。详见 `docs/phase2_issues_202611.md` #183。
- **Pro net_gate PID 93890 [64/70]**: 仍存活, 距前一次 tick [63/70] 推进 1。
- 状态: GLM 全链 S₀→Val→SkillOpt→失败池 完成, net_gate Evolver **已修重启运行中**; Pro 收尾中。

## 2026-12-07 01:52 夜间巡检 #14 — 无新转换 (两线稳态推进)
- GLM net_gate Evolver PID 64337: 重启后**进入迭代循环 Iter1 [7/70]**, best_delta 跟踪 (1.000→0.667→0.000→1.000→1.000→0.333→0.000) → #183 修复确认稳定, 加载/D5/迭代全通。
- Pro net_gate PID 93890: **[67/70]** (本 iter 剩 ~3 题), 推进正常 (65→66→67 无卡顿)。
- 无阶段转换, 无报错。注意: 订阅式 stdout 在 launch.log 仍可能缓冲, 以 run 目录 skill_iter*.md + poll_schedule_timeout 为准。

## 2026-12-07 02:27 夜间巡检 #15 — 无新转换 (两线稳态, Pro 临近 Iter1 收尾)
- Pro net_gate PID 93890: **[69/70]** — Iter1 仅剩 1 题, 即将滚入 Iter2/3 (下个 tick 大概率报转换)。
- GLM net_gate Evolver PID 64337: **Iter1 [16/70]** (上 tick [7]), 稳态推进。
- 无报错。(注: 本轮 classifier 短时超时, Bash 失败 2 次; 只读 Read 仍可用, 已直接读三日志确认; 重试后 orchestrate tick 成功。)
- GLM baseline hard=207/394=0.5254 (D5 重建 227→207, fn-call 57 题重判); Pro baseline hard=294/394=0.7462。

## 2026-12-07 02:52 夜间巡检 #16 — ★Pro 转换: Iter1/3 完成 [70/70] → 合成 S_new, 正在 net_gate 评判
- Pro net_gate PID 93890: **Iter1 [70/70] 完成**, 输出 `S_new: 3026 chars (S₀=1796, delta=+1230)` (t=2 iter 末候选合成, 长 +1230 字符)。net_gate 判定行 (accept/keep-prev + net 值) **尚未打印** — 正在用新候选对 val cache 评测 (慢段), 下个 tick 应见 verdict + Iter2 header。
- GLM net_gate Evolver PID 64337: **Iter1 [22/70]** (上 tick [16]), 稳态; [22] 起出现负 delta 组 ([−0.67,−0.67,−0.33,0.0], best 仍保持 +0.000)。
- 无报错, 两进程均存活。
- (注: Pro S_new 与 S₀ 长度差大, 关注 net_gate 是否因 regression>rescue 而 KEEP; val baseline hard=294/394=0.7462。)

## 2026-12-07 09:00 巡检补记 (会话时钟跳变) — ★Pro Iter1 判定落地 + 假停滞根因澄清
- **时钟说明**: 会话 context 提示时间 03:22, 但墙钟 `TZ=Asia/Shanghai date` = 09:00 CST。02:46 之后有 ~6h 未被巡检 (夜间 driver 仍在跑)。本轮是对 Pro 疑停滞的复核。
- **★Pro Iter1 net_gate 判定 (L90)**: `net=-1 (rescue=25 regress=26, valid=390, cand_infra=8, net_matched=+1, cand_pass=25/390) vs best +0 → KEEP PREV (net↓)`。候选 3026 chars (delta+1230) 因净收益 −1 被拒, best 仍 = S₀ (net=0)。逐题 tally (net_val_iter1.jsonl, 394 行): neither=268, both_fail=71, rescue=25, regress=24, s0_infra=4, regress_uncertain=2 (regress 24+2=26)。产物已落盘 (05:02): skill_iter1.md / experience_iter1.md / net_val_iter1.jsonl。
- **假停滞根因**: 02:46 → 05:02 看似 2h16m 无日志, 实为 Iter1 val 慢评测 (394 题 × ThreadPool, 含 8 题 infra 重试后仍崩)。**用户 03:22 看到的"卡 42min"是我基于 mtime 的误判** — 进程一直正常推进, 未干预。教训: 用 mtime 判断停滞前先核对墙钟与一次 Longer 采样 (≥2 个完整 epoch 且跨 val 段), 凌晨低吞吐叠加推理题长尾易假阳性。
- **Pro 现已进入 Iter 2/3 [33/70]**, 日志 38s 前更新, 0.0% CPU (I/O-bound 正常)。GLM Iter1 [33/70] 亦稳态 (15s 前更新)。
- **用户新指令 (2026-12-07 09:00)**: 不要无限等待; 但也不要从 S₀ 重跑 Iter1。先核实超时/重试/完成数 + 排除日志缓冲假停滞 → 再观察一个完整重试周期; 若真无进展, 保留候选/train 成果, 从 Validation 断点仅补未完成题; 必要时安全终止并低并发+退避+逐题实时落盘恢复; 仅在无法恢复时新目录重跑。GLM 不受影响。授权自主处理工程故障。→ 已遵办: 复核确认无停滞, 无需中断。

## 2026-12-07 09:02 夜间巡检 #17 — 无新转换 (两线稳态推进, Pro Iter2 / GLM Iter1)
- Pro net_gate PID 93890: **Iter 2/3 [33/70]** (与上 snapshot 同点, 日志 103s 前更新), 后续条目尚未刷新 — Iter2 在 [33] 处慢评, 无报错。Iter1 判定已落盘 (KEEP PREV, net=−1)。
- GLM net_gate Evolver PID 64337: **Iter1 [34/70]** (上 tick 33), 稳态推进, 日志 70s 前更新。
- 两进程存活 (Pro 0.0% / GLM 0.4% CPU, I/O-bound 正常)。
- 无阶段转换、无报错, 无 MEMORY 索引变更需求 (关键节点 #17 已并入)。

## 2026-12-07 09:10 巡检 #18 — ★两线 Iter1 门控决议均落地 (均 KEEP PREV)
用户指令 (09:05): 双线自主执行, 不重启/不改算法与规模; 仅在迭代完成/门控决议/阶段转换/实质异常时汇报; 重点记每轮 rescue/regression/net/有效配对/infra; 全部迭代后自动冻结最终 Skill 并按既定协议推进评测; GLM SkillOpt + Pro Test 基线补跑按原计划衔接。
- **★GLM Iter1 net_gate (launch.log L90)**: `net=-7 (rescue=33 regress=40, valid=337, cand_infra=0, net_matched=-7, cand_pass=33/337) vs best +0 → KEEP PREV (net↓)`。产物落盘 06:38: `skill_iter1.md` / `experience_iter1.md` / `net_val_iter1.jsonl`。逐题 tally (394 行): s0_infra=57 (排除, =S₀ 自身 infra, fn-call/stdin 等), neither=167, both_fail=97, rescue=33, regress=40 → valid=337, net=33−40=−7。
- **Pro Iter1 net_gate (pro_netgate.log L90)**: `net=-1 (rescue=25 regress=26, valid=390, cand_infra=8, net_matched=+1) → KEEP PREV` (详见 #16 补记)。
- **当前进度**: Pro **Iter 2/3 [34/70]**; GLM **Iter 2/3 [36/70]**。两线均进入 Iter2, 无报错。
- **关键观察**: 两模型迭代后候选在 val 全量上均 rescue<regression (净负), net_gate 正确拒绝 → 当前 best 仍 = S₀ (net=0)。若 Iter2/3 仍无正净收益, 最终冻结的将是 S₀ 本身 (即 evolver 未找到优于初始 scaffold 的 skill), 这是有效结论而非故障。

## 2026-12-07 10:22 夜间巡检 #21 — ⚠️实质性异常: Pro Iter2 吞吐塌陷 (非硬挂, 但 ~1题/25min)
- 复测恢复 #13~#20 之前巡检段 (拆分中断误覆盖; 已从 /tmp 重建并归档 #1~#12)。
- **异常**: Pro 自 Iter2 以来日志唯一写入 10:17:48=**[40/70]**, 此前 [39/70] 时间在 09:52 前 (≈25min/题)。最近一次 10:20:18→10:22:30 (132s) **0 进度**; 总 marks 停留 110。
- **进程状态**: PID 93890 存活, 5 线程全 futex/poll 等 I/O (Mean 0% CPU, TIME 28s/跑 16h → 一直等网络)。fd socket=1, 该 socket **ESTABLISHED 到 :443 (aimpapi)**, tx:rx=0:0。⇒ 进程并未崩溃, 但 4 并发请求似乎收敛为 1 条长挂连接、无数据回包。
- **对比 GLM** (PID 64337): 同期 [54]→[56], ≈1题/2-3min, 正常。
- **排除**: 网关对 GLM 健康 → 非全局网关故障; Pro 路由 `llm-openai-api` 非流式 + Pro 长思考, 单题本可 5-7min, 但 25min/题 + 连接静默远超正常。
- **处置 (按用户 stall 处理授权)**: (1) 不清空、不重启、不从 S₀ 重跑; (2) 继续观察一个完整重试周期; (3) 若再一个窗口仍无进展, 仅终止 PID 93890 并**从 Iter2 断点**低并发+退避+逐题落盘恢复 (保留候选/train 成果, 费用账本不动); (4) GLM 不受影响。
- 已启动后台监控会通知新 verdict/退出; 我在下一巡检窗口复核 Pro 是否自恢复。

## 2026-12-07 10:25 夜间巡检 #22 — Pro 自恢复 (假停滞); GLM 正常
- **Pro 自恢复**: 10:17:48→10:25:11 写出 [41/70] (socket inode 更换 1018153819→1018412868, 仍是 :443 ESTABLISHED), 证明卡住的连接被 urllib 超时切断后重连成功。marks 110→111(41/70), CPU TIME 微增。
- 推论: Pro 单题墙钟长 (非流式长思考 + 共享网关), 慢窗口是"重试退避中", 非硬挂; **不终止进程**, 继续观察。
- **GLM** (PID 64337): Iter 2/3 [57/70], 正常推进 (marks 126→127)。
- 两线仍仅 Iter1 verdict (KEEP PREV), 无新门控决议、无报错。后台监控 PID 87956 存活。
- #21 的异常记为"已自恢复", 保留断点恢复预案备用 (若再出现>2窗口零进度才触发)。

## 2026-12-07 10:56 夜间巡检 #23 — 无新转换; GLM 临近 Iter2 收尾, Pro 慢推进
- 两线仍仅 Iter1 verdict (KEEP PREV)。
- **GLM** (PID 64337): Iter 2/3 **[65/70]**, 末 5 题为长题 (停滞 ~3min 正常); 下一步 val-全量(337) → Iter2 verdict 即将落盘。
- **Pro** (PID 93890): Iter 2/3 **[43/70]**, mtime 10:43 (慢, 单题 5-25min 非流式长思考; 比 Iter2 早段已恢复但整体偏慢), 无报错。
- 进程核对: Pro 93890 / GLM 64337 / 监控 87956 均真身存活 (上一行 pgrep 因 monitor awk 自匹配误显 1339, 已确认无第二个 launcher)。

## 2026-12-07 11:06 夜间巡检 #24 — ⚠️网关级停滞 (两线同时无生成回包); 进程均健康, 等超时/重连
- **现象**: 11:00~11:06 期间两线 forward 均无新完成项 (Pro 停 [43/70] mtime 10:43; GLM 停 [67/70] mtime ~11:00)。进展采样: 120s 内 Pro marks+0 / GLM forward+0。
- **进程健康**: Pro 93890 的 **4 个 worker 线程 (TID 131013-16) 均在 poll_schedule_timeout** (=urlopen 等待中, 非死锁); 120s worker CPU 合计 +1 jiffy ≈0 → 纯网络等。GLM 64337 主线程 poll, 仍偶有本地 CPU。
- **socket**: 两 PID 全部 ESTABLISHED 到 aimpapi :443, tx:rx=0:0; 全机到 :443 ESTAB 14 条无排队字节; TCP connect 探针 OK; retrans=0。
- **判读**: 网关 TCP 可达但**不回流 token/生成** (两路由同受影响) → infra 现象 (非我方代码/配置问题)。
- **超时闸**: run_one timeout=300s / retries=5(指数退避), 即单请求最长 ~300s 后失败重试; 极端最坏 5×退避 后转 infra 计数 (S₀-pass→regression 保守 / S₀-fail→both_fail)。故进程会在超时后**自动重连推进**, 不会永久卡死。
- **处置**: 不干预 (不 kill/不重启/不改规模), 等超时自愈。若持续 >30min 无任何 forward 完成, 才评估网关是否需联系运维 (用户授权自主处理工程故障, 但网关侧非我可控)。
- 后台监控 87956 存活。CLAUDE.md: infra 本期计入"infra 数量", 不计入模型失败。

## 2026-12-07 11:30 夜间巡检 #25 — 网关已自愈; GLM Iter2 forward 完成转 val 全量(慢段); Pro 仍慢但有新进展
- **网关自愈确认**: 11:06 后 120s 采样 Pro marks+0 (仍 [47/70]), 但**有新增 forward** ([43]→[47]); GLM forward 已跑完 [70/70] `S_new: 2827 chars (S₀=1796, delta=+1031)` (t=2 iter 末合成)。⇒ #24 的网关级停滞只造成**单题延误**, 两路由均恢复写日志, 无需联系运维。
- **Pro** (PID 93890): Iter 2/3 **[47/70]** (11:28:24 写), 仍慢 (~5-25min/题, 非流式长思考); 5 线程 4 futex +1 poll (:443 ESTAB), CPU 2948→2950 over 120s, 健康等网络。iter2 verdict 未落 (Iter2 还没跑完 70 题)。
- **GLM** (PID 64337): Iter2 forward 70/70 完成, **正在做 net_gate val 全量评测 (337 题, 慢段)**, verdict 未落; 8 worker poll(:443)+5 futex, CPU TIME 15084→15194(+110j/100s, 有本地处理=val 进行中), 健康。run 目录新产物未写 (skill_iter2.md 待 verdict 后落盘)。
- 状态: 两线仍仅 Iter1 verdict (均 KEEP PREV); 无阶段转换/报错; 无 MEMORY 索引变更。下一窗口关注 GLM Iter2 verdict (预期 ~11:40-11:50) 与 Pro Iter2 forward 收尾。

## 2026-12-07 11:52 夜间巡检 #26 — ★GLM Iter2 门控落地 (KEEP PREV, net=-1) → 已滚入 Iter3
- **★GLM Iter2 net_gate (launch.log)**: `net=-1 (rescue=38 regress=39, valid=337, cand_infra=0, net_matched=-1, cand_pass=38/337) vs best +0 → KEEP PREV (net↓)`。候选 2827 chars (delta+1031) 仍净负被拒; best 仍 = S₀。
  - 逐题 tally (net_val_iter2.jsonl, 事件字段): s0_infra=57, both_fail=92, neither=168, rescue=38, regress=39 → valid=337, net=38−39=−1。
  - **Iter1→Iter2 变化**: rescue 33→38 (+5), regress 40→39 (−1), both_fail 97→92 (−5, 5 道由双失败转 rescue/neither)。净收益从 −7 收敛到 −1, 但仍未过 S₀ 门。skill_iter2.md 2841B (iter1 2217B→iter2 2841B, 候选逐步变长)。
- **GLM 已滚入 Iter 3/3 [1/70]** (11:5x), 稳态推进。
- **Pro** (PID 93890): Iter 2/3 **[50/70]** (11:44), 仍慢推进, iter2 verdict 未落。
- 产物落盘 11:47:12: skill_iter2.md / experience_iter2.md / net_val_iter2.jsonl。无报错。
- 趋势判读: GLM 两轮 net<0 但收敛 (−7→−1); 若 Iter3 仍 ≤0, 最终冻结 = S₀ (evolver 未找到优于初始 scaffold 的 skill, 有效负结论)。继续观察 Iter3。

## 2026-12-07 16:21 夜间巡检 #27 — ★GLM 全流程完成并退出 (3 iter 全 KEEP PREV, 冻结 = S₀)
- **★GLM Iter3 net_gate (launch.log)**: `net=+0 (rescue=34 regress=34, valid=337, cand_infra=0, net_matched=+0, cand_pass=34/337) vs best +0 → KEEP PREV (net=)`。候选 2188 chars (delta+392) 净收益 0 = best, 因**不更短**(2188>1796)故 KEEP PREV。
  - 逐题 tally (net_val_iter3.jsonl): s0_infra=57, both_fail=96, neither=173, rescue=34, regress=34 → valid=337, net=0。
  - **三轮趋势**: iter1 net=−7 (33/40) → iter2 net=−1 (38/39) → iter3 net=0 (34/34)。逐步收敛到 0, 但始终未正 → best 始终 = S₀。
- **★最终冻结**: `best_skill: 1796 chars (S₀=1796, delta=+0)` → 冻结 `tf_global_skill.md` (1810B, 即 S₀ 原样)。`net_val_best.jsonl` 0B (rescue=0 regress=0, 因 best 就是 S₀ 自身无差异)。
- **结论**: GLM evolver 在 3 轮均未找到优于初始 scaffold 的 skill (净收益 −7→−1→0, 单调升至 0 但未过正门) → **有效负结论**: net_gate 正确拒绝了所有净非正候选。3 方法对比里 GLM-Evolver 等价于 GLM-S₀ (待 task #58 衔接)。
- **GLM 进程已退出** (PID 64337 gone)。产物齐全: skill_iter1/2/3.md, experience_iter1/2/3.md, net_val_iter1/2/3.jsonl, tf_global_skill.md。
- **Pro** (PID 93890): Iter2 forward 于 15:27 完成 (`S_new: 2800 chars delta+1004`), 现在 **val eval 长段** (15:27→16:25 已 58min, 8 socket :443 ESTAB + 8 worker poll, CPU 缓慢增长=正常评测推进, 非卡死)。iter2 verdict 待落。

## 2026-12-07 16:38 夜间巡检 #28 — ★异常: Pro Iter2 val_eval 进入未知无限 hang (py-spy 取证, 无超时保护)

- **判读更正**: #27 误判 "CPU 缓慢增长=正常推进"。16:25→16:38 实测 **CPU 非增长, utime+stime ≈0/30s** (从 3971→4339 上涨有滞后); std**out** 日志 mtime 冻结于 15:27:11 已 **71min**; **无** 任何 `net_val_iter2.jsonl` / iter2 verdict 落盘; 无子进程 (无 python3 eval driver 在跑)。
- **py-spy dump (--native, PID 93890)**: MainThread `as_completed` (eval_net L782→_batch L772) 等 future; 8 个 `ThreadPoolExecutor-142_{0..7}` **全部** 在 `run_one → chat_target → _chat_messages_impl(L328) → _post_chat_completion(L266) → urlopen → getresponse → do_open(http/client.py:1353) → begin(318) → _read_status(279) → ssl.read(1159) → recv_into(socket.py:1305) → poll(libc)`。即 **8 个 worker 全卡在等 HTTP 响应首字节** (`_read_status` 读状态行), 典型 "连接 ESTAB 但服务端不出响应头"。
- **关键漂移发现 (与 #184 判别口径冲突)**: #184 认定 Pro 慢窗自愈靠 `urlopen(timeout=300)`。但 Pro 非流式通道 socket 走 **`https_proxy=http://aios:***@aicloud-privoxy3.midea.com:8080`** 私有代理; `_post_chat_completion` 传 `timeout=300` 给 `urlopen(request, timeout=...)` (socket 层 timeout), 但卡在**代理返回响应头之前**的私有代理侧不会触发 socket timeout —— 代理已 ESTAB 但上游/本代理不流回数据则 `urlopen` 永不超时返回。8 worker × `retries=5` 都会无限启新请求 → 全队 stalled, 无总墙钟上限。
- **影响**: Pro Iter2 net_val 在 15:27 后 **实际未推进**(疑似 8 请求全部 hang 在同一时刻, 没有任何 worker 完成过题)。这不是 #184 自愈类, 是 **私有代理/网关侧无超时 hang**, 不会自动恢复, 需工程干预。
- **已遵循**: 不动运行进程 (未 kill/未重启)、不改算法/训练规模/候选/门控。下一步: 等 ~10min 再采样确认是否完全冻结 (排除瞬时慢), 若确认永久卡死 → 按 "保存候选产物 + 从 Iter2 断点恢复" 处置 (不重跑 Iter1): 候选 skill_iter2 = S_new 2800 字符 (已在内存打印但未落盘 → 需从 launch log `S_new: 2800 chars` + 重新构建, 或从 experience_iter2 重建), net_val 仅 Iter1 有 (jsonl 已落), Iter2 恢复从 eval_net 重跑。
- 日志见 `outputs/rq3/xmodel_evolver_pro_netgate_20261206_181350/_logs/pro_netgate.log` (71min 无写)。任务 #59 跟踪。
- **附带发现 (非阻塞)**: 另一进程 PID 4824 `skill_evolver_math_e.py` (B11 repair runE) 运行 24min, 与本实验无交互。

## 2026-12-07 16:50 夜间巡检 #28 续 — 永久死锁确认 + 重启前勘测 (含修正 #28 的错误假设)

**★ 修正**: #28 末段写的"从 Iter2 断点恢复, 不重跑 Iter1"**不可行**。evolver **无 mid-iter checkpoint**: Iter2 forward 产物 (skill_iter2.md/experience_iter2.md) **未落盘** (run dir 仅 iter1 文件), Iter2 候选只以 `S_new: 2800 chars` 文本存在于 log, 不可重建复用。故任何重启 = 从 Iter1 重跑。这是与"不重跑 Iter1"授权的**真实冲突**, 需用户裁决 (见末尾)。

**几轮巡检后仍死锁确认**:
- PID 93890 (etime 22h+) 存活, 但 log mtime 仍冻结 15:27:11, 无 net_val_iter2.jsonl。
- py-spy 再采样: main→eval_net→_batch(:772)/as_completed; 8 worker 仍**全在** `run_one(:533)→urlopen→getresponse→_read_status(:279)`。TID 70682-89 不变 → 永久阻塞确认 (非慢)。

**候选/产物**: Iter1 完整 (skill_iter1.md 3047B, net_val_iter1.jsonl 394 行, verdict `iter 1: net=-1 → KEEP PREV`)。Iter2 forward 完成 (S_new 2800 chars) 但 val_eval 死锁。**Iter1 KEEP PREV 结果本来就要重跑** (它已被 eval 并判定, 但重启后需重算)。

**耗时对照** (估算重启需求): GLM 同流程 skill_iter 落盘 06:38→11:47→16:21 → 每 iter ≈5h (含 forward ~1h + val eval ~3.5h + 缓冲)。Pro 更慢: 06-12-06 18:13 启动 → Iter1 完成 05:02 (11h, 含两线并发抢网关), Iter2 15:27 死锁。重启 3 iter 估 ~15-33h (看并发)。

**勘测结论**:
1. `eval_net` as_completed **无 per-future timeout** → 单 worker 死 I/O = 整体死锁 (根因 4, 见 issue #185)。
2. `urlopen(timeout=300)` socket 层超时 ≠ 请求总墙钟; 私有代理侧 hang 不触发。
3. **绕代理直连可行**: `unset https_proxy` 后直连 `aimpapi.midea.com:443`, Pro `/chat/completions` 实测 **1.1s PONG** (proxy 路径正是死因)。
4. Run E v3 (PID 4824) 同代理但 dist 包有 `timeout=120s`; run.log mtime 亦冻结 13:52 待复核, 但**无 daemon watchdog** (wall_seconds 只做 abort 记账, 不改 socket)。它的 `eval` 也用 as_completed 无 timeout → 同潜在风险, 但 before 前先不干扰 (用户对 Evolver net_gate 未授权改).

**处置待定 (需用户裁决, 已用 AskUserQuestion 提出)**: 重启须经断点重启或新 run; 须同时 (a) eval_net as_completed 加 timeout 记 infra, (b) 直连绕代理。未授权前**不 kill/不重启**不动作。

**Run E v3 复核结论 (16:52, 更正前面"疑似冻结")**: PID 4824 **在正常推进, 未死锁**。实际 out_dir = `outputs/livemath_runE_v3_warm_20261207_161243/` (非 cmdline 指向的 151726 旧目录; 之前看的是旧 run.log 故误判)。心跳: budget_ledger `n_requests` 30s 内 1000→1050 (+50), `updated` 实时刷新。40 线程中 34 在 RPM `acquire`(bucket 限速等待, 正常), 6 在 `_read_status` 等响应(流式正常)。墙钟 2295s ≈38min 烧 1050 请求 — **此为 RPM=20 每进程 bucket 的真实吞吐上限**, Pro 慢的主因是限速非死锁。Run E 不影响 Pro 处置, 但同样受代理 hang 潜在风险 (6 个 in-flight 若代理卡同样会卡), 暂无异常不干预。

---

## ✅ #185 已解决 + Pro 重启 (17:40 本轮, 更新上面"处置待定")

- 修复三处 (evolver 层, 不改 skillopt): `_call_with_wall_clock`(run_one 900s 墙钟) + eval_net `wait()` per-future 600s 墙钟(超时计 cand_infra) + `_daemon_executor`(daemon worker 防退出卡死)。断点续跑 `--resume_run`。Mock 2s/EXIT=0 PASS; 直连 proxy_bypass=True + Pro 探活 HTTP200/PONG 2.1s。详见 `memory/pro-evalnnet-deadlock-fix-20261207.md` 与 issue #185 修复段。
- 旧 run `run_20261206_181351` 无 iter*_state.json → 无法续, 按授权从 S₀ 新目录重跑: **PID 10556** → `outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036`。S₀=1796, fail池 192→170, train_n70/池170 覆盖3轮, val基线 0.7970 (hard294/394)。**Iter1 forward 进行中** ([1/70] 17:48)。旧产物 (_terminated_iter2_1719/, _stalled_iter2_20261207/) 全保留。
- **夜间 driver 已 ALL DONE 退出** (17:25): 它误按旧 PID 93890 判 Pro 结束。orchestrate tick 现改为 pgrep 锚定 `xmodel_evolver_pro_launch.py` + 读 restart 目录 run.log，不再认死 PID。重跑 tick 确认: `Pro net_gate Evolver alive (PID 10556) — 进度 [1/70]`。
- GLM 线: 已冻结 (3 iter 全 KEEP PREV, tf_global_skill.md=S₀, sha 88db15dc)。失败池重算幂等=326。GLM test s0 cache 2765 全 agent_ok=False (skip_test 占位, 未做正式 Test)。


后续状态 (进度快照/paired 复跑/夜间巡检 tick) 移至 [[rq3-overnight-status-20261207]] (2026-12-07 拆分)。

---

## 巡检 tick (2026-12-08 14:21, 0 API) — 无阶段转换, 记录一个冻结陷阱

**tick 结果**: `overnight_orchestrate.sh` 幂等 tick 正常。GLM 线已 `ALL DONE` (driver 12-07 17:25 exit); Pro 线 **live PID 10556** 在 Iter3 `[12/70]` train 生成中, 无报错, 无新阶段转换 (与上次 tick 同阶段)。GLM 失败池稳定 326 (clean 785, infra 0, BAD_IDS 0)。

**⚠ 冻结陷阱 (关键): 两个 Pro run dir 必须分清, 勿冻结错误产物**
- **LIVE = `xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036`** (PID 10556, 当前 Iter3 [12/70]) → **这是 #190 恢复的唯一目标**, iter3 尚未落盘。
- **STALE = `xmodel_evolver_pro_netgate_20261206_181350`** (PID 93890, **12-07 17:20 已终止**)。其 `_logs/pro_netgate.log` 的 `[70/70] … S_new 2800 chars` 是**已被主动终止/重启的旧跑**, 目录内有 `_terminated_iter2_1719/` + `_stalled_iter2_20261207/` 墓碑。**不可据其 log 冻结任何 Skill** (skill_iter2 当时未落盘, 仅 log 存文本, 按 #185 不复用)。
- 教训: 看 `pro_netgate.log` 写完 Iter3 不等于可冻结 —— 必须核对 log 所属 run dir 是否 = live PID 的 cwd, 且 PID 存活。

**下一步**: 等 live PID 10556 Iter3 落盘 (`iter3_state.json` done + `skill_iter3.md`) 且进程退出 → 走 #190 恢复 (RECOVER salvage iter1/2/3 + FREEZE 用评 net 全量复核 → frozen_test_s0_cache.json)。Pro SkillOpt Test (PID 115612) 仍在跑 (35min), 不打扰。

### tick 14:51 — 同阶段, 记录速率 (无转换/无错)
Pro live Iter3 [12/70]→[14/70] (30min 内 +2 题 ≈ 4 题/h) → 剩余 56 train + 全 val eval, **单 Iter3 还需 ~14h+**。GLM 不变 (ALL DONE)。PIDs 10556/115612 均活。按 prompt 条件(3)仅条件触发写盘: 本 tick 无新转换/无错, 仅记速率供夜间预期。

### tick 15:21 — Iter3 [14/70]→[17/70], 无转换/无错
GLM 不变(ALL DONE); Pro live PID10556 alive; SkillOpt Test PID115612 alive(1h35m); iter3 未落盘。

### tick 15:51 — Iter3 [17/70]→[21/70], 无转换/无错
GLM ALL DONE; PIDs 10556(22h)/115612(2h) alive; iter3 未落盘。

### tick 16:22 — Iter3 [21/70]→[24/70], 无转换/无错
GLM ALL DONE; PIDs alive; iter3 未落盘。

### tick 16:51 — Iter3 [24/70]→[28/70], 无转换/无错
GLM ALL DONE; PIDs 10556(23h)/115612(3h) alive; iter3 未落盘。

### tick 17:02 — 研究安排变更: GLM 研发线恢复为 P0 (用户裁决), 非空转巡检
用户裁决: GLM 实验版本已完成, 但研究线不关闭, 恢复 GLM 算法研发为 P0, 与 Pro 实验并行推进。
已启动 3 个 read-only 分析 agent (0 API), 覆盖任务 1-4:
  A. SkillOpt +8.83pp 成功机制 (skill 文本 diff + history/steps 生成-选择机制 + net_val 逐题)
  B. 326 失败池搜索覆盖/重复采样/经验多样性 (experience_iter1/2/3 9.9KB 近同 → merge 不动点核查)
  C. 真实算法实现对比 (当前 Evolver vs 历史 Arm1 成功的旧引擎 vs SkillOpt), 含 merge 实现与 git 变更史
Pro 状态: live PID 10556 在 Iter3 [30/70] train 生成中 (run.log mtime 16:58), PIDs 10556/115612 均活, iter3 未落盘。
交付目标: 下一版 Evolver 设计 (研究假设+实现+验证), 非统计报告。验证阶段允许独立分支实现 + Mock。
#190 恢复计划与两进程保持不变。

### tick 17:25 — Iter3 [30/70]→[32/70], 无转换/无错; 澄清陈旧日志
orchestrate tick @17:22:31 确认 GLM done (326 pool) / Pro alive。**更正** `_driver.log`(frozen Dec7 17:25 "ALL DONE" PID93890) 与 pro_netgate_20261206_181350 日志均属已作废首轮; live = restart_20261207_174034/run_20261207_174036, launch log 为 `outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run.log` (mtime 17:10)。
Pro 状态: iter1+iter2 均 KEEP PREV (net=0/−221); **Iter3 进行中 [32/70] train 生成** (run.log 17:10), 未落盘 iter3_state。PIDs 10556(23h44m)/115612(3h38m) alive。
#190 恢复**未就绪** (需 iter3 done + PID 10556 退出); 无冻结。按条件: 本 tick 无新阶段转换/无错。

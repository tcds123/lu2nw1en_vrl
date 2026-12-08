# Pro eval_net 死锁修复 + 断点续跑 + 重启 (#185, 2026-12-07)

## 问题 (#185)
Pro net_gate Evolver `run_20261206_181351` 在 Iter2 `eval_net` 永久阻塞 (PID 93890):
- 8 个 worker 全部卡在 `http.client._read_status` (等响应头), socket `read` 不触发超时。
- 主线程 `as_completed(futs)` 无 timeout → 永不返回。
- `urlopen(req, timeout=300)` 是**单次 socket 操作**超时, 头部阶段 stall 永远不命中 → 字典级死锁。
- TPE worker 非 daemon, atexit join → 即使主流程返回, 进程退出也被 hang worker 拖住。

## 修复 (全在 evolver 层, 不改 skillopt 源码)
文件 `rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py`:
1. `_call_with_wall_clock(fn, wall_sec, label)` — daemon 线程跑 fn, 主线程 join(wall_sec) 后仍 alive 即抛 TimeoutError。用于 `run_one` 包裹 (默认 `TF_RUN_ONE_WALL_SEC=900`)。
2. `eval_net._batch` 重写: `wait(pending, timeout=...)` 循环, 每 future 记录 `submit_ts`, 超 `TF_EVAL_FUT_WALL_SEC=600` 标 `pass_rate=-3.0, agent_ok=False, fail_reason="wall-clock-timeout"` → 计 **cand_infra (非模型失败)**, 不计 regress。`finally: shutdown(wait=False, cancel_futures=True)`。
3. `_DaemonThread` + `_daemon_executor` — daemon worker 的子类 TPE (weakref_cb 与 CPython stdlib 一致), 避免退出卡死。
4. **断点续跑**: forward 出 S_new 后、进入潜在阻塞的 eval_net **之前**落盘 `skill_iter{t}.md` / `experience_iter{t}.md` / `iter{t}_state.json(phase=pre_eval)`; eval 完成后写 `phase=done`(accepted/best_S/best_net)。新 flag `--resume_run DIR`: 恢复 best_S/best_net, 跳过 done 轮, 复用 pre_eval 的 S_new 免重训。

## 工程验证
- Mock `/tmp/mock_eval_net_timeout.py`: 2 题假装 hang 3s, 设 `TF_EVAL_FUT_WALL_SEC=2` → eval_net **2.0s 返回**, cand_infra=2, ok 题 rescue, 进程 **EXIT=0** 无 weakref traceback。PASS。
- 直连: env `no_proxy` 含 `aimpapi.midea.com` → `proxy_bypass=True`; Pro 端点探活 HTTP 200 / PONG / 2.1s。
- `ast.parse` SYNTAX OK。

## 旧 run 无法续跑
`run_20261206_181351` 无 `iter*_state.json` (修复前不存在 checkpoint) → 无法精确恢复 Iter1; 按授权从 S₀ 在**新目录**重跑完整 3 轮。

## 重启 (PID 10556)
- 目录 `outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/` (run_20261207_174036)。
- 命令 `xmodel_evolver_pro_launch.py --train-n 70 --iters 3 --g 4 --net_gate 1 --covering 1 --skip_test 1`。
- S₀=1796 chars; 失败池契约过滤 192→**170** (剔 infra/哨兵 22); train_n=70/池170 覆盖式 3 轮; val baseline S₀ pass=0.7970 (hard 294/394); train cache 复用 777 题; test cache 2765 占位 (skip_test)。
- Iter 1/3 已启动。旧产物 (`_terminated_iter2_1719/`, `_stalled_iter2_20261207/`) 全部保留未动。

## 关联
- Issue #185 (docs/phase2_issues_202611.md), issue #59 (Iter2 卡死判定), [[glm-netgate-evolver-final-20261207]]。

# RUNBOOK — APPS-Plus weekend 20261226-27 (A0fix-AR1)

工作目录 W = `outputs/weekend_20261226/appsplus/`。全部通过 `scripts/weekend_appsplus_controller.py`（单实例锁 `W/controller.lock`）驱动，
每步是 `scripts/weekend_appsplus.py <phase>` 的子进程；每个阶段独立 journal（sqlite, SafeJournal），可断点续跑。

## 启动 / 恢复
```bash
cd /data/zhuldz/lunwen
nohup python3 -u scripts/weekend_appsplus_controller.py >> outputs/weekend_20261226/appsplus/logs/controller.out 2>&1 &
# 状态: W/state.json, W/events.jsonl, W/logs/controller.log, W/STATUS.md
# 停止新派发: kill $(cat W/controller.lock)  (在途请求按超时结算)；恢复: 上面同一条命令(同一 lock 存在时 flock 会拒绝双写)
```
手动分步（均已支持重复调用）:
```
python3 scripts/weekend_appsplus.py evidence
python3 scripts/weekend_appsplus.py diagnose
python3 scripts/weekend_appsplus.py revise
python3 scripts/weekend_appsplus.py gate --workers 8
python3 scripts/weekend_appsplus.py mini --arm AR1 --subset mini_dev --skill W/diagnosis/candidate_AR1.md --out W/mini559/AR1 --workers 8
python3 scripts/weekend_appsplus.py select
# freeze -> mini241 -> test1965 -> test559rt -> parent control -> direct -> analyze  (via controller phases)
```
环境: `APPS_GLM_RPM`(默认 8) `APPS_GLM_BURST`(2) `APPS_WORKERS`(8)。凭据从 `configs/models_aimp.local.yaml` 运行时读取，不落盘。

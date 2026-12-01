#!/usr/bin/env python3
"""E full run 边界安全监控 (不干预, 仅诊断).

运行中 E (PID 34946) 加载的是 16:05 版本, 未含 BudgetExceeded re-raise 修复.
若 E 在 iter4-6 触及 60k calls / 36h wall 硬停边界, 旧版 eval_paired 会吞 BudgetExceeded 成
abandoned → 进程卡死. 本脚本诊断 E 是否接近边界 / 是否已卡死, 输出处置建议.

用法: python3 rl/train/verl1/skill_evolution/monitor_e_boundary.py [PID] [RUN_DIR]
  默认 PID=34946, RUN_DIR 自动取最新.
"""
import json, os, sys, time, subprocess

PID = int(sys.argv[1]) if len(sys.argv) > 1 else 34946
RUN_GLOB = "rl/train/verl1/outputs/livemath_runE_v32_20261128_161015/run_*"
LOG = "rl/train/verl1/outputs/livemath_runE_v32_20261128_161015.log"

def latest_run():
    import glob
    rs = sorted(glob.glob(RUN_GLOB))
    return rs[-1] if rs else None

run_dir = sys.argv[2] if len(sys.argv) > 2 else latest_run()

# 1. 进程存活?
try:
    with open(f"/proc/{PID}/stat") as f:
        stat = f.read().split()
        state_ch = stat[2]  # R/S/D/Z/T
        alive = True
except (FileNotFoundError, ProcessLookupError):
    alive, state_ch = False, "-"

# 2. 预算
budget = {}
if run_dir and os.path.exists(f"{run_dir}/budget_ledger.json"):
    budget = json.load(open(f"{run_dir}/budget_ledger.json"))
n_calls = budget.get("n_requests", 0)
wall = budget.get("wall_elapsed", 0)
calls_pct = 100 * n_calls / 60000
wall_pct = 100 * wall / 129600

# 3. 进程死锁征兆: log 最近修改时间 + n_budget_exceeded
log_mtime = os.path.getmtime(LOG) if os.path.exists(LOG) else 0
log_stale_s = time.time() - log_mtime
n_bud = 0
n_abandoned = 0
if os.path.exists(LOG):
    with open(LOG, errors="replace") as f:
        for ln in f:
            if "n_budget_exceeded" in ln:
                try: n_bud = max(n_bud, int(ln.split("n_budget_exceeded")[1].split("=")[1].split(",")[0].strip()))
                except: pass
            if "abandoned" in ln and "n_abandoned" in ln:
                try: n_abandoned = max(n_abandoned, int(ln.split("n_abandoned")[1].split("=")[1].split(",")[0].strip()))
                except: pass

# 4. 诊断
# 修正: 运行中E的风险不是"卡死"而是"静默退化为全abandoned".
# 旧tf_global的run_one except Exception吞BudgetExceeded → eval_paired全abandoned →
# n_requests继续增但无有效评估, E handler(L4565)永不触发. 信号: n_abandoned激增.
warn_calls = n_calls > 55000
warn_wall = wall > 34 * 3600
stale = alive and log_stale_s > 600  # log 10min 无更新 (facet_edit评估期正常, 不单独告警)
abandoned_spike = n_abandoned > 50  # abandoned 激增 = 预算耗尽被吞的信号
degraded = alive and (abandoned_spike or (warn_calls and n_abandoned > 20) or (warn_wall and n_abandoned > 20))

print(f"=== E 边界监控 ({time.strftime('%H:%M')}) ===")
print(f"  PID {PID}: {'ALIVE(' + state_ch + ')' if alive else 'DEAD/EXITED'}")
print(f"  run_dir: {run_dir}")
print(f"  calls: {n_calls}/60000 ({calls_pct:.1f}%)  wall: {wall/3600:.1f}h/36h ({wall_pct:.1f}%)")
print(f"  log 最近更新: {log_stale_s:.0f}s 前  {'(stale>600s, facet_edit评估期正常)' if stale else 'OK'}")
print(f"  n_budget_exceeded: {n_bud}  n_abandoned: {n_abandoned}  {'⚠️ 激增' if abandoned_spike else ''}")
print()
if not alive:
    print("  → 进程已退出. 检查是否正常完成 (exit 0) 或异常.")
    print("    正常: best_skill_evolved.md 存在 + evolver_log.json 6 iters")
    print("    异常: 检查 log 尾部 traceback")
elif degraded:
    print("  🚨 疑似预算耗尽静默退化 (abandoned激增): 旧tf_global吞BudgetExceeded.")
    print("    表现: n_requests仍增但全abandoned, 无有效评估, handler不触发.")
    print("    处置: (1) 确认 n_abandoned 持续增 + delta/CI 全0 (2) kill -TERM %d" % PID)
    print("    (3) 确认 checkpoint: ls %s/best_skill_iter*.md %s/evolver_log.json" % (run_dir, run_dir))
    print("    (4) resume (新进程加载修复版tf_global): ")
    print("        cd rl/train/verl1/skill_evolution && python -u skill_evolver_math_e.py \\")
    print("          --resume %s --iters <剩余轮数> [同 full 其余参数]" % run_dir)
elif warn_calls or warn_wall:
    print("  ⚠️ 接近硬停边界 (calls>55k 或 wall>34h): 加强观察 n_abandoned.")
    print("    若 n_abandoned 激增 (>50), 说明预算耗尽被旧版吞, 需方案 B 安全停止.")
else:
    print("  ✅ 正常, 未接近边界. 继续监控.")

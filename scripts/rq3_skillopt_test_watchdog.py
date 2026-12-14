#!/usr/bin/env python3
"""#193 Watchdog: 监控 SkillOpt Test runner, cache 超 STALL 秒无增长则 kill 并原样重启。

cache 每 5 次完成即落盘 (runner main loop), 因此"cache mtime 停涨 > STALL"= 整体停滞。
runner 的 todo=缓存差集, 重启零损失、不重复有效行。仅重启本脚本拉起的同一条命令。

用法: python rq3_skillopt_test_watchdog.py <runner_pid> <cache_path> <stall_sec> -- <runner argv...>
"""
import os, sys, time, signal, subprocess

def cache_age(path):
    try:
        return time.time() - os.path.getmtime(path)
    except OSError:
        return 0.0

def main():
    pid = int(sys.argv[1]); cache = sys.argv[2]; stall = int(sys.argv[3])
    sep = sys.argv.index("--")
    argv = sys.argv[sep + 1:]
    import datetime
    _ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M")
    log = open(cache.rsplit("/", 1)[0] + f"/_logs/wd_{_ts}.log", "a", buffering=1)
    restarts = 0
    while True:
        time.sleep(20)
        alive = os.path.exists(f"/proc/{pid}")
        age = cache_age(cache)
        if alive and age <= stall:
            continue
        if alive:
            msg = f"[wd] cache 停涨 {int(age)}s > {stall}s → kill {pid}"
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            time.sleep(8)
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            msg = f"[wd] pid {pid} 已退出 → 重启 (第 {restarts + 1} 次)"
        restarts += 1
        log.write(msg + "\n")
        pid = subprocess.Popen(argv, stdout=log, stderr=log).pid
        log.write(f"[wd] new pid {pid}\n")

if __name__ == "__main__":
    main()

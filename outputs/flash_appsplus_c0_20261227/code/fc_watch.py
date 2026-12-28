#!/usr/bin/env python3
"""Read-only watchdog for the Flash C0 experiment: prints a compact status snapshot (no API, no writes to protocol state).

Exit code 0 always (monitor-friendly). Use:  python3 code/fc_watch.py   or via cron/systemd timer.
Checks: controller/runner PIDs from state/controller.lock and /proc; phase; quota (requests, tokens, wall left);
ledger receipt/reserved counts per stage; last log lines; warns if controller dead or no progress for >20 min.
"""
import json, os, sqlite3, sys, time
from pathlib import Path

EXP = Path('/data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227')
STATE = EXP / 'state'

def rd(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default

def main():
    now = time.time(); out = []
    st = rd(STATE / 'state.json', {}) or {}
    q = rd(STATE / 'quota.json', {}) or {}
    pid = st.get('controller_pid') or (int(Path(STATE / 'controller.lock').read_text().strip()) if (STATE / 'controller.lock').exists() and Path(STATE / 'controller.lock').read_text().strip().isdigit() else None)
    alive = bool(pid and Path(f'/proc/{pid}').exists())
    children = []
    if alive:
        for p in Path('/proc').iterdir():
            if p.name.isdigit():
                try:
                    stat = (p / 'stat').read_text().split(') ', 1)[1].split()
                    if int(stat[1]) == pid:
                        children.append((int(p.name), (p / 'cmdline').read_text().replace('\0', ' ').strip()))
                except Exception:
                    pass
    t0 = q.get('t0_epoch'); elapsed = (now - t0) / 3600 if t0 else None
    wall_left = (48 * 3600 - (now - t0)) / 3600 if t0 else None
    age = '-'
    try:
        import calendar
        age = round((now - calendar.timegm(time.strptime(st.get('updated') or '', '%Y-%m-%dT%H:%M:%SZ'))) / 60, 1)
    except Exception:
        pass
    keys = [k for k in ('s0_train', 's0_gate', 'evo', 'ar_evidence', 'ar', 'gate_r', 'mini_p', 'mini_r', 'selection', 'frozen', 'eval_S', 'eval_K', 'eval_P', 'eval_R') if st.get(k) is not None]
    out.append(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} | controller pid={pid} alive={alive} phase={st.get("current_phase")} state={st.get("controller_state")} age_min={age} done_keys={keys}')
    out.append(f'children={[(c[0], c[1].split("fc_runner.py ")[-1][:40]) for c in children]}')
    out.append(f'quota requests={q.get("requests")} tokens={q.get("tokens")} elapsed_h={round(elapsed,2) if elapsed else "-"} wall_left_h={round(wall_left,2) if wall_left else "-"} rate/min={round(q.get("requests",0)/((now-t0)/60),2) if t0 else "-"}')
    for lg in sorted(STATE.glob('ledger_*.sqlite')):
        try:
            con = sqlite3.connect(lg)
            c = dict(con.execute('select status,count(*) from calls group by status').fetchall())
            out.append(f'{lg.name}: {c if c else "(no rows)"}')
        except Exception as e:
            out.append(f'{lg.name}: ERR {e}')
    for name in ('controller.log', 's0.out', 'evolve.out', 'eval.out', 'analyze.out'):
        p = EXP / 'logs' / name
        if p.exists():
            lines = p.read_text(errors='ignore').strip().splitlines()
            out.append(f'logs/{name} last: {lines[-1][:160] if lines else "(empty)"}')
    # staleness: newest ledger mtime
    newest = 0
    for lg in STATE.glob('ledger_*.sqlite'):
        newest = max(newest, lg.stat().st_mtime)
    if newest and now - newest > 1200 and alive:
        out.append(f'WARN: no ledger write for {round((now-newest)/60)} min')
    if not alive and st.get('controller_state') == 'running':
        out.append('WARN: controller not alive but state=running -> resume with: cd outputs/flash_appsplus_c0_20261227 && FC_RPM=24 nohup python3 -u code/fc_controller.py >> logs/controller.out 2>&1 &')
    print('\n'.join(out))

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Human-visible monitor page for the Flash APPS-Plus C0 experiment (read-only, no API).

Generates outputs/flash_appsplus_c0_20261227/MONITOR.html (a self-contained snapshot) and prints a
short text dashboard.  Run in a loop (code/monitor_loop.sh) so it refreshes every 60s while the
experiment runs; open the file in a browser / IDE preview to watch progress.
"""
from __future__ import annotations
import json, os, sqlite3, time, html
from pathlib import Path

EXP = Path('/data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227')
STATE = EXP / 'state'; LOGS = EXP / 'logs'
OUT_HTML = EXP / 'MONITOR.html'
OUT_TXT = EXP / 'RUN_STATUS.md'


def rd(p, d=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return d


def tail(path, n=8):
    try:
        lines = Path(path).read_text(errors='ignore').strip().splitlines()
        return lines[-n:]
    except Exception:
        return []


def pid_alive(pid):
    try: return pid and Path(f'/proc/{int(pid)}').exists()
    except Exception: return False


def snapshot():
    now = time.time()
    st = rd(STATE / 'state.json', {}) or {}
    q = rd(STATE / 'quota.json', {}) or {}
    man = rd(EXP / 'manifest.json', {}) or {}
    fz = rd(EXP / 'freeze/FREEZE.json')
    t0 = q.get('t0_epoch')
    elapsed_h = (now - t0) / 3600 if t0 else 0.0
    wall_left_h = 48 - elapsed_h if t0 else None
    req = q.get('requests', 0); tok = q.get('tokens', 0)
    rate = req / (elapsed_h * 60) if elapsed_h > 0.02 else 0.0
    cpid = st.get('controller_pid') or rd(STATE / 'controller.lock')
    alive = pid_alive(cpid)
    children = []
    if alive:
        for p in Path('/proc').iterdir():
            if p.name.isdigit():
                try:
                    stat = (p / 'stat').read_text().split(') ', 1)[1].split()
                    if int(stat[1]) == int(cpid):
                        cmd = (p / 'cmdline').read_text().replace('\0', ' ').strip()
                        children.append((int(p.name), cmd))
                except Exception:
                    pass
    ledgers = {}
    for lg in sorted(STATE.glob('ledger_*.sqlite')):
        try:
            con = sqlite3.connect(f'file:{lg}?mode=ro', uri=True)
            rows = con.execute('select status,count(*) from calls group by status').fetchall()
            rows += con.execute("select role, count(*) from (select json_extract(request,'$.role') role from calls where status='receipt') group by role").fetchall() if False else []
            ledgers[lg.stem] = dict(rows)
        except Exception as e:
            ledgers[lg.stem] = {'err': str(e)[:40]}
    # progress per phase from runner logs
    s0_log = tail(LOGS / 's0.out', 2)
    ctrl_log = tail(LOGS / 'controller.log', 3)
    newest = 0.0
    for lg in STATE.glob('ledger_*.sqlite'):
        newest = max(newest, lg.stat().st_mtime)
    stale_min = (now - newest) / 60 if newest else None
    # eval partial progress from ledgers FORM by arm prefix if present
    form = {}
    try:
        con = sqlite3.connect(f'file:{STATE / "ledger_FORM.sqlite"}?mode=ro', uri=True)
        for k, v in con.execute("select substr(id, 1, 17), count(*) from calls where status='receipt' group by 1").fetchall():
            form[k] = v
    except Exception:
        pass
    return dict(now=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now)), st=st, q=q, man=man, fz=fz,
                t0=t0, elapsed_h=elapsed_h, wall_left_h=wall_left_h, req=req, tok=tok, rate=rate,
                cpid=cpid, alive=alive, children=children, ledgers=ledgers, s0_log=s0_log, ctrl_log=ctrl_log,
                stale_min=stale_min, form=form)


def text_dashboard(s):
    st = s['st']
    lines = []
    lines.append(f"# Flash APPS-Plus C0 — RUN_STATUS ({s['now']})")
    lines.append('')
    lines.append(f"- Controller: pid={s['cpid']} alive={s['alive']} phase=**{st.get('current_phase')}** state={st.get('controller_state')}")
    lines.append(f"- Quota: requests **{s['req']}** / 18000 | tokens **{s['tok']:,}** / 150,000,000 | elapsed {s['elapsed_h']:.2f}h / 48h (left {s['wall_left_h']:.1f}h) | rate {s['rate']:.1f} req/min")
    if s['t0']:
        lines.append(f"- T0 (first real request): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(s['t0']))}; deadline: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(s['t0']+48*3600))}")
    for k in ('s0_train', 's0_gate', 'evo', 'ar_evidence', 'ar', 'gate_r', 'mini_p', 'mini_r', 'selection', 'frozen', 'eval_S', 'eval_K', 'eval_P', 'eval_R'):
        if st.get(k) is not None:
            v = json.dumps(st[k], ensure_ascii=False)
            lines.append(f"- {k}: {v[:300]}")
    if s['fz']:
        lines.append(f"- **F = {s['fz'].get('F')}**; arms: {list(s['fz'].get('arms', {}).keys())}")
    lines.append(f"- Ledgers: {s['ledgers']}")
    if s['form']:
        lines.append(f"- FORM partial (per arm prefix): {s['form']}")
    lines.append('')
    lines.append('Last runner log:')
    for l in s['s0_log']: lines.append('  ' + l[:200])
    lines.append('Last controller log:')
    for l in s['ctrl_log']: lines.append('  ' + l[:200])
    if s['stale_min'] is not None and s['stale_min'] > 20:
        lines.append(f"\n⚠ WARNING: no ledger write for {s['stale_min']:.0f} min")
    if not s['alive'] and st.get('controller_state') == 'running':
        lines.append('\n⚠ WARNING: controller not alive while state=running. Resume: cd outputs/flash_appsplus_c0_20261227 && FC_RPM=24 nohup python3 -u code/fc_controller.py >> logs/controller.out 2>&1 &')
    return '\n'.join(lines) + '\n'


def html_page(s):
    st = s['st']
    def esc(x): return html.escape(str(x))
    rows = []
    def add(k, v, cls=''):
        rows.append(f'<tr><td class="k">{esc(k)}</td><td class="{cls}">{esc(v)}</td></tr>')
    add('Updated (UTC)', s['now'])
    add('Controller', f"pid {s['cpid']} · alive={s['alive']} · phase {st.get('current_phase')} · state {st.get('controller_state')}")
    add('Children', '; '.join(f"{p}: {c.split('fc_runner.py ')[-1][:60]}" for p, c in s['children']) or '(none)')
    add('Quota requests', f"{s['req']} / 18000  ({100*s['req']/18000:.1f}%)")
    add('Quota tokens', f"{s['tok']:,} / 150,000,000  ({100*s['tok']/150_000_000:.1f}%)")
    add('Elapsed / left', f"{s['elapsed_h']:.2f}h / {s['wall_left_h']:.1f}h (48h wall)")
    add('Throughput', f"{s['rate']:.1f} req/min")
    add('Ledgers', json.dumps(s['ledgers'], ensure_ascii=False))
    if s['fz']:
        add('Frozen F', f"{s['fz'].get('F')}  arms={list(s['fz'].get('arms', {}).keys())}")
    for k in ('s0_train', 's0_gate', 'evo', 'ar_evidence', 'ar', 'gate_r', 'mini_p', 'mini_r', 'selection', 'frozen', 'eval_S', 'eval_K', 'eval_P', 'eval_R'):
        if st.get(k) is not None:
            add(k, json.dumps(st[k], ensure_ascii=False)[:600])
    # progress bars for eval
    html_rows = ''.join(rows)
    logs = '\n'.join(s['s0_log'] + ['---'] + s['ctrl_log'])
    warn = ''
    if s['stale_min'] is not None and s['stale_min'] > 20:
        warn = f"<p class=warn>⚠ no ledger write for {s['stale_min']:.0f} min</p>"
    if not s['alive'] and st.get('controller_state') == 'running':
        warn += '<p class=warn>⚠ controller not alive while state=running</p>'
    return f"""<!doctype html><html><head><meta charset=utf-8><title>Flash C0 monitor</title>
<meta http-equiv=refresh content=60>
<style>body{{font-family:system-ui,monospace;margin:24px;background:#111;color:#ddd}}table{{border-collapse:collapse;width:100%}}td,th{{padding:6px 10px;border-bottom:1px solid #333;vertical-align:top}}td.k{{color:#8cf;width:220px;white-space:nowrap}}pre{{background:#1c1c1c;padding:10px;overflow:auto}}.warn{{color:#f88;font-weight:bold}}h1{{font-size:18px}}</style></head>
<body><h1>Flash APPS-Plus C0 experiment — live monitor (auto-refresh 60s, snapshot {esc(s['now'])})</h1>
{warn}
<table>{html_rows}</table>
<h3>Recent logs</h3><pre>{esc(logs)}</pre>
<p style="color:#888">Snapshot generated by code/monitor_page.py (read-only). Refreshed by code/monitor_loop.sh every 60s.</p>
</body></html>
"""


def main():
    s = snapshot()
    txt = text_dashboard(s)
    OUT_TXT.write_text(txt)
    OUT_HTML.write_text(html_page(s))
    print(txt)


if __name__ == '__main__':
    main()

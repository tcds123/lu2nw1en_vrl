#!/usr/bin/env python3
"""APPS-Plus weekend 20261226-27 — unattended controller (A0fix-AR1).

Runs the full programme end to end, resuming from journals after any crash:
  1. evidence (idempotent)
  2. diagnose (one LLM call; journal-resumed)
  3. revise   (one LLM call -> candidate_AR1.md)
  4. gate337  (candidate vs historical S0; only if candidate != P)
  5. mini559  (candidate; diagnostic even if gate rejected)
  6. select   (preregistered rule; write freeze/)
  7. freeze   (freeze doc + hashes, BEFORE reading any new 241/Test score)
  8. mini241  (first slice of the formal evaluation; 241 qids)
  9. test     (remaining 2524 qids: 1965 outside Mini800 first, then 559 formal re-test)
 10. if AR1 selected: P control on Mini241 (then remaining if resources allow)
 11. if Direct is pre-registered (AR1 gate-promoted AND Mini559>=365): direct (1 call) + mini559 + optional mini241
 12. analyze/report: WEEKEND_REPORT.md, CSVs, TeX; then exit.

Each step is a separate subprocess of scripts/weekend_appsplus.py so an exception stops only that step and the
controller decides (retry with backoff / wait for deadline / continue to the next independent step).
A single-instance lock (outputs/weekend_20261226/appsplus/controller.lock) prevents double running.
No Flash/Pro/math-line access.  Deadline: T0+48h; before that, every new dispatch is allowed.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
W = ROOT / 'outputs/weekend_20261226/appsplus'
PY = sys.executable
SCRIPT = str(ROOT / 'scripts/weekend_appsplus.py')
DEADLINE = None
WORKERS = int(os.environ.get('APPS_WORKERS', '8'))
LOG = W / 'logs' / 'controller.log'


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f'[{now()}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def state():
    try:
        return json.loads((W / 'state.json').read_text())
    except Exception:
        return {}


def set_state(**kw):
    st = state(); st.update(kw); st['updated'] = now()
    p = W / 'state.json'; tmp = p.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1)); os.replace(tmp, p)


def run(cmd, timeout=None, label=''):
    log(f'RUN {label}: {" ".join(map(str, cmd))}')
    t0 = time.time()
    try:
        r = subprocess.run(list(map(str, cmd)), timeout=timeout)
        log(f'END {label}: rc={r.returncode} wall={time.time()-t0:.0f}s')
        return r.returncode
    except subprocess.TimeoutExpired:
        log(f'TIMEOUT {label} after {timeout}s'); return 124


def deadline_passed():
    st = state()
    dl = st.get('deadline_utc')
    if not dl:
        return False
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) >= dl


def main():
    W.mkdir(parents=True, exist_ok=True)
    (W / 'logs').mkdir(parents=True, exist_ok=True)
    lockf = open(W / 'controller.lock', 'w')
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('another controller is running; exit'); return 1
    lockf.write(str(os.getpid())); lockf.flush()
    log(f'controller start pid={os.getpid()} workers={WORKERS}')
    set_state(controller_pid=os.getpid(), controller_state='running')
    steps_path = W / 'plan.json'
    plan = json.loads(steps_path.read_text()) if steps_path.exists() else None
    pc = ROOT / 'scripts'

    def status_line():
        return state()

    # All steps are implemented as idempotent sub-processes; we loop until done/deadline.
    steps_done = set(state().get('steps_done', []))
    phases = ['evidence', 'diagnose', 'revise', 'gate', 'mini559', 'select', 'freeze', 'verify241', 'test', 'parent_control', 'direct', 'analyze']
    idx = 0
    retries = {}
    while idx < len(phases):
        ph = phases[idx]
        if ph in steps_done:
            idx += 1; continue
        if deadline_passed():
            log('deadline passed: stop new dispatch'); break
        st = state(); old = retries.get(ph, 0)
        ok = False
        try:
            if ph == 'evidence':
                ok = run([PY, SCRIPT, 'evidence'], timeout=600, label=ph) == 0
            elif ph == 'diagnose':
                if (W / 'diagnosis' / 'diagnosis_output.txt').exists() and (W / 'diagnosis' / 'diagnosis_meta.json').exists():
                    ok = json.loads((W / 'diagnosis' / 'diagnosis_meta.json').read_text()).get('ok', False)
                else:
                    ok = run([PY, SCRIPT, 'diagnose'], timeout=7200, label=ph) == 0
            elif ph == 'revise':
                if (W / 'diagnosis' / 'revise_meta.json').exists():
                    ok = json.loads((W / 'diagnosis' / 'revise_meta.json').read_text()).get('ok', False)
                else:
                    ok = run([PY, SCRIPT, 'revise'], timeout=7200, label=ph) == 0
            elif ph == 'gate':
                g = None
                try:
                    g = json.loads((W / 'gate' / 'gate_row.json').read_text())
                except Exception:
                    pass
                if g is None:
                    ok = run([PY, SCRIPT, 'gate', '--workers', WORKERS], timeout=7200, label=ph) == 0
                else:
                    ok = True
            elif ph == 'mini559':
                p = W / 'mini559' / 'AR1' / 'result.json'
                if p.exists():
                    ok = True
                else:
                    ok = run([PY, SCRIPT, 'mini', '--arm', 'AR1', '--subset', 'mini_dev', '--skill', W / 'diagnosis' / 'candidate_AR1.md', '--out', W / 'mini559' / 'AR1', '--workers', WORKERS], timeout=7200, label=ph) == 0
            elif ph == 'select':
                g = json.loads((W / 'gate' / 'gate_row.json').read_text())
                if g.get('same_as_P'):
                    # NO_CHANGE: selection = P without Mini559
                    out = {'gate': g, 'mini559_ar1': None, 'mini559_p': 347, 'decision': {'winner': 'P', 'rule': 'NO_CHANGE/same as P: reuse parent', 'tier': 'same_skill'}, 'at': now()}
                    (W / 'selection.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
                    ok = True
                else:
                    ok = run([PY, SCRIPT, 'select', '--gate', W / 'gate' / 'gate_row.json', '--mini', W / 'mini559' / 'AR1' / 'result.json', '--out', W / 'selection.json'], timeout=300, label=ph) == 0
            elif ph == 'freeze':
                import importlib.util
                spec = importlib.util.spec_from_file_location('wk_freeze', str(ROOT / 'scripts' / 'weekend_appsplus_freeze.py'))
                m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
                ok = bool(m.do_freeze())
            elif ph == 'verify241':
                sel = json.loads((W / 'selection.json').read_text())
                full_ident = freeze_winner_path() if False else None
                import importlib.util
                spec = importlib.util.spec_from_file_location('wk_run', str(ROOT / 'scripts' / 'weekend_appsplus_run.py'))
                m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
                ok = m.run_verify241(workers=WORKERS)
            elif ph == 'test':
                import importlib.util
                spec = importlib.util.spec_from_file_location('wk_run', str(ROOT / 'scripts' / 'weekend_appsplus_run.py'))
                m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
                ok = m.run_test_rest(workers=WORKERS)
            elif ph == 'parent_control':
                import importlib.util
                spec = importlib.util.spec_from_file_location('wk_run', str(ROOT / 'scripts' / 'weekend_appsplus_run.py'))
                m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
                ok = m.run_parent_control(workers=WORKERS)
            elif ph == 'direct':
                import importlib.util
                spec = importlib.util.spec_from_file_location('wk_run', str(ROOT / 'scripts' / 'weekend_appsplus_run.py'))
                m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
                ok = m.run_direct(workers=WORKERS)
            elif ph == 'analyze':
                ok = run([PY, SCRIPT, 'analyze'], timeout=1800, label=ph) == 0
        except Exception as e:
            log(f'EXC in {ph}: {type(e).__name__}: {e}')
            ok = False
        if ok:
            steps_done.add(ph); set_state(steps_done=sorted(steps_done), current_phase=ph, last_ok=now())
            log(f'phase {ph} DONE')
            idx += 1; retries[ph] = 0
        else:
            retries[ph] = old + 1
            log(f'phase {ph} not done (attempt {retries[ph]}), backoff')
            if old + 1 >= 6:
                log(f'phase {ph} giving up after retries -> skip')
                steps_done.add(ph + '_failed'); idx += 1; continue
            time.sleep(min(900, 60 * (2 ** min(old, 4))))
    if deadline_passed():
        set_state(controller_state='deadline')
    else:
        set_state(controller_state='finished')
    log('controller exit')
    return 0


def freeze_winner_path():
    return None


if __name__ == '__main__':
    sys.exit(main())

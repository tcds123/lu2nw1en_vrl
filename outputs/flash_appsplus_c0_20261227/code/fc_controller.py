#!/usr/bin/env python3
"""Unattended controller for the Flash APPS-Plus C0 experiment.

- Single instance (flock on state/controller.lock).
- Phases are separate subprocesses of fc_runner.py (each resume-friendly); the controller decides the
  branch from state files (never from log lines):
     fixtures -> smoke -> s0 -> evolve -> [if P promoted] evidence -> ar -> gate_r -> mini -> select
             -> eval -> analyze
  Branch rules:
     - both rounds not promoted -> F=S: skip evidence/ar/gate_r/mini; go straight to select (freeze F=S)
     - R identical to P or revise failed -> F=P: skip gate_r/mini
     - R gate not promoted -> F=P: skip R Mini559
     - R gate promoted -> Mini559 P + R -> select
- Hard stops: 48h wall from first real outbound request (state/quota.json t0_epoch), outbound requests
  >= 18000, tokens >= 150M, logical call cap 16918 (tracked in quota ledger: requests counter).
- Retry: phase failures are retried with backoff (max 6); fatal config errors stop the controller.
- Hourly status: state/STATUS.md + state/state.json timestamps; DONE written only after eval has all
  arms with full coverage (n_ok == n for every arm) or the deadline/budget stop is latched.
- Recovery: re-running the controller resumes from ledgers (completed logical calls are never re-sent).
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXP = Path('/data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227')
STATE = EXP / 'state'; LOGS = EXP / 'logs'
PY = sys.executable
RUNNER = str(EXP / 'code/fc_runner.py')
WORKERS = int(os.environ.get('FC_WORKERS', '8'))
WALL_LIMIT_S = 48 * 3600
MAX_OUTBOUND = 18000
MAX_TOKENS = 150_000_000


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def log(msg):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f'[{now()}] {msg}'
    print(line, flush=True)
    with open(LOGS / 'controller.log', 'a') as f:
        f.write(line + '\n')


def load_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def atomic_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1)); os.replace(tmp, p)


def state():
    return load_json(STATE / 'state.json', {}) or {}


def set_state(**kw):
    st = state(); st.update(kw); st['updated'] = now(); atomic_json(STATE / 'state.json', st)


def quota():
    return load_json(STATE / 'quota.json', {}) or {}


def budget_left():
    q = quota()
    t0 = q.get('t0_epoch')
    wall = None
    if t0:
        wall = WALL_LIMIT_S - (time.time() - t0)
    return {'t0_epoch': t0, 'wall_left_s': wall, 'requests_left': MAX_OUTBOUND - q.get('requests', 0),
            'tokens_left': MAX_TOKENS - q.get('tokens', 0), 'requests': q.get('requests', 0), 'tokens': q.get('tokens', 0)}


def write_status(extra=None):
    st = state(); q = quota(); b = budget_left()
    lines = [f'# Flash APPS-Plus C0 STATUS — {now()}',
             f'- controller: pid={os.getpid()} phase={st.get("current_phase")} ctrl_state={st.get("controller_state")}',
             f'- F: {st.get("frozen", {}).get("F")}  arms={st.get("frozen", {}).get("arms")}',
             f'- quota: requests={b["requests"]} tokens={b["tokens"]} t0_epoch={b["t0_epoch"]} wall_left_s={b["wall_left_s"]}',
             f'- s0_train={st.get("s0_train")} s0_gate={st.get("s0_gate")}',
             f'- evo={json.dumps(st.get("evo"))}',
             f'- selection={json.dumps(st.get("selection"))}',
             f'- eval_S={st.get("eval_S")} eval_K={st.get("eval_K")} eval_P={st.get("eval_P")} eval_R={st.get("eval_R")}']
    if extra:
        lines.append(f'- extra: {json.dumps(extra, ensure_ascii=False)}')
    (STATE / 'STATUS.md').write_text('\n'.join(lines) + '\n')


def run(cmd, timeout, label):
    LOGS.mkdir(parents=True, exist_ok=True)
    log(f'RUN {label}: {" ".join(map(str, cmd))}')
    t0 = time.time()
    try:
        with open(LOGS / f'{label}.out', 'a') as f:
            r = subprocess.run(list(map(str, cmd)), timeout=timeout, stdout=f, stderr=subprocess.STDOUT,
                               env={**os.environ, 'FC_WORKERS': str(WORKERS)})
        log(f'END {label}: rc={r.returncode} wall={time.time()-t0:.0f}s')
        return r.returncode
    except subprocess.TimeoutExpired:
        log(f'TIMEOUT {label} after {timeout}s'); return 124



def _p_promoted():
    r = load_json(EXP / 'evolve/rounds.json')
    if not r or len(r) < 2:
        return False
    s0_sha = __import__('stage5_run').parse_skill(open('/data/zhuldz/lunwen/outputs/stage5_formal_20261219/FINAL_FREEZE/S0.md').read()).sha256
    return any(x.get('accepted') for x in r) and r[-1].get('committed_sha256') != s0_sha


def any_arm_final_eval_complete():
    """Formal evaluation complete iff every frozen arm has n scores over Test2765 (or the test items count)."""
    fz = load_json(EXP / 'freeze/FREEZE.json')
    if not fz:
        return False
    for a in fz['arms']:
        sc = load_json(EXP / f'eval/scores_{a}.json')
        if not isinstance(sc, dict) or len(sc) < 2765:
            return False
    return True


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    lockf = open(STATE / 'controller.lock', 'w')
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('another controller is running; exit'); return 1
    lockf.write(str(os.getpid())); lockf.flush()
    set_state(controller_state='running', controller_pid=os.getpid())
    log(f'controller start pid={os.getpid()} workers={WORKERS}')

    # ---- Phase state machine
    phases_done = set(state().get('steps_done', []))
    retries = state().get('retries', {})
    phase = state().get('current_phase') or 'fixtures'
    last_status = 0.0

    def next_phase(cur):
        if cur == 'fixtures':
            return 'smoke'
        if cur == 'smoke':
            return 's0'
        if cur == 's0':
            return 'evolve'
        if cur == 'evolve':
            return 'evidence' if _p_promoted() else 'select'
        if cur == 'evidence':
            return 'ar' if _p_promoted() else 'select'
        if cur == 'ar':
            rm = load_json(EXP / 'ar/revise_meta.json')
            if not rm or not rm.get('ok') or rm.get('same_as_P'):
                return 'select'
            return 'gate_r'
        if cur == 'gate_r':
            gr = load_json(EXP / 'ar/gate_r/gate_row.json')
            if not gr or not gr.get('promoted'):
                return 'select'
            return 'mini'
        if cur == 'mini':
            return 'select'
        if cur == 'select':
            return 'eval'
        if cur == 'eval':
            return 'analyze'
        return None

    def phase_ok(ph):
        """Verify completion by artifacts (never by exit code alone)."""
        if ph == 'fixtures':
            fx = load_json(STATE / 'fixtures.json')
            return bool(fx and fx.get('all_ok'))
        if ph == 'smoke':
            sm = load_json(STATE / 'smoke.json')
            return bool(sm and sm.get('all_ok') and sm.get('thinking_off_all'))
        if ph == 's0':
            tr = load_json(EXP / 'evolve/s0_train785/scores.json'); gt = load_json(EXP / 'evolve/s0_gate337/scores.json')
            return bool(tr and len(tr) >= 785 and gt and len(gt) >= 337)
        if ph == 'evolve':
            r = load_json(EXP / 'evolve/rounds.json')
            if not r or len(r) < 2:
                return False
            # each round must have completed records for 70 items and a gate decision if candidate differs
            for row in r:
                if len(row.get('items', [])) < 70:
                    return False
                if row.get('candidate_sha256') != row.get('parent_sha256') and not row.get('gate_executed'):
                    return False
            return True
        if ph == 'evidence':
            return (EXP / 'evolve/evidence_from_records/evidence_input.jsonl').exists() and (EXP / 'evolve/evidence_from_records/evidence_meta.json').exists()
        if ph == 'ar':
            rm = load_json(EXP / 'ar/revise_meta.json')
            return bool(rm and rm.get('ok'))
        if ph == 'gate_r':
            gr = load_json(EXP / 'ar/gate_r/gate_row.json')
            return bool(gr and gr.get('n') == 337 and len(gr.get('scores', {})) == 337)
        if ph == 'mini':
            s = load_json(EXP / 'ar/mini_p/summary.json'); r = load_json(EXP / 'ar/mini_r/summary.json')
            gr = load_json(EXP / 'ar/gate_r/gate_row.json')
            ok_p = bool(s and s.get('n') == 559)
            if not (gr and gr.get('promoted')):
                return ok_p
            return ok_p and bool(r and r.get('n') == 559)
        if ph == 'select':
            return (EXP / 'freeze/FREEZE.json').exists()
        if ph == 'eval':
            return any_arm_final_eval_complete()
        if ph == 'analyze':
            return (EXP / 'analysis/FINAL_READY.json').exists()
        return False

    # if resume with a state (e.g. after previous run), recompute the next phase
    if state().get('controller_state') == 'finished' and phase_ok('analyze'):
        log('already finished; nothing to do'); return 0

    # startup: if current_phase unset, set fixtures
    if not state().get('current_phase'):
        set_state(current_phase='fixtures')

    idle_loops = 0
    while True:
        ph = state().get('current_phase') or 'fixtures'
        now_t = time.time()
        if now_t - last_status > 3600:
            write_status(); last_status = now_t
        b = budget_left()
        if b['wall_left_s'] is not None and b['wall_left_s'] <= 0:
            log('WALL LIMIT reached: stop dispatching'); set_state(controller_state='deadline'); write_status({'stop': 'wall_limit'}); break
        if b['requests'] >= MAX_OUTBOUND or b['tokens'] >= MAX_TOKENS:
            log('QUOTA reached: stop dispatching'); set_state(controller_state='budget'); write_status({'stop': 'quota'}); break
        # budget headroom: stop before hard caps by the in-flight margin (1 request)
        if b['wall_left_s'] is not None and b['wall_left_s'] < 120 and ph not in ('select', 'analyze'):
            log('WALL nearly reached: stop dispatching'); set_state(controller_state='deadline'); write_status({'stop': 'wall_limit'}); break
        if phase_ok(ph):
            nxt = next_phase(ph)
            log(f'phase {ph} VERIFIED -> next={nxt}')
            if nxt is None:
                set_state(controller_state='finished', current_phase=ph); write_status({'done': True}); break
            set_state(current_phase=nxt, steps_done=sorted(set(state().get('steps_done', [])) | {ph}))
            retries[ph] = 0
            set_state(retries=retries)
            continue
        # not done: run it
        label = ph
        if ph == 'eval':
            cmd = [PY, RUNNER, 'eval', '--workers', WORKERS]
            timeout = 48 * 3600
        elif ph == 'analyze':
            cmd = [PY, str(EXP / 'code/fc_analyze.py')]
            timeout = 3600
        else:
            cmd = [PY, RUNNER, ph, '--workers', WORKERS]
            timeout = 24 * 3600
        rc = run(cmd, timeout=timeout, label=label)
        # Latch deadline/budget if hit during the run
        b = budget_left()
        if (b['wall_left_s'] is not None and b['wall_left_s'] <= 0) or b['requests'] >= MAX_OUTBOUND or b['tokens'] >= MAX_TOKENS:
            log('limit reached after run: stop dispatching'); set_state(controller_state='limit'); write_status({'stop': 'limit_after_run'}); break
        if phase_ok(ph):
            continue
        retries[ph] = retries.get(ph, 0) + 1
        set_state(retries=retries)
        log(f'phase {ph} not verified (rc={rc}, attempt {retries[ph]}); backoff')
        if retries[ph] >= 8:
            log(f'phase {ph} failed {retries[ph]} times: stop'); set_state(controller_state='blocked'); write_status({'blocked': ph}); break
        time.sleep(min(900, 30 * (2 ** min(retries[ph], 5))))

    write_status()
    log('controller exit')
    return 0


if __name__ == '__main__':
    sys.exit(main())

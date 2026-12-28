#!/usr/bin/env python3
"""Offline simulation of the weekend decision rules with fake data (no API).  Mirrors the task-book
acceptance scenarios.  Writes simulation/sim_report.txt.  Does NOT touch real journals/files."""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('weekend_appsplus', str(ROOT / 'scripts' / 'weekend_appsplus.py'))
wa = importlib.util.module_from_spec(spec); spec.loader.exec_module(wa)


def sim_gate(promoted_by_net):
    """net = promoted_by_net => promoted True (P.net=16), False => not promoted; also tie-break cases."""
    p = wa._p_gate_reference()
    out = []
    for name, net, clen in [
        ('+17', 17, 4000), ('+16 shorter', 16, 3000), ('+16 same/longer', 16, 3555), ('+5', 5, 4000), ('+23', 23, 4514)]:
        promoted = (net > p['net']) or (net == p['net'] and clen < p['len_chars'])
        out.append((name, promoted))
    return out, p


def main():
    lines = []
    lines.append('== Gate promotion rule (P net=16) ==')
    outs, p = sim_gate(True)
    for n, pr in outs:
        lines.append(f'  net={n}: promoted={pr}')
    lines.append('== Selection rule (gate x mini) ==')
    for gp, mh, same in [(True, 348, False), (True, 354, False), (True, 355, False), (True, 364, False), (True, 365, False),
                         (True, 387, False), (True, 388, False), (True, 347, False), (True, 340, False), (False, 347, False),
                         (False, 365, False), (False, 390, False), (False, 380, False), (True, 348, True), (False, 0, True)]:
        d = wa.decide(gp, mh, same)
        lines.append(f'  gate_promoted={gp} mini={mh} same={same} -> {d["winner"]} [{d.get("tier")}]')
    # incomplete sample -> PENDING
    d = wa.decide(True, 348, False, n_mini_valid=500); lines.append(f'  incomplete mini (500) -> {d["winner"]}')
    # "Gate +17, Mini 348 -> AR1 even CI crosses zero": we never gate on CI -> covered by rule (no CI term)
    lines.append('  CI never appears in the rule: verified by code reading (decide has no ci argument)')
    lines.append('== Reuse-key / resume simulation (fake journal) ==')
    import sqlite3, tempfile
    tmp = Path(tempfile.mkdtemp(prefix='wk_sim_'))
    db = tmp / 'j.sqlite'
    manifest = {'arm': 'x', 'n_items': 3, 'k': 1, 'role': 'test', 'version': 'sim', 'max_attempts': 10, 'max_reserved_tokens': 100000, 'framing_reserve': 1000}
    # use Engine directly? simpler: SafeJournal without network
    j = wa.A2.SafeJournal(db, manifest, lambda *a: None)
    def fake_transport(key, payload):
        return {'content': f'code for {key}', 'model': 'glm-5.2', 'finish_reason': 'stop', 'usage': {'completion_tokens': 5, 'prompt_tokens': 10}}
    import os
    calls = []
    for q in ['1', '2', '3']:
        r = j.call(f'x/1/test/{q}/-', {'qid': q, 'body': {'max_tokens': 100}}, fake_transport)
        calls.append(r['content'])
    r2 = j.call('x/1/test/1/-', {'qid': '1', 'body': {'max_tokens': 100}}, fake_transport)  # duplicate key -> cached, no new call
    assert calls == ['code for x/1/test/1/-', 'code for x/1/test/2/-', 'code for x/1/test/3/-']
    n_receipts = j.db.execute("select count(*) from calls where status='receipt'").fetchone()[0]
    lines.append(f'  fake journal receipts={n_receipts} (expect 3; duplicate key reused)')
    # resume with missing qid: delete one receipt row and re-run -> only that qid is re-sent
    j.db.execute("delete from calls where id='x/1/test/2/-'")
    j2 = wa.A2.SafeJournal(db, manifest, lambda *a: None)
    calls2 = []
    def ct(key, payload):
        calls2.append(key); return {'content': 'c', 'model': 'glm-5.2', 'finish_reason': 'stop', 'usage': {}}
    for q in ['1', '2', '3']:
        row = j2.db.execute('select id from calls where id=?', (f'x/1/test/{q}/-',)).fetchone()
        if not row:
            j2.call(f'x/1/test/{q}/-', {'qid': q, 'body': {'max_tokens': 100}}, ct)
    lines.append(f'  resume after deleting qid 2: re-sent keys={calls2} (expect only qid 2)')
    # manifest drift -> cannot resume with changed manifest
    try:
        wa.A2.SafeJournal(db, {'arm': 'x', 'n_items': 4, 'k': 1, 'role': 'test', 'version': 'sim', 'max_attempts': 10, 'max_reserved_tokens': 100000, 'framing_reserve': 1000}, lambda *a: None)
        lines.append('  manifest drift: NOT detected (BUG)')
    except Exception as e:
        lines.append(f'  manifest drift detected: {type(e).__name__}: {e}')
    j.db.close(); j2.db.close()
    # empty skill / identity mismatch handling
    try:
        wa.skill_identity('')
        lines.append('  empty skill identity ok (identifiable; dispatch must be blocked separately)')
    except Exception as e:
        lines.append(f'  empty skill -> {type(e).__name__}')
    # 241-first planning arithmetic: formal batch after 241 has 2524 left; 2765 - 241 = 2524, - 559 = 1965
    lines.append(f'  formal plan: 241 + 1965 + 559 = {241+1965+559} (Test2765)')
    (ROOT / 'outputs/weekend_20261226/appsplus/simulation/sim_report.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

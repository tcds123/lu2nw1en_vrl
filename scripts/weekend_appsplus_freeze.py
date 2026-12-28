#!/usr/bin/env python3
"""Freeze step: after selection (Gate + Mini559), record the freeze decision BEFORE reading any new
Mini241/Test scores.  Writes freeze/ with: selected skill text + hashes, parent, decision, preregistered
evaluation order, P-control scope and Direct trigger determination (precommitted), resource degradation order.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
W = ROOT / 'outputs/weekend_20261226/appsplus'
P_SKILL = ROOT / 'outputs/stage5_a2_main_v1/skills/A0fix_final.md'
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, '/data/zhuldz/skillopt')


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def do_freeze():
    sel = json.loads((W / 'selection.json').read_text())
    dec = sel['decision']; winner = dec['winner']
    fz = W / 'freeze'; fz.mkdir(parents=True, exist_ok=True)
    if (fz / 'FREEZE.json').exists():
        return True
    import weekend_appsplus as wa
    cand = W / 'diagnosis' / 'candidate_AR1.md'
    src = Path(P_SKILL) if winner == 'P' else cand
    if winner not in ('P', 'AR1'):
        return False
    text = src.read_text()
    ident = wa.skill_identity(text)
    (fz / 'final_skill.md').write_text(text)
    (fz / 'parent_skill.md').write_text(Path(P_SKILL).read_text())
    if winner == 'AR1':
        shutil.copyfile(cand, fz / 'candidate_AR1.md')
    rec = {
        'frozen_at': now(), 'winner': winner, 'winner_label': 'AR1' if winner == 'AR1' else 'P_A0fix_R1',
        'final_skill_file': str(src), 'final_skill_sha256': ident['text_sha256'],
        'final_skill_clause_sha256': ident['clause_sha256'], 'final_skill_chars': ident['chars'],
        'final_system_prompt_sha256': ident['system_prompt_sha256'],
        'parent_skill_sha256': sha(P_SKILL),
        'decision': dec, 'selection': sel,
        'selection_rule': {'gate': 'net > P.net(16) or (net==16 and shorter)', 'mini559': 'strictly > 347',
                           'combined': 'promoted AND mini559>347 -> AR1'},
        'eval_order': ['Mini241 (mini_verify, 241 qids)'],
        'p_control_scope': ('P on Mini241 (241 qids)' if winner == 'AR1' else 'none (winner is P: single formal evaluation; no separate P re-evaluation)'),
        'direct_trigger': ({'eligible': bool(dec.get('direct_eligible', False)),
                            'condition': 'AR1 gate-promoted AND Mini559>=365 AND resources sufficient',
                            'committed_at_selection': True} ),
        'resource_degradation_order': ['Direct extra 241', 'Direct itself', 'P extra full test', 'formal 559 re-test'],
        'deadline_utc': json.loads((W / 'state.json').read_text()).get('deadline_utc'),
        'note': 'Frozen BEFORE reading any new Mini241/Test score. No re-selection after this point.',
    }
    p = fz / 'FREEZE.json'; tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1)); os.replace(tmp, p)
    st = json.loads((W / 'state.json').read_text())
    st['frozen'] = {'winner': winner, 'at': rec['frozen_at'], 'sha256': ident['text_sha256'], 'direct_eligible': bool(dec.get('direct_eligible', False))}
    (W / 'state.json').write_text(json.dumps(st, ensure_ascii=False, indent=1))
    with open(W / 'events.jsonl', 'a') as f:
        f.write(json.dumps({'ts': now(), 'event': 'freeze', 'winner': winner, 'sha256': ident['text_sha256'][:12]}) + '\n')
    return True


if __name__ == '__main__':
    print(json.dumps(do_freeze()))

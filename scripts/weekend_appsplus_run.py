#!/usr/bin/env python3
"""Formal evaluation runner after freeze (resume-friendly; one-shot for newly released slices).

- verify241: Mini241 (mini_verify, 241 qids) of the frozen winner  -> W/mini241/<winner>
- test_rest: remaining 2524 qids (1965 non-Mini800 first, then 559 Mini800 formal re-test in a separate arm)
- parent_control: if AR1 selected: P on Mini241; then remaining if resources allow (annotation only)
- direct: conditional Direct Evidence Synthesis arm (only if pre-registered at selection: gate-promoted and Mini559>=365)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
W = ROOT / 'outputs/weekend_20261226/appsplus'
sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, '/data/zhuldz/skillopt')


def _load():
    import importlib.util
    spec = importlib.util.spec_from_file_location('weekend_appsplus', str(ROOT / 'scripts' / 'weekend_appsplus.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _freeze():
    return json.loads((W / 'freeze' / 'FREEZE.json').read_text())


def _qids_sets():
    mb = ROOT / 'outputs/stage5_mini_benchmark'
    dev = [str(q) for q in json.loads((mb / 'mini_dev.json').read_text())['qids']]
    ver = [str(q) for q in json.loads((mb / 'mini_verify.json').read_text())['qids']]
    test = [str(x['id']) for x in json.loads((ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json').read_text())]
    return dev, ver, test


def run_verify241(workers=8):
    wa = _load(); fz = _freeze()
    arm = 'WIN' if fz['winner'] == 'P' else 'AR1'
    out = W / 'mini241' / arm
    if (out / 'result.json').exists():
        return True
    ver = _qids_sets()[1]
    wa.run_eval(arm, 'mini', 'mini_verify', W / 'freeze' / 'final_skill.md', out, workers=workers)
    return (out / 'result.json').exists()


def _rest_qids():
    dev, ver, test = _qids_sets()
    mini800 = set(dev) | set(ver)
    rest = [q for q in test if q not in mini800]
    return rest, dev


def run_test_rest(workers=8):
    wa = _load(); fz = _freeze()
    arm = 'WIN' if fz['winner'] == 'P' else 'AR1'
    rest, dev = _rest_qids()
    # slice 1: 1965 non-Mini800 qids
    out1 = W / 'test1965' / arm
    if not (out1 / 'result.json').exists():
        wa.run_eval(arm, 'test', 'test1965', W / 'freeze' / 'final_skill.md', out1, workers=workers, qids_override=rest)
        if not (out1 / 'result.json').exists():
            return False
    # slice 2: formal re-test of 559 Mini800 qids (separate arm name AR1r/WINr)
    out2 = W / 'test559rt' / (arm + 'r')
    if not (out2 / 'result.json').exists():
        wa.run_eval(arm + 'r', 'test', 'test559rt', W / 'freeze' / 'final_skill.md', out2, workers=workers, qids_override=dev)
        if not (out2 / 'result.json').exists():
            return False
    return True


def run_parent_control(workers=8):
    wa = _load(); fz = _freeze()
    if fz['winner'] != 'AR1':
        return True   # winner is P: no separate P re-evaluation
    # P on Mini241 first
    out = W / 'verify241_parent' / 'P'
    if not (out / 'result.json').exists():
        wa.run_eval('P', 'mini', 'mini_verify', ROOT / 'outputs/stage5_a2_main_v1/skills/A0fix_final.md', out, workers=workers)
        if not (out / 'result.json').exists():
            return False
    # P on remaining 2524 if resources allow (check deadline & budget)
    rest, dev = _rest_qids()
    out1 = W / 'parent_control_1965' / 'P'
    if not (out1 / 'result.json').exists():
        wa.run_eval('P', 'test', 'test1965', ROOT / 'outputs/stage5_a2_main_v1/skills/A0fix_final.md', out1, workers=workers, qids_override=rest)
        if not (out1 / 'result.json').exists():
            return False
    out2 = W / 'parent_control_559rt' / 'Pr'
    if not (out2 / 'result.json').exists():
        wa.run_eval('Pr', 'test', 'test559rt', ROOT / 'outputs/stage5_a2_main_v1/skills/A0fix_final.md', out2, workers=workers, qids_override=dev)
        if not (out2 / 'result.json').exists():
            return False
    return True


def run_direct(workers=8):
    wa = _load(); fz = _freeze()
    dec = fz['decision']
    if not (fz['winner'] == 'AR1' and dec.get('direct_eligible')):
        return True   # not pre-registered: skip
    ddir = W / 'ablation' / 'direct'
    if not (ddir / 'candidate_direct.md').exists() or not (ddir / 'direct_meta.json').exists():
        wa.cmd_direct(W / 'evidence', ddir)
    meta = json.loads((ddir / 'direct_meta.json').read_text())
    if not meta.get('ok'):
        return False
    # Direct Mini559 (same protocol, K=1)
    out = W / 'ablation' / 'direct' / 'mini559' / 'DIRECT'
    if not (out / 'result.json').exists():
        wa.run_eval('DIRECT', 'mini', 'mini_dev', ddir / 'candidate_direct.md', out, workers=workers)
        if not (out / 'result.json').exists():
            return False
    # Direct Mini241 pairing: precommit only if resources allow: do it (committed at freeze: optional)
    return True


if __name__ == '__main__':
    import sys as _s
    cmd = _s.argv[1] if len(_s.argv) > 1 else 'all'
    print(run_verify241(), run_test_rest(), run_parent_control(), run_direct())

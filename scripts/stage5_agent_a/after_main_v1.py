"""After main_v1 A2 / A0fix finish: export final skill files and run Mini559 eval for each.

Usage: python scripts/stage5_agent_a/after_main_v1.py [--subset mini_dev.json] [--workers 8]
Reads outputs/stage5_a2_main_v1/{A2,A0fix}/rounds.json (final committed skill) and writes
outputs/stage5_a2_main_v1/skills/{A2,A0fix}_final.md.  Then runs mini_eval_parallel for
each skill on the given subset (idempotent: skips arms whose result.json exists).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAG = 'main_v1'
ARMS = ['A2', 'A0fix']


def export_skill(arm):
    rp = ROOT / f'outputs/stage5_a2_{TAG}/{arm}/rounds.json'
    rounds = json.loads(rp.read_text())
    last = rounds[-1]
    text = ''.join(c['text'] for c in last['skill'])
    out = ROOT / f'outputs/stage5_a2_{TAG}/skills'
    out.mkdir(parents=True, exist_ok=True)
    p = out / f'{arm}_final.md'
    p.write_text(text)
    meta = {'arm': arm, 'rounds': len(rounds), 'final_committed_sha': last['committed_sha256'],
            'final_net': last.get('net'), 'accepted_rounds': [r['accepted'] for r in rounds],
            'skill_len': len(text), 'skill_file': str(p),
            'skill_sha': hashlib.sha256(text.encode()).hexdigest()}
    (out / f'{arm}_final.json').write_text(json.dumps(meta, indent=1))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', default='mini_dev.json')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out_root = ROOT / f'outputs/stage5_a2_{TAG}/mini_eval'
    for arm in ARMS:
        rp = ROOT / f'outputs/stage5_a2_{TAG}/{arm}/rounds.json'
        if not rp.exists():
            print(f'{arm}: no rounds.json yet', flush=True)
            continue
        rounds = json.loads(rp.read_text())
        if len(rounds) < 2:
            print(f'{arm}: only {len(rounds)} round(s) done', flush=True)
            continue
        p = export_skill(arm)
        res = out_root / f'{arm}_dev' / 'result.json'
        if res.exists():
            print(f'{arm}: mini eval exists ({res})', flush=True)
            continue
        cmd = [sys.executable, str(ROOT / 'scripts/stage5_agent_a/mini_eval_parallel.py'),
               '--skill', str(p), '--subset', a.subset, '--out-root', str(out_root),
               '--name', f'{arm}_dev', '--workers', str(a.workers)]
        print('RUN', ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=False)


if __name__ == '__main__':
    main()

"""Wait for A0fix-Extended R3/R4 to commit both rounds, then run pool_evolution and Mini559 on the final skill.

Idempotent.  Usage: python scripts/stage5_agent_a/wait_ext_and_eval.py [max_hours]
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / 'outputs/stage5_a2_ext_v1/A0fix/journal.sqlite'
SKILLS = ROOT / 'outputs/stage5_a2_ext_v1/skills'
EVAL_ROOT = ROOT / 'outputs/stage5_a2_ext_v1/mini_eval'
PRIOR_SHA = 'dafd3d69779d9a61c2440dad6bc851f6ca11a1dd8264bb4e86d8eb732440961c'


def rounds_done():
    if not EXT.exists():
        return {}
    try:
        d = sqlite3.connect(EXT)
        return {int(r): json.loads(v) for r, v in d.execute('select round, value from rounds')}
    except Exception:
        return {}


def finalize():
    rs = rounds_done()
    if 4 not in rs:
        print('R4 not committed; nothing to finalize', flush=True)
        return
    text = ''.join(c['text'] for c in rs[4]['skill'])
    SKILLS.mkdir(parents=True, exist_ok=True)
    p = SKILLS / 'A0fix_ext_final.md'
    p.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    meta = {'final_committed_sha': rs[4]['committed_sha256'], 'file_sha': sha,
            'accepted_rounds': [r for r in sorted(rs) if rs[r].get('accepted')],
            'nets': {str(r): rs[r].get('net') for r in sorted(rs)},
            'bests': {str(r): rs[r].get('best') for r in sorted(rs)},
            'len': len(text)}
    (SKILLS / 'A0fix_ext_final.json').write_text(json.dumps(meta, indent=1))
    print('final skill written:', p, 'sha', sha[:12], 'accepted_rounds', meta['accepted_rounds'], flush=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/stage5_agent_a/pool_evolution.py')])
    if rs[4]['committed_sha256'] == PRIOR_SHA:
        print('final committed == prior A0fix skill (no new skill produced)', flush=True)
        return
    res = EVAL_ROOT / 'A0fix_ext_dev' / 'result.json'
    if res.exists():
        print('mini eval already exists:', res, flush=True)
        return
    cmd = [sys.executable, str(ROOT / 'scripts/stage5_agent_a/mini_eval_parallel.py'),
           '--skill', str(p), '--subset', 'mini_dev.json', '--out-root', str(EVAL_ROOT),
           '--name', 'A0fix_ext_dev', '--workers', '8']
    print('RUN', ' '.join(cmd), flush=True)
    subprocess.run(cmd)


def main():
    max_h = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
    t0 = time.time()
    while True:
        rs = rounds_done()
        print(time.strftime('%H:%M'), 'rounds done:', sorted(rs), flush=True)
        if 4 in rs:
            finalize()
            return
        if time.time() - t0 > max_h * 3600:
            print('TIMEOUT', flush=True)
            return
        time.sleep(180)


if __name__ == '__main__':
    main()

"""Wait for main_v1 A2 & A0fix to both reach 2 rounds (process exit), then run after_main_v1.py."""
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
TAG = 'main_v1'
ARMS = ['A2', 'A0fix']


def rounds_done(arm):
    db = ROOT / f'outputs/stage5_a2_{TAG}/{arm}/journal.sqlite'
    if not db.exists():
        return 0
    try:
        d = sqlite3.connect(db)
        return d.execute('select count(*) from rounds').fetchone()[0]
    except Exception:
        return 0


def main():
    max_hours = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
    t0 = time.time()
    while True:
        r = {a: rounds_done(a) for a in ARMS}
        print(time.strftime('%H:%M'), r, flush=True)
        if all(v >= 2 for v in r.values()):
            print('BOTH DONE -> run after_main_v1', flush=True)
            break
        if time.time() - t0 > max_hours * 3600:
            print('TIMEOUT waiting', flush=True)
            return
        time.sleep(180)
    subprocess.run([sys.executable, str(ROOT / 'scripts/stage5_agent_a/after_main_v1.py')])


if __name__ == '__main__':
    main()

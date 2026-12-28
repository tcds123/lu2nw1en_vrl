"""Poll A2 / A0fix main runs until both are done (or a max wall time), print progress."""
import json
import sqlite3
import time
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
TAG = 'main_v1'
ARMS = ['A2', 'A0fix']


def status(arm):
    db = ROOT / f'outputs/stage5_a2_{TAG}/{arm}/journal.sqlite'
    if not db.exists():
        return f'{arm}: no journal'
    d = sqlite3.connect(db)
    calls = d.execute('select count(*) from calls').fetchone()[0]
    res = d.execute("select count(*) from calls where status='reserved'").fetchone()[0]
    rounds = d.execute('select count(*) from rounds').fetchone()[0]
    return f'{arm}: calls={calls} reserved={res} rounds={rounds}'


def main():
    t0 = time.time()
    while True:
        st = [status(a) for a in ARMS]
        print(time.strftime('%H:%M'), ' | '.join(st), flush=True)
        if all('rounds=2' in s for s in st):
            print('ALL DONE', flush=True)
            return
        if time.time() - t0 > 8 * 3600:
            print('TIMEOUT 8h', flush=True)
            return
        time.sleep(300)


if __name__ == '__main__':
    main()

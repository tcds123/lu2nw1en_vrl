"""Check 4-arm Test pairing integrity (0 API): same 2765 Test qids covered by every arm,
no duplicate calls, every call has a receipt, per-arm infra counts, and matched pairing
structure for the combined analysis. Fails loudly if any arm is incomplete."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'
ARMS = ('s0', 'a0', 'a1', 'skillopt')
TEST_ITEMS = ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json'


def main():
    items = json.loads(TEST_ITEMS.read_text())
    qids = [str(x['id']) for x in items]
    qid_set = set(qids)
    report = {'n_test': len(qids), 'arms': {}, 'ok': True}
    for arm in ARMS:
        db = OUT / f'journal_{arm}.sqlite'
        if not db.exists():
            report['ok'] = False
            report['arms'][arm] = {'error': 'missing journal'}
            continue
        d = sqlite3.connect(db)
        calls = d.execute('select id,status from calls').fetchall()
        ids = [c[0] for c in calls]
        keys = [i.split('/')[-1] for i in ids]
        n_dup = len(keys) - len(set(keys))
        missing = sorted(qid_set - set(keys), key=int)
        extra = sorted(set(keys) - qid_set, key=int)
        no_receipt = [i for i, s in calls if s != 'receipt']
        row = d.execute('select value from rounds where round=1').fetchone()
        arm_res = {'n_calls': len(calls), 'n_unique_qids': len(set(keys)), 'duplicate_qids': n_dup,
                   'missing': len(missing), 'extra': len(extra), 'non_receipt_calls': len(no_receipt),
                   'round_committed': row is not None}
        if row is not None:
            r = json.loads(row[0])
            sc = r['scores']
            arm_res['n_scores'] = len(sc)
            # infra per audit definition: agent_ok False or infra True or hard None
            inf = [q for q, v in sc.items() if (not v.get('agent_ok')) or v.get('infra') or v.get('hard') is None]
            arm_res['n_infra'] = len(inf)
            arm_res['infra_qids'] = sorted(inf, key=int)[:20]
            arm_res['n_hard_pass'] = sum(1 for v in sc.values() if v.get('hard') == 1)
        else:
            arm_res['n_scores'] = 0
            arm_res['n_infra'] = None
            arm_res['n_hard_pass'] = None
        report['arms'][arm] = arm_res
        d.close()
        if missing or extra or n_dup or no_receipt or row is None:
            report['ok'] = False
    # common valid set (all arms' scores present and valid)
    report['pairing_note'] = ('common valid set computed in stage5_test_analyze.py; '
                              'here we only assert every arm has all 2765 qids with receipts')
    (OUT / 'PAIRING_INTEGRITY.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())

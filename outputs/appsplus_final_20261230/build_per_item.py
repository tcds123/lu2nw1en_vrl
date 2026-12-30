#!/usr/bin/env python3
"""Build merged per-item CSV (Flash C0 4 arms + GLM C0/orig arms) and the Flash S->P->R transition table.

0 API. Reads:
  outputs/flash_appsplus_c0_20261227/eval/scores_{S,K,P,R}.json
  for_review/review_glm52_appsplus_complete_20261229/core/data/glm52_appsplus_per_item_2765.csv
"""
from __future__ import annotations
import csv
from pathlib import Path

L = Path('/data/zhuldz/lunwen')
F = L / 'outputs/flash_appsplus_c0_20261227'
O = L / 'outputs/appsplus_final_20261230'
G = L / 'for_review/review_glm52_appsplus_complete_20261229/core/data/glm52_appsplus_per_item_2765.csv'


def main():
    (O / 'per_item').mkdir(exist_ok=True)
    arms = {a: __import__('json').loads((F / f'eval/scores_{a}.json').read_text()) for a in ('S', 'K', 'P', 'R')}
    g = {r['qid']: r for r in csv.DictReader(open(G))}
    qids = sorted(arms['S'], key=int)
    assert set(qids) == set(g), (len(qids), len(g))
    cols = ['qid', 'kind', 'flash_S', 'flash_K', 'flash_P', 'flash_R', 'glm_c0_s0', 'glm_c0_skillopt',
            'glm_c0_p', 'glm_c0_ar1', 'glm_c0_a0fix', 'glm_orig_s0', 'glm_orig_p', 'glm_orig_ar1', 'glm_orig_skillopt']
    rows = []
    for q in qids:
        r = g[q]
        rows.append([q, r['kind'], arms['S'][q]['hard'], arms['K'][q]['hard'], arms['P'][q]['hard'], arms['R'][q]['hard'],
                     r.get('c0_s0', ''), r.get('c0_skillopt', ''), r.get('c0_p', ''), r.get('c0_ar1', ''),
                     r.get('c0_a0fix', ''), r.get('orig_s0', ''), r.get('orig_p', ''), r.get('orig_ar1', ''),
                     r.get('orig_skillopt', '')])
    with open(O / 'per_item/per_item_2765_merged.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    # sanity: totals must match stats_flash_c0.json
    import json
    sf = json.loads((O / 'stats_flash_c0.json').read_text())
    for i, a in ((2, 'S'), (3, 'K'), (4, 'P'), (5, 'R')):
        assert sum(int(r[i]) for r in rows) == sf['arms_results'][a]['overall']['hard_pass'], a
    # Flash transitions
    with open(O / 'per_item/flash_c0_transitions_2765.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['qid', 'kind', 'S', 'K', 'P', 'R', 'S_to_P', 'P_to_R', 'S_to_R', 'S_to_K', 'P_minus_K'])
        for r in rows:
            rd = dict(zip(cols, r))
            s, k, p, rr = (int(rd[x]) for x in ('flash_S', 'flash_K', 'flash_P', 'flash_R'))
            sp = 'newly_passed' if (p and not s) else ('lost' if (s and not p) else 'stable_pass' if p else 'stable_fail')
            pr = 'gained' if (rr and not p) else ('lost' if (p and not rr) else 'stable_pass' if rr else 'stable_fail')
            sr = 'newly_passed' if (rr and not s) else ('lost' if (s and not rr) else 'stable_pass' if rr else 'stable_fail')
            sk = 'newly_passed' if (k and not s) else ('lost' if (s and not k) else 'stable_pass' if k else 'stable_fail')
            w.writerow([rd['qid'], rd['kind'], s, k, p, rr, sp, pr, sr, sk, p - k])
    print('per-item rows:', len(rows))


if __name__ == '__main__':
    main()

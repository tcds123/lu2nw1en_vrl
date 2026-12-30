#!/usr/bin/env python3
"""Build the unified 8-state (S0, P, R) transition tables for GLM orig / GLM C0 / Flash C0.

Outputs:
  states8_contributions.csv   (model, kind, 8 states, 4 contributions)
  states8_contributions.json
0 API. Reads per_item/per_item_2765_merged.csv (built by build_per_item.py).

Definitions (per 2026-12-30 task §2.3):
  state  = (S0bit, Pbit, Rbit) -- 1 = hard pass
  new_rescue_contribution = 001 - 010        (newly rescued net)
  retention_contribution  = 101 - 110        (restored original capability minus new regression)
  sum = R - P net = (001+101) - (010+110)
"""
from __future__ import annotations
import csv, json
from collections import Counter
from pathlib import Path

O = Path('/data/zhuldz/lunwen/outputs/appsplus_final_20261230')
STATES = ['000', '001', '010', '011', '100', '101', '110', '111']
KINDS = ['all', 'stdin', 'class_solution', 'fn_style']
MODELS = ['glm_orig', 'glm_c0', 'flash_c0']


def arms(r, model):
    if model == 'glm_orig':
        return r['glm_orig_s0'], r['glm_orig_p'], r['glm_orig_ar1']
    if model == 'glm_c0':
        return r['glm_c0_s0'], r['glm_c0_p'], r['glm_c0_ar1']
    return r['flash_S'], r['flash_P'], r['flash_R']


def main():
    rows = list(csv.DictReader(open(O / 'per_item/per_item_2765_merged.csv')))
    out = {}
    csv_rows = []
    for model in MODELS:
        out[model] = {}
        for kind in KINDS:
            c = Counter()
            for r in rows:
                if kind != 'all' and r['kind'] != kind:
                    continue
                a, b, cc = (int(x) for x in arms(r, model))
                c[f'{a}{b}{cc}'] += 1
            cnt = {k: c.get(k, 0) for k in STATES}
            new_rescue = cnt['001'] - cnt['010']
            retention = cnt['101'] - cnt['110']
            rec = {'state_counts': cnt, 'new_rescue_contribution': new_rescue,
                   'retention_contribution': retention, 'sum': new_rescue + retention,
                   'r_minus_p_net': (cnt['001'] + cnt['011'] + cnt['101'] + cnt['111'])
                                    - (cnt['010'] + cnt['011'] + cnt['100'] + cnt['110'])}
            out[model][kind] = rec
            csv_rows.append({'model': model, 'kind': kind, 'n': sum(cnt.values()),
                             **cnt, 'new_rescue_contrib': new_rescue,
                             'retention_contrib': retention, 'sum': new_rescue + retention,
                             'r_minus_p_net': rec['r_minus_p_net']})
    with open(O / 'states8_contributions.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)
    (O / 'states8_contributions.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for model in MODELS:
        r = out[model]['all']
        print(model, 'all:', r['new_rescue_contribution'], r['retention_contribution'], r['sum'],
              '| stdin:', out[model]['stdin']['new_rescue_contribution'], out[model]['stdin']['retention_contribution'])


if __name__ == '__main__':
    main()

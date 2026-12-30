#!/usr/bin/env python3
"""Cross-model knowledge-acquisition / capability-retention transition analysis (0 API).

For GLM-5.2 (C0 per-item, from the review package CSV) and DeepSeek-V4-Flash (C0 per-item,
from the frozen eval/scores_*.json), with S0 as the common reference:

  S0 -> P   (A0fix parent)
  P  -> R   (AR1 revision; for Flash R is the frozen AR1 candidate; for GLM R = AR1)
  S0 -> F   (F = P for Flash, F = AR1 for GLM)

Eight per-item states: (S0,P,R) and (S0,P,F) each in {0,1}^3.
Then:
  * rescue = S0 fail -> target pass; regression = S0 pass -> target fail
  * "capability retention" = S0-pass kept (not regressed)
  * net = rescue - regression
  * strata by interface shape: stdin / class_solution / fn_style

Also tests the GLM claim: AR1 vs P net +23 = (new rescues) - (reduced regressions on S0-pass),
specifically how many of the +23 come from reduced regressions (17 of 23 per original protocol).
We check it under both original and C0 for GLM, and under C0 for Flash.
"""
from __future__ import annotations
import json, csv, collections, itertools
from pathlib import Path

LUNWEN = Path('/data/zhuldz/lunwen')
OUT = Path('/data/zhuldz/lunwen/outputs/appsplus_final_20261230')
GLM_CSV = LUNWEN / 'for_review/review_glm52_appsplus_complete_20261229/core/data/glm52_appsplus_per_item_2765.csv'
FLASH_EXP = LUNWEN / 'outputs/flash_appsplus_c0_20261227'
TEST = LUNWEN / 'data/appsplus_seed42_boltonsplit/test/items.json'


def load_glm():
    rows = list(csv.DictReader(open(GLM_CSV)))
    shp = {r['qid']: r['kind'] for r in rows}
    out = {}
    for r in rows:
        q = r['qid']
        out[q] = {'orig': {k: (int(r['orig_' + k]) if r['orig_' + k] not in ('', '-9') else None)
                           for k in ('s0', 'p', 'ar1', 'skillopt', 'a0')},
                  'c0': {k: (int(r['c0_' + k]) if r['c0_' + k] not in ('', '-9') else None)
                         for k in ('s0', 'p', 'ar1', 'skillopt', 'a0')}}
    return out, shp


def load_flash():
    scores = {a: json.loads((FLASH_EXP / f'eval/scores_{a}.json').read_text()) for a in 'SKPR'}
    out = {}
    for q in scores['S']:
        out[q] = {a: (1 if scores[a][q].get('hard') == 1 else 0 if scores[a][q].get('hard') == 0 else None)
                  for a in 'SKPR'}
    return out


def eight_states(trip):
    """trip: dict name->0/1 for 3 arms. returns Counter of 8-tuple keyed by names sorted."""
    names = list(trip)
    c = collections.Counter()
    for q, v in trip.items():
        if any(v[n] is None for n in names):
            continue
        c[''.join(str(v[n]) for n in names)] += 1
    return c


def stratify(trip, shapes, want):
    return {q: v for q, v in trip.items() if shapes[q] == want}


def run_model(name, trips, shapes, arms, ref='s0'):
    """arms: dict arm->per-qid 0/1 (may be None for missing/infra). trips: list of arm-name tuples."""
    qids = [q for q in arms[ref] if all(arms[a].get(q) is not None for a in trips[0])]
    res = {'model': name, 'reference': ref, 'n': len(qids), 'states': {}}
    for trio in trips:
        st = collections.Counter()
        for q in qids:
            st[''.join(str(arms[a][q]) for a in trio)] += 1
        res['states']['_'.join(trio)] = {'order': trio, 'counts': dict(sorted(st.items()))}
    # per-trio transition summary
    def summarize(a, b, label):
        out = {}
        for qs in (qids, [q for q in qids if shapes[q] == 'stdin'],
                   [q for q in qids if shapes[q] == 'class_solution'],
                   [q for q in qids if shapes[q] == 'fn_style']):
            cat = 'full' if qs is qids else None
            if cat is None:
                s0 = set(qs)
                if not qs:
                    continue
                # identify stratum by shape of the first item
                cat = {'stdin': 'stdin', 'class_solution': 'class_solution', 'fn_style': 'fn_style'}[shapes[qs[0]]]
            n = len(qs)
            s0p = sum(1 for q in qs if arms[ref][q] == 1)
            s0f = n - s0p
            got = sum(1 for q in qs if arms[a][q] == 1 and arms[b][q] == 1)
            a_only = sum(1 for q in qs if arms[a][q] == 1 and arms[b][q] == 0)
            b_only = sum(1 for q in qs if arms[a][q] == 0 and arms[b][q] == 1)
            neither = n - got - a_only - b_only
            # capability retention relative to S0: S0-pass kept by target
            def kept(x):
                return sum(1 for q in qs if arms[ref][q] == 1 and arms[x][q] == 1)
            def lost(x):
                return sum(1 for q in qs if arms[ref][q] == 1 and arms[x][q] == 0)
            def rescued(x):
                return sum(1 for q in qs if arms[ref][q] == 0 and arms[x][q] == 1)
            out[cat] = {
                'n': n, 's0_pass': s0p, 's0_fail': s0f,
                f'{a}_pass': sum(1 for q in qs if arms[a][q] == 1),
                f'{b}_pass': sum(1 for q in qs if arms[b][q] == 1),
                f'net_{a}_minus_{b}': a_only - b_only,
                f'{a}_only': a_only, f'{b}_only': b_only, 'both': got, 'neither': neither,
                # vs S0 capability
                's0_pass_kept_by_a': kept(a), 's0_pass_lost_by_a': lost(a),
                's0_pass_kept_by_b': kept(b), 's0_pass_lost_by_b': lost(b),
                's0_fail_rescued_by_a': rescued(a), 's0_fail_rescued_by_b': rescued(b),
            }
            # GLM-style decomposition of a-vs-b net change into
            #   (new rescues on S0-fail) - (difference in regressions on S0-pass)
            out[cat]['decomp'] = {
                'a_minus_b_net': a_only - b_only,
                'rescue_diff': rescued(a) - rescued(b),
                'regression_diff': lost(a) - lost(b),   # positive = a loses more -> negative contribution
            }
        return out
    res['transitions'] = {}
    res['transitions']['S0_to_P'] = summarize('s0', 'p', 'S0->P')
    res['transitions']['P_to_R'] = summarize('p', 'r', 'P->R')
    res['transitions']['S0_to_F'] = summarize('s0', 'f', 'S0->F')
    return res


def main():
    out = {}
    # ---- GLM (C0)
    g, gshp = load_glm()
    glm_arms_c0 = {a: {q: g[q]['c0'][a] for q in g} for a in ('s0', 'p', 'ar1', 'skillopt')}
    glm_arms_c0['r'] = glm_arms_c0['ar1']       # GLM revision arm = AR1
    glm_arms_c0['f'] = glm_arms_c0['ar1']       # GLM final F = AR1
    out['glm_c0'] = run_model('GLM-5.2', [('s0', 'p', 'ar1'), ('s0', 'p', 'f')], gshp, glm_arms_c0)
    # ---- GLM (original protocol, for the +23 / 17-of-23 claim check)
    glm_arms_orig = {a: {q: g[q]['orig'][a] for q in g} for a in ('s0', 'p', 'ar1', 'skillopt')}
    glm_arms_orig['r'] = glm_arms_orig['ar1']
    glm_arms_orig['f'] = glm_arms_orig['ar1']
    out['glm_orig'] = run_model('GLM-5.2', [('s0', 'p', 'ar1'), ('s0', 'p', 'f')], gshp, glm_arms_orig)
    # ---- Flash (C0)
    f = load_flash()
    test = {str(x['id']): x for x in json.loads(TEST.read_text())}
    import re
    def shape(it):
        q = (it.get('question') or '').lstrip()
        if q.startswith('class Solution'):
            return 'class_solution'
        m = re.match(r'def\s+([A-Za-z_]\w*)\((.*)$', q.split('\n', 1)[0])
        if m and not re.match(r'^\)\s*(->.*)?:\s*$', m.group(2)):
            return 'fn_style'
        return 'stdin'
    fshp = {q: shape(it) for q, it in test.items()}
    fl_arms = {'s0': {q: f[q]['S'] for q in f}, 'p': {q: f[q]['P'] for q in f},
               'r': {q: f[q]['R'] for q in f}, 'f': {q: f[q]['P'] for q in f}}   # F = P for Flash
    out['flash_c0'] = run_model('DeepSeek-V4-Flash', [('s0', 'p', 'r'), ('s0', 'p', 'f')], fshp, fl_arms)

    (OUT / 'stats_transitions.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    # print headline numbers
    for key, tag in (('glm_orig', 'GLM orig'), ('glm_c0', 'GLM C0'), ('flash_c0', 'Flash C0')):
        t = out[key]['transitions']
        print('===', tag)
        for tr in ('S0_to_P', 'P_to_R', 'S0_to_F'):
            f_ = t[tr]['full']
            print(f'  {tr} full: n={f_["n"]}', {k: v for k, v in f_.items() if k.startswith('net_') or k in ('p_only', 'r_only', 's0_only', 'f_only', 'decomp')})
    print(json.dumps(out['glm_c0']['states'], ensure_ascii=False)[:500])


if __name__ == '__main__':
    main()

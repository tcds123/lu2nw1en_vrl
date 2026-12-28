#!/usr/bin/env python3
"""C0 final statistics (0 API): original protocol vs C0 protocol (official for stdin items;
harness_v2 fn-call for the 291 non-stdin items = 260 class + 31 fn-style).

Pairs: AR1 vs S0, AR1 vs A0, AR1 vs A0fix (=P), AR1 vs SkillOpt — plus Test2206/Test1965
(subset of common-valid) and per-interface breakdown.
Outputs results_c0_final.json.
"""
import csv, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
RNG_SEED = 42
NB = 10000


def paired(a, b, qs, n_boot=NB, seed=RNG_SEED):
    n = len(qs)
    if n == 0:
        return None
    ao = sum(1 for q in qs if a[q] == 1 and b[q] == 0)
    bo = sum(1 for q in qs if a[q] == 0 and b[q] == 1)
    both = sum(1 for q in qs if a[q] == 1 and b[q] == 1)
    none = n - ao - bo - both
    d = np.array([a[q] - b[q] for q in qs], dtype=float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, n, size=(size := n_boot, n))].mean(axis=1) * 100
    lo, hi = np.percentile(bs, [2.5, 97.5])
    nn = ao + bo; m = min(ao, bo)
    if nn == 0:
        p = 1.0
    else:
        lc = math.lgamma(nn + 1) - math.lgamma(m + 1) - math.lgamma(nn - m + 1)
        term = 1.0; rs = 1.0
        for j in range(1, m + 1):
            term *= (m - (j - 1)) / (nn - m + j); rs += term
        lp = math.log(2.0) + lc + math.log(rs) - nn * math.log(2.0)
        p = 1.0 if lp >= 0 else min(1.0, math.exp(lp))
    return {'n': n, 'a_hard': sum(a[q] for q in qs), 'b_hard': sum(b[q] for q in qs),
            'a_only': ao, 'b_only': bo, 'both': both, 'neither': none, 'net': ao - bo,
            'diff_pp': 100.0 * (ao - bo) / n, 'ci_lo_pp': float(lo), 'ci_hi_pp': float(hi), 'mcnemar_p': p}


def main():
    tv = list(csv.DictReader(open(DATA / 'test2765_arms.csv')))
    kind = {r['qid']: r['kind'] for r in tv}
    orig = {a: {r['qid']: int(r[a]) for r in tv if r[a] in ('0', '1')} for a in ['s0', 'a0', 'a1', 'p', 'ar1', 'skillopt']}
    hv = {}
    for r in list(csv.DictReader(open(HERE / 'harness_v2_glm_rescore.csv'))) + list(csv.DictReader(open(HERE / 'harness_v2_glm_rescore_extra.csv'))):
        hv[(r['arm'], r['qid'])] = int(r['hard'])
    c0 = {a: dict(m) for a, m in orig.items()}
    for (ha, q), h in hv.items():
        if ha in c0 and q in c0[ha]:
            c0[ha][q] = h
    mb = set(str(x) for x in json.load(open('/data/zhuldz/lunwen/outputs/stage5_mini_benchmark/mini_dev_qids.json')))
    mv = set(str(x) for x in json.load(open('/data/zhuldz/lunwen/outputs/stage5_mini_benchmark/mini_verify_qids.json')))
    q2206 = [q for q in kind if q not in mb]
    q1965 = [q for q in kind if q not in (mb | mv)]
    qall = list(kind)

    out = {'counts': {}, 'pairs': {}}
    for proto, maps in [('orig', orig), ('c0', c0)]:
        out['counts'][proto] = {a: {'n': len(maps[a]), 'hard': sum(maps[a].values())} for a in maps}
        pairs = {}
        for x, y in [('ar1', 's0'), ('ar1', 'a0'), ('ar1', 'p'), ('ar1', 'skillopt'), ('ar1', 'a1')]:
            label = {'s0': 'S0', 'a0': 'A0', 'p': 'A0fix', 'skillopt': 'SkillOpt', 'a1': 'A1'}[y]
            qs = sorted(set(maps[x]) & set(maps[y]))
            pairs[f'AR1-{label}|all'] = paired(maps[x], maps[y], qs)
            # subsets (common valid of the pair)
            for nm, sub in [('Test2206', q2206), ('Test1965', q1965)]:
                qs2 = [q for q in qs if q in set(sub)]
                pairs[f'AR1-{label}|{nm}'] = paired(maps[x], maps[y], qs2)
            for k in ('class_solution', 'fn_style', 'stdin'):
                qs3 = [q for q in qs if kind[q] == k]
                pairs[f'AR1-{label}|{k}'] = paired(maps[x], maps[y], qs3)
        out['pairs'][proto] = pairs
    # AR1 vs parent *new gains* under C0: which interface
    for proto, maps in [('orig', orig), ('c0', c0)]:
        a, b = maps['ar1'], maps['p']
        out.setdefault('parent_gain_by_kind', {})[proto] = {}
        for k in ('class_solution', 'fn_style', 'stdin'):
            qs = [q for q in kind if kind[q] == k and q in a and q in b]
            out['parent_gain_by_kind'][proto][k] = {'n': len(qs), 'AR1': sum(a[q] for q in qs), 'A0fix': sum(b[q] for q in qs),
                                                    'diff': sum(a[q] - b[q] for q in qs)}
    # C0 vs orig changed items
    ch = {a: sum(1 for q in orig[a] if c0[a][q] != orig[a][q]) for a in orig}
    out['changed_items_vs_orig'] = ch
    (HERE / 'results_c0_final.json').write_text(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    o = main()
    for proto in ['orig', 'c0']:
        print('==', proto, o['counts'][proto])
        for k, v in o['pairs'][proto].items():
            if k.endswith('|all') or k.endswith('|Test2206') or k.endswith('|Test1965') or '|class' in k or '|fn' in k or '|stdin' in k:
                if v:
                    print(f"{k:34s} n={v['n']:4d} a={v['a_hard']:4d} b={v['b_hard']:4d} both={v['both']:4d} ao={v['a_only']:3d} bo={v['b_only']:3d} net={v['net']:+4d} {v['diff_pp']:+.2f}pp CI[{v['ci_lo_pp']:+.2f},{v['ci_hi_pp']:+.2f}] p={v['mcnemar_p']:.3g}")

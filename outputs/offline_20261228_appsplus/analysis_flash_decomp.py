#!/usr/bin/env python3
"""Historical Flash / Pro APPS-Plus gain decomposition by task interface (0 API).

Flash (D5 judging; data/flash2765_arms.csv):
  Evolver(Arm1) vs S0, Evolver vs SkillOpt, SkillOpt vs S0, split into class_solution (260) / fn_style (31) / stdin (2474).
Pro (data/pro2765_arms.csv): 2672-qid three-arm pairing and 2667-qid six-arm common kept as two separate 口径.
Outputs results_flash_decomp.json + tables/table_flash_decomp.tex
"""
import csv, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'


def paired(a, b, qs, n_boot=10000, seed=42):
    n = len(qs)
    if n == 0:
        return None
    ao = sum(1 for q in qs if a[q] == 1 and b[q] == 0)
    bo = sum(1 for q in qs if a[q] == 0 and b[q] == 1)
    both = sum(1 for q in qs if a[q] == 1 and b[q] == 1)
    none = n - ao - bo - both
    d = np.array([a[q] - b[q] for q in qs], dtype=float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1) * 100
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
    return {'n': n, 'a_hard': int(sum(a[q] for q in qs)), 'b_hard': int(sum(b[q] for q in qs)),
            'both': int(both), 'a_only': int(ao), 'b_only': int(bo), 'neither': int(none), 'net': int(ao - bo),
            'diff_pp': 100.0 * (ao - bo) / n, 'ci_lo_pp': float(lo), 'ci_hi_pp': float(hi), 'mcnemar_p': p}


def main():
    rows = list(csv.DictReader(open(DATA / 'flash2765_arms.csv')))
    kind = {r['qid']: r['kind'] for r in rows}
    arms = {a: {r['qid']: int(r[a]) for r in rows if r[a] in ('0', '1')} for a in ['s0', 'arm1', 'skillopt']}
    out = {'flash': {'counts': {}, 'pairs': {}, 'by_kind': {}, 'gain_decomp': {}}}
    for a in arms:
        out['flash']['counts'][a] = {'n': len(arms[a]), 'hard': sum(arms[a].values())}
    for x, y in [('arm1', 's0'), ('arm1', 'skillopt'), ('s0', 'skillopt')]:
        qs = sorted(set(arms[x]) & set(arms[y]))
        out['flash']['pairs'][f'{x}-{y}'] = paired(arms[x], arms[y], qs)
    # pass-count table per kind
    tab = {}
    for k in ('class_solution', 'fn_style', 'stdin'):
        qs = sorted(q for q in kind if kind[q] == k)
        tab[k] = {'n': len(qs), **{a: sum(arms[a][q] for q in qs) for a in arms}}
        for x, y in [('arm1', 's0'), ('arm1', 'skillopt'), ('s0', 'skillopt')]:
            tab[k][f'{x}-{y}'] = tab[k][x] - tab[k][y]
            out['flash']['by_kind'].setdefault(f'{k}|{x}-{y}', paired(arms[x], arms[y], qs))
    out['flash']['gain_decomp'] = tab
    out['flash']['checks'] = {
        'evolver_vs_s0_class_plus_others': tab['class_solution']['arm1-s0'] + tab['fn_style']['arm1-s0'] + tab['stdin']['arm1-s0'],
        'evolver_vs_s0_total': out['flash']['pairs']['arm1-s0']['net'],
        'evolver_vs_skillopt_class_plus_others': tab['class_solution']['arm1-skillopt'] + tab['fn_style']['arm1-skillopt'] + tab['stdin']['arm1-skillopt'],
        'evolver_vs_skillopt_total': out['flash']['pairs']['arm1-skillopt']['net'],
        'skillopt_vs_s0_class_plus_others': tab['class_solution']['s0-skillopt'] + tab['fn_style']['s0-skillopt'] + tab['stdin']['s0-skillopt'],
        'skillopt_vs_s0_total': out['flash']['pairs']['s0-skillopt']['net'],
    }
    # Pro: two 口径, separately
    pr = list(csv.DictReader(open(DATA / 'pro2765_arms.csv')))
    print('pro cols', list(pr[0].keys()), len(pr))
    pkin = {r['qid']: (r.get('kind') or r.get('shape') or '?') for r in pr}
    out['pro'] = {'note': '2672 three-arm pairing (evolved/s0/skillopt common valid) and 2667 six-arm common are kept separate'}
    # six-arm common from crossmodel results (qids_common lists where available)
    cmd = json.load(open(HERE / 'results_crossmodel_appsplus.json'))
    out['pro']['six_arm_common'] = cmd['six_arm_common']
    out['pro']['three_arm'] = {k: cmd['pro']['pairs_common'][k] for k in cmd['pro']['pairs_common']}
    out['pro']['three_arm_note'] = ('three-arm = pairwise intersections of per-arm valid sets (evolved-s0 2673, evolved-skillopt 2689, s0-skillopt 2688); '
                                    'the 2672-qid three-arm common set is the intersection of all three')
    # Pro three-arm by kind on the three-arm common qids (if the qid list is available)
    pk = {r['qid']: r['kind'] for r in pr}
    pa = {a: {r['qid']: int(float(r[a])) for r in pr if r[a] not in ('', 'nan', None)} for a in ['s0', 'evolved', 'skillopt']}
    for a in pa:
        if len(pa[a]) != 2765:
            pa[a] = {q: v for q, v in pa[a].items() if v in (0, 1)}
    common = sorted(set(pa['s0']) & set(pa['evolved']) & set(pa['skillopt']))
    out['pro']['three_arm_common_n'] = len(common)
    out['pro']['by_kind_three_arm_common'] = {}
    for k in ('class_solution', 'fn_style', 'stdin'):
        qs = [q for q in common if pk.get(q) == k]
        r = {'n': len(qs), **{a: sum(pa[a][q] for q in qs) for a in pa}}
        for x, y in [('evolved', 's0'), ('evolved', 'skillopt'), ('s0', 'skillopt')]:
            r[f'{x}-{y}'] = r[x] - r[y]
        out['pro']['by_kind_three_arm_common'][k] = r
        if qs:
            for x, y in [('evolved', 's0'), ('evolved', 'skillopt'), ('s0', 'skillopt')]:
                out['pro'].setdefault('by_kind_stats', {})[f'{k}|{x}-{y}'] = paired(pa[x], pa[y], qs)
    out['pro']['common_qids_count_check'] = {'intersection': len(common)}
    (HERE / 'results_flash_decomp.json').write_text(json.dumps(out, indent=1))

    # LaTeX tables
    fb = out['flash']['by_kind']
    lines = []
    for lab, x, y in [('Evolved $-$ S0', 'arm1', 's0'), ('Evolved $-$ SkillOpt', 'arm1', 'skillopt'), ('S0 $-$ SkillOpt', 's0', 'skillopt')]:
        for k, kk in [('class\\_solution (260)', 'class_solution'), ('fn\\_style (31)', 'fn_style'), ('stdin (2474)', 'stdin'), ('all (2765)', None)]:
            v = out['flash']['pairs'][f'{x}-{y}'] if kk is None else fb[f'{kk}|{x}-{y}']
            lines.append(f"{lab} & {k} & {v['n']} & {v['a_only']} & {v['b_only']} & {v['net']:+d} & {v['diff_pp']:+.2f} pp & [{v['ci_lo_pp']:+.2f}, {v['ci_hi_pp']:+.2f}] & {v['mcnemar_p']:.2g} \\\\")
    tex = ("\\begin{table}[t]\\centering\\scriptsize\n\\caption{Historical Flash APPS-Plus (D5 judging, 2765 items) gain decomposition by task interface. "
           "class\\_solution / fn\\_style under D5 measure class/function implementation correctness; stdin = 2474 standard items.}\n"
           "\\begin{tabular}{llrrrrrll}\\toprule\nComparison & Interface & $n$ & a\\_only & b\\_only & Net & $\\Delta$ & 95\\% CI & McNemar $p$ \\\\ \\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    (HERE / 'tables/table_flash_decomp.tex').write_text(tex)
    print(json.dumps(tab, indent=1))
    print(json.dumps(out['flash']['pairs'], indent=1))
    print(json.dumps(out['flash']['checks'], indent=1))


if __name__ == '__main__':
    main()

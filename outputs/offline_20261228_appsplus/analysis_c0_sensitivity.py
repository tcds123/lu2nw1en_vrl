#!/usr/bin/env python3
"""C0 sensitivity: exclude items with confirmed protocol problems (from results_ref_audit.json) from the 2765.

The full 2765 C0 口径 is kept unchanged; this file only adds sensitivity contrasts:
  S1: exclude the 13 reference-failing items from the 291 non-stdin items (n=2752 / 2751 for SkillOpt)
  S2: exclude only the 3 env-missing (numpy/scipy) items (n=2762)
  S3: exclude 260 class_solution entirely (n=2505) — "stdin + fn_style only"
  S4: fn_style only (n=31)
  S5: class_solution only (n=260)
  S6: "strict" subset = stdin + fn_style + class_solution minus the 13 (n=2752)
No model program is edited; no per-item scoring rule is changed. 0 API.
Outputs results_c0_sensitivity.json + tables/table_c0.tex + tables/table_c0_sensitivity.tex
"""
import csv, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
NB = 10000
SEED = 42


def paired(a, b, qs, n_boot=NB, seed=SEED):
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
    ra = json.load(open(HERE / 'results_ref_audit.json'))
    s13 = set(ra['sets']['protocol_problem_13'])
    senv = set(ra['sets']['env_missing_3'])
    allq = sorted(kind)
    cls = {q for q in allq if kind[q] == 'class_solution'}
    fn = {q for q in allq if kind[q] == 'fn_style'}
    std = {q for q in allq if kind[q] == 'stdin'}
    subsets = {
        'full_2765': set(allq),
        'excl_13_ref_fail': set(allq) - s13,
        'excl_13_nonstdin_only': (std | fn | (cls - s13)),
        'excl_env3': set(allq) - senv,
        'excl_class260': set(allq) - cls,
        'stdin_only': std,
        'class_only': cls,
        'fn_only': fn,
    }
    out = {'subsets': {}, 'pairs': {}, 'protocols': ['orig', 'c0']}
    for sn, sq in subsets.items():
        out['subsets'][sn] = {'n': len(sq), 'class': len(sq & cls), 'fn': len(sq & fn), 'stdin': len(sq & std),
                              'excluded_qids': sorted(set(allq) - sq)[:30] if len(set(allq) - sq) <= 30 else f'{len(set(allq)-sq)} items'}
    for proto, maps in [('orig', orig), ('c0', c0)]:
        for sn, sq in subsets.items():
            for x, y, lab in [('ar1', 's0', 'AR1-S0'), ('ar1', 'a0', 'AR1-A0'), ('ar1', 'p', 'AR1-A0fix'), ('ar1', 'skillopt', 'AR1-SkillOpt'),
                              ('ar1', 'a1', 'AR1-A1'), ('p', 'a0', 'A0fix-A0')]:
                qs = sorted(q for q in sq if q in maps[x] and q in maps[y])
                if not qs:
                    continue
                out['pairs'][f'{proto}|{sn}|{lab}'] = paired(maps[x], maps[y], qs)
    (HERE / 'results_c0_sensitivity.json').write_text(json.dumps(out, indent=1))

    # LaTeX: main C0 table (AR1 vs each baseline, orig vs C0)
    rows = []
    for proto in ['orig', 'c0']:
        for lab in ['AR1-S0', 'AR1-A0', 'AR1-A0fix', 'AR1-SkillOpt']:
            v = out['pairs'][f'{proto}|full_2765|{lab}']
            rows.append(f"{proto} & {lab} & {v['n']} & {v['a_hard']} & {v['b_hard']} & {v['a_only']} & {v['b_only']} & {v['net']:+d} & "
                        f"{v['diff_pp']:+.2f} pp & [{v['ci_lo_pp']:+.2f}, {v['ci_hi_pp']:+.2f}] & {fmt_p(v['mcnemar_p'])} \\\\")
    tex = ("\\begin{table}[t]\\centering\\small\n\\caption{GLM A0fix-AR1 paired comparisons under the original official protocol and the C0 protocol "
           "(official for 2474 stdin items; harness\\_v2 fn-call evaluation for 291 non-stdin items). "
           "Four cells: a\\_only = AR1 pass / baseline fail; b\\_only = baseline pass / AR1 fail. "
           "Paired bootstrap 95\\% CI (10000 resamples, seed 42); exact two-sided McNemar.}\\label{tab:c0-final}\n"
           "\\begin{tabular}{llrrrrrrrll}\\toprule\n"
           "Protocol & Pair & $n$ & AR1 & Base & a\\_only & b\\_only & Net & $\\Delta$ & 95\\% CI & McNemar $p$ \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    (HERE / 'tables/table_c0.tex').write_text(tex)

    # LaTeX: sensitivity table (C0 protocol)
    srows = []
    for sn in ['full_2765', 'excl_13_ref_fail', 'excl_env3', 'excl_class260', 'stdin_only', 'class_only', 'fn_only']:
        for lab in ['AR1-S0', 'AR1-A0fix', 'AR1-SkillOpt']:
            v = out['pairs'][f'c0|{sn}|{lab}']
            srows.append(f"{sn} & {lab} & {v['n']} & {v['a_hard']} & {v['b_hard']} & {v['a_only']} & {v['b_only']} & {v['net']:+d} & "
                         f"{v['diff_pp']:+.2f} pp & [{v['ci_lo_pp']:+.2f}, {v['ci_hi_pp']:+.2f}] & {fmt_p(v['mcnemar_p'])} \\\\")
    tex2 = ("\\begin{table}[t]\\centering\\scriptnotesize\n\\caption{C0 sensitivity: excluding items with confirmed protocol problems "
            "(13 reference-failing non-stdin items; 3 env-missing items) and per-interface subsets. Same statistics as Table~\\ref{tab:c0-final}.}\\label{tab:c0-sens}\n"
            "\\begin{tabular}{llrrrrrrrll}\\toprule\n"
            "Subset & Pair & $n$ & AR1 & Base & a\\_only & b\\_only & Net & $\\Delta$ & 95\\% CI & McNemar $p$ \\\\\n\\midrule\n"
            + "\n".join(srows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    (HERE / 'tables/table_c0_sensitivity.tex').write_text(tex2)
    for k in ['c0|full_2765|AR1-S0', 'c0|excl_13_ref_fail|AR1-S0', 'c0|excl_13_ref_fail|AR1-A0fix', 'c0|excl_13_ref_fail|AR1-SkillOpt',
              'c0|excl_env3|AR1-S0', 'c0|excl_env3|AR1-SkillOpt', 'c0|excl_class260|AR1-S0', 'c0|excl_class260|AR1-A0fix', 'c0|excl_class260|AR1-SkillOpt',
              'orig|excl_class260|AR1-S0', 'orig|excl_class260|AR1-SkillOpt', 'orig|excl_13_ref_fail|AR1-S0', 'orig|excl_13_ref_fail|AR1-SkillOpt']:
        v = out['pairs'][k]
        print(f"{k:42s} n={v['n']:4d} a={v['a_hard']:4d} b={v['b_hard']:4d} ao={v['a_only']:3d} bo={v['b_only']:3d} net={v['net']:+4d} {v['diff_pp']:+.2f} [{v['ci_lo_pp']:+.2f},{v['ci_hi_pp']:+.2f}] p={v['mcnemar_p']:.3g}")


def fmt_p(p):
    if p < 1e-4:
        return f"{p:.1e}".replace('e-0', 'e-')
    return f"{p:.4f}" if p < 1 else "1.0000"


if __name__ == '__main__':
    main()

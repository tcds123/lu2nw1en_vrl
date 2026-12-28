#!/usr/bin/env python3
"""GLM statistical core (0 API calls). Reads data/test2765_arms.csv, data/eval_glm_dev.csv.

Sections
  A. full-test accuracy + pairing (AR1 vs P/S0/A0/SkillOpt; by-k3-kind strata)
  B. AR1 migration table on Test2765 (P→AR1 2x2), split by kind
  C. repeat-sampling reproduction on the 559 formal-dev set (AR1 dev vs formal re-test;
     P hist dev vs formal re-test; cross pairs)
  D. paired learning curve on the 559 set (skills along the evolution chain)
  E. complementarity: oracle union / skill-only coverage / Schaefer 2-copy bound
  F. Gate337 vs Mini559 vs Test2765 selection noise (winner's curse / regression)

Writes: results_glm.json + several CSVs under out/.
"""
import json, math, csv
from pathlib import Path
import numpy as np
from collections import Counter

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
OUT = HERE / 'out'
OUT.mkdir(exist_ok=True)
RNG_SEED = 42
NB = 10000


def paired(a, b, qids=None, n_boot=NB, seed=RNG_SEED):
    qs = sorted(set(a) & set(b) & (set(qids) if qids is not None else set(a)))
    n = len(qs)
    if n == 0:
        return None
    ao = sum(1 for q in qs if a[q] == 1 and b[q] == 0)
    bo = sum(1 for q in qs if a[q] == 0 and b[q] == 1)
    both = sum(1 for q in qs if a[q] == 1 and b[q] == 1)
    none = n - ao - bo - both
    d = np.array([a[q] - b[q] for q in qs], dtype=float)
    rng = np.random.default_rng(seed)
    vals = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1) * 100
    lo, hi = np.percentile(vals, [2.5, 97.5])
    nn = ao + bo; m = min(ao, bo)
    if nn == 0:
        p = 1.0
    else:
        lc = math.lgamma(nn + 1) - math.lgamma(m + 1) - math.lgamma(nn - m + 1)
        term = 1.0; rsum = 1.0
        for j in range(1, m + 1):
            term *= (m - (j - 1)) / (nn - m + j); rsum += term
        lp = math.log(2.0) + lc + math.log(rsum) - nn * math.log(2.0)
        p = 1.0 if lp >= 0 else min(1.0, math.exp(lp))
    ah = sum(a[q] for q in qs); bh = sum(b[q] for q in qs)
    return {'n': n, 'a_hard': ah, 'b_hard': bh, 'a_rate': ah / n, 'b_rate': bh / n,
            'a_only': ao, 'b_only': bo, 'both': both, 'neither': none, 'net': ah - bh,
            'diff_pp': 100.0 * (ah - bh) / n, 'ci_lo_pp': float(lo), 'ci_hi_pp': float(hi), 'mcnemar_p': p}


def load_csv(p):
    rows = list(csv.DictReader(open(p)))
    return rows


def col_map(rows, c):
    out = {}
    for r in rows:
        v = r.get(c, '')
        if v in ('0', '1'):
            out[r['qid']] = int(v)
    return out


def main():
    test = load_csv(DATA / 'test2765_arms.csv')
    dev = load_csv(DATA / 'eval_glm_dev.csv')
    kind = {r['qid']: r['kind'] for r in test}
    qids_test = [r['qid'] for r in test]
    res = {}

    def arm(col, rows=test):
        return col_map(rows, col)

    A = {}
    arms_t = {c: arm(c) for c in ['s0', 'a0', 'a1', 'skillopt', 'p', 'ar1']}
    # accuracy table
    acc = {}
    for c, m in arms_t.items():
        acc[c] = {'n': len(m), 'hard': sum(m.values()), 'rate': sum(m.values()) / len(m)}
        for k in ('stdin', 'class_solution', 'fn_style'):
            ks = [q for q in m if kind[q] == k]
            acc[c][k] = {'n': len(ks), 'hard': sum(m[q] for q in ks)}
    res['accuracy_full'] = acc
    # pairs
    pairs = {}
    for x, y in [('ar1', 'p'), ('ar1', 's0'), ('ar1', 'a0'), ('ar1', 'a1'), ('ar1', 'skillopt'),
                 ('p', 's0'), ('p', 'a0'), ('p', 'skillopt'), ('a0', 's0'), ('skillopt', 's0'), ('skillopt', 'a0')]:
        pairs[f'{x}-{y}'] = paired(arms_t[x], arms_t[y])
        for k in ('stdin', 'class_solution', 'fn_style'):
            kq = [q for q in qids_test if kind[q] == k]
            pairs[f'{x}-{y}|{k}'] = paired(arms_t[x], arms_t[y], kq)
    res['pairs_full'] = pairs
    # per-question transitions AR1 vs P
    tr_all = Counter((arms_t['p'][q], arms_t['ar1'][q]) for q in qids_test)
    res['ar1_p_transitions'] = {f'P{p}_AR1{a}': v for (p, a), v in tr_all.items()}
    # AR1 rescues vs P rescuers: compare with SkillOpt status
    tr = {}
    for k in ('stdin', 'class_solution', 'fn_style'):
        qs = [q for q in qids_test if kind[q] == k]
        c = Counter((arms_t['p'][q], arms_t['ar1'][q]) for q in qs)
        tr[k] = {f'P{p}_AR1{a}': v for (p, a), v in c.items()}
    res['ar1_p_transitions_by_kind'] = tr
    # who rescues AR1-only & P-only: skillopt status
    ao = [q for q in qids_test if arms_t['p'][q] == 0 and arms_t['ar1'][q] == 1]
    bo = [q for q in qids_test if arms_t['p'][q] == 1 and arms_t['ar1'][q] == 0]
    res['ar1_only_skillopt_status'] = dict(Counter(str(arms_t['skillopt'].get(q, 'NA')) for q in ao))
    res['p_only_skillopt_status'] = dict(Counter(str(arms_t['skillopt'].get(q, 'NA')) for q in bo))
    res['ar1_only_s0_status'] = dict(Counter(str(arms_t['s0'][q]) for q in ao))
    res['p_only_s0_status'] = dict(Counter(str(arms_t['s0'][q]) for q in bo))
    res['ar1_only_a0_status'] = dict(Counter(str(arms_t['a0'][q]) for q in ao))
    res['p_only_a0_status'] = dict(Counter(str(arms_t['a0'][q]) for q in bo))

    # D. paired learning curve on 559 dev (all K=1 GLM same pipeline)
    cols_dev = ['devbase_s0', 'devbase_a1', 'devbase_a0', 'p_dev_historical', 'a0fix_ext_dev(EXT)', 'a2_dev(A2)',
                'ar1_dev(weekend mini559)', 'ar1_formal(559rt)', 'p_formal(559rt)', 'devbase_skillopt']
    dm = {c: arm(c, dev) for c in cols_dev if col_map(dev, c)}
    res['dev559_accuracy'] = {c: {'n': len(m), 'hard': sum(m.values())} for c, m in dm.items()}
    # pairs: AR1 vs all others on dev559
    dp = {}
    for c in dm:
        if c.startswith('ar1'):
            for c2 in dm:
                if c2 == c:
                    continue
                if c2.startswith('ar1') and c.startswith('ar1'):
                    continue
                dp[f'{c}-{c2}'] = paired(dm[c], dm[c2])
    dp['ar1_dev-ar1_formal'] = paired(dm['ar1_dev(weekend mini559)'], dm['ar1_formal(559rt)'])
    dp['p_hist-p_formal'] = paired(dm['p_dev_historical'], dm['p_formal(559rt)'])
    dp['ar1_dev-p_dev_hist'] = paired(dm['ar1_dev(weekend mini559)'], dm['p_dev_historical'])
    dp['ar1_dev-p_formal'] = paired(dm['ar1_dev(weekend mini559)'], dm['p_formal(559rt)'])
    dp['ar1_formal-p_formal'] = paired(dm['ar1_formal(559rt)'], dm['p_formal(559rt)'])
    dp['ar1_formal-p_dev_hist'] = paired(dm['ar1_formal(559rt)'], dm['p_dev_historical'])
    res['dev559_pairs'] = dp

    # C. repeat sampling reproduction on the 559 formal-dev set
    d1 = dm['ar1_dev(weekend mini559)']; d2 = dm['ar1_formal(559rt)']; p1 = dm['p_dev_historical']; p2 = dm['p_formal(559rt)']
    rep = {}
    for nm, (x, y) in {'ar1_dev_vs_ar1_formal': (d1, d2), 'p_hist_vs_p_formal': (p1, p2),
                       'ar1_dev_vs_p_hist': (d1, p1), 'ar1_dev_vs_p_formal': (d1, p2),
                       'p_hist_vs_ar1_formal': (p1, d2), 'p_formal_vs_ar1_formal': (p2, d2)}.items():
        qs = sorted(set(x) & set(y))
        rep[nm] = {'n': len(qs), 'x_only': sum(1 for q in qs if x[q] == 1 and y[q] == 0),
                   'y_only': sum(1 for q in qs if x[q] == 0 and y[q] == 1),
                   'both': sum(1 for q in qs if x[q] == 1 and y[q] == 1),
                   'neither': sum(1 for q in qs if x[q] == 0 and y[q] == 0)}
        n = len(qs); a = rep[nm]['x_only']; b = rep[nm]['y_only']
        rep[nm]['disagree'] = a + b; rep[nm]['net'] = a - b
        # phi correlation
        c = rep[nm]['both']; dd = rep[nm]['neither']
        den = math.sqrt((a + b) * (c + dd) * (a + c) * (b + c)) if (a + b) and (c + dd) else 0  # (x=1),(y=1) marginals
        # standard phi = (n11*n00 - n10*n01)/sqrt(n1.*n0.*n.1*n.0); (a=x-only, b=y-only, c=both, dd=neither)
        rep[nm]['phi'] = (c * dd - a * b) / den if den else float('nan')
        agree = (c + dd) / n; px = (a + c) / n; py = (b + c) / n
        pe = px * py + (1 - px) * (1 - py)
        rep[nm]['kappa'] = (agree - pe) / (1 - pe) if pe < 1 else float('nan')
        rep[nm]['agreement'] = (c + dd) / n
    # AR1 gain reproduced? For questions where AR1 dev beat hist P (AR1=1,P=0) and where hist P beat AR1
    qs = sorted(set(d1) & set(p1) & set(d2) & set(p2))
    dev_a = [q for q in qs if d1[q] == 1 and p1[q] == 0]; dev_b = [q for q in qs if d1[q] == 0 and p1[q] == 1]
    rep['repro_ar1_dev_rescues_n'] = len(dev_a); rep['repro_ar1_dev_regressions_n'] = len(dev_b)
    rep['repro_ar1_dev_rescues_reproduced_n'] = sum(1 for q in dev_a if d2[q] == 1 and p2[q] == 0)
    rep['repro_ar1_dev_regressions_reproduced_n'] = sum(1 for q in dev_b if d2[q] == 0 and p2[q] == 1)
    rep['expected_if_random_rescue_rate'] = {'dev_ar1_rate': sum(d1[q] for q in qs) / len(qs),
                                             'formal_ar1_rate': sum(d2[q] for q in qs) / len(qs)}
    # Fisher-type comparison: among dev rescues (AR1 dev=1,P dev=0), formal AR1>P rate vs overall formal AR1>P rate
    fa = [q for q in qs if d2[q] == 1 and p2[q] == 0]; fb = [q for q in qs if d2[q] == 0 and p2[q] == 1]
    ovf = len(fa) - len(fb)
    rep['dev_rescues_formal_net'] = sum(1 for q in dev_a if d2[q] == 1 and p2[q] == 0) - sum(1 for q in dev_a if d2[q] == 0 and p2[q] == 1)
    rep['dev_regressions_formal_net'] = sum(1 for q in dev_b if d2[q] == 1 and p2[q] == 0) - sum(1 for q in dev_b if d2[q] == 0 and p2[q] == 1)
    rep['overall_formal_net'] = ovf
    # 4-pattern table dev(AR1,P) x formal(AR1,P)
    pat = Counter((d1[q], p1[q], d2[q], p2[q]) for q in qs)
    rep['four_pattern'] = {f'{a}{b}|{c}{e}': v for (a, b, c, e), v in pat.items()}
    # signal detection: probability formal label agrees with dev label
    rep['label_agree'] = {'dev_AR1pass->formal_AR1pass': (sum(1 for q in qs if d1[q] == 1 and d2[q] == 1) / sum(1 for q in qs if d1[q] == 1)) if sum(d1[q] for q in qs) else float('nan'),
                          'dev_AR1fail->formal_AR1pass': (sum(1 for q in qs if d1[q] == 0 and d2[q] == 1) / sum(1 for q in qs if d1[q] == 0)) if sum(1 for q in qs if d1[q] == 0) else float('nan'),
                          'dev_Ppass->formal_Ppass': (sum(1 for q in qs if p1[q] == 1 and p2[q] == 1) / sum(1 for q in qs if p1[q] == 1)) if sum(p1[q] for q in qs) else float('nan'),
                          'dev_Pfail->formal_Ppass': (sum(1 for q in qs if p1[q] == 0 and p2[q] == 1) / sum(1 for q in qs if p1[q] == 0)) if sum(1 for q in qs if p1[q] == 0) else float('nan')}
    res['repeat_sampling'] = rep

    # E. complementarity on Test2765: oracle union of skills; dev559
    def oracle(maps, qs):
        k = len(maps)
        pass_any = sum(1 for q in qs if all(q in m for m in maps) and any(m[q] == 1 for m in maps))
        pass_all = sum(1 for q in qs if all(q in m for m in maps) and all(m[q] == 1 for m in maps))
        single = [sum(m[q] for q in qs if q in m) / len(qs) for m in maps]
        return {'k': k, 'n': len(qs), 'oracle_any': pass_any, 'oracle_any_rate': pass_any / len(qs), 'oracle_all': pass_all,
                'single_rates': [round(x, 4) for x in single], 'max_single': max(single)}
    comp = {}
    core = ['s0', 'a0', 'p', 'ar1']
    comp['test2765_4glm'] = oracle([arms_t[c] for c in core], qids_test)
    comp['test2765_2(P,AR1)'] = oracle([arms_t['p'], arms_t['ar1']], qids_test)
    comp['test2765_2(S0,SkillOpt)'] = oracle([arms_t['s0'], arms_t['skillopt']], qids_test)
    comp['test2765_2(A0,SkillOpt)'] = oracle([arms_t['a0'], arms_t['skillopt']], qids_test)
    comp['test2765_3(S0,A0,P,SkillOpt)'] = oracle([arms_t[c] for c in ['s0', 'a0', 'p', 'skillopt']], qids_test)
    comp['test2765_3(AR1,P,SkillOpt)'] = oracle([arms_t[c] for c in ['ar1', 'p', 'skillopt']], qids_test)
    # pairwise skill-only counts on test2765
    pw = {}
    for i, x in enumerate(['s0', 'a0', 'a1', 'p', 'ar1', 'skillopt']):
        for y in ['s0', 'a0', 'a1', 'p', 'ar1', 'skillopt']:
            if x == y: continue
            qs = [q for q in qids_test if q in arms_t[x] and q in arms_t[y]]
            pw[f'{x}_only_vs_{y}'] = sum(1 for q in qs if arms_t[x][q] == 1 and arms_t[y][q] == 0)
            pw[f'both_{x}_{y}'] = sum(1 for q in qs if arms_t[x][q] == 1 and arms_t[y][q] == 1)
    comp['pairwise_test2765'] = pw
    # dev559 skills chain
    devmaps = {c: dm[c] for c in cols_dev if c in dm and not c.startswith(('ar1_verify', 'p_verify'))}
    dv = list(dm['ar1_dev(weekend mini559)'])
    comp['dev559_glm_k1_oracle'] = oracle([dm[c] for c in ['devbase_s0', 'devbase_a0', 'p_dev_historical', 'a0fix_ext_dev(EXT)', 'a2_dev(A2)', 'ar1_dev(weekend mini559)'] if c in dm], dv)
    comp['dev559_oracle(AR1,P,EXT,A0,SkillOpt)'] = oracle([dm[c] for c in ['devbase_s0', 'devbase_a0', 'p_dev_historical', 'a0fix_ext_dev(EXT)', 'ar1_dev(weekend mini559)', 'devbase_skillopt'] if c in dm], dv)
    res['complementarity_glm'] = comp

    # F. selection noise: Gate337 val performance vs mini559 vs test2765 for candidate skills
    # (using recorded numbers; Gate only has AR1 & P per-item)
    res['selection'] = {
        'gate337': {'P': {'hard': 223, 'net_vs_s0': 16}, 'AR1': {'hard': 236, 'net_vs_s0': 29},
                    'note': 'net = rescues - regressions vs S0 reference; P ref from A0fix R1 journal'},
        'mini559': {'P_hist': 347, 'AR1_dev': 361, 'P_formal': 351, 'AR1_formal': 352},
        'test2765': {'P': 1705, 'AR1': 1728},
        'test_non_mini800(1965)': {'P': 1211, 'AR1': 1222},
        'mini_verify241': {'P': 143, 'AR1': 154},
    }
    # mini241 = f(test2765) corruption check
    (HERE / 'results_glm.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ['accuracy_full', 'ar1_p_transitions', 'ar1_p_transitions_by_kind']}, indent=0)[:3000])
    print('--- pairs (full)')
    for k, v in pairs.items():
        if v: print(f'{k:34s} n={v["n"]:4d} a={v["a_hard"]:4d} b={v["b_hard"]:4d} diff={v["diff_pp"]:+.2f} [{v["ci_lo_pp"]:+.2f},{v["ci_hi_pp"]:+.2f}] p={v["mcnemar_p"]:.3g} a_only={v["a_only"]} b_only={v["b_only"]}')
    print('--- dev pairs')
    for k, v in dp.items():
        if v: print(f'{k:44s} n={v["n"]:4d} a={v["a_hard"]:4d} b={v["b_hard"]:4d} diff={v["diff_pp"]:+.2f} [{v["ci_lo_pp"]:+.2f},{v["ci_hi_pp"]:+.2f}] p={v["mcnemar_p"]:.3g} a_only={v["a_only"]} b_only={v["b_only"]}')
    print('--- repeat sampling')
    print(json.dumps(rep, indent=0))
    print('--- complementarity')
    for k, v in comp.items():
        if k != 'pairwise_test2765': print(k, v)


if __name__ == '__main__':
    main()

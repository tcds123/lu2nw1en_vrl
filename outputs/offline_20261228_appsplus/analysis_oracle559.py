#!/usr/bin/env python3
"""Section 2 (revised): equal-budget complementarity analysis on the 559 formal-dev set.

Input: data/eval_glm_dev.csv (per-question hard for P/AR1 x 2 independent K=1 evaluations).
Every quantity below is a *post-hoc oracle* using labels from both rounds and is NOT a deployable
algorithm; the round-1->round-2 replay is the only causal-direction number and is itself
post-hoc.  Writes results_oracle559.json + out/table_oracle.tex.
"""
import csv, json, math
from pathlib import Path
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / 'data/eval_glm_dev.csv')))
Q = [r['qid'] for r in rows]
N = len(Q)


def col(c):
    return {r['qid']: int(r[c]) for r in rows}


P1 = col('p_dev_historical'); P2 = col('p_formal(559rt)')
A1 = col('ar1_dev(weekend mini559)'); A2 = col('ar1_formal(559rt)')
S0 = col('s0_formal_test')


def or2(a, b):
    return {k: int(a[k] or b[k]) for k in Q}


NAMES = ['PP', 'AA', 'P1A1', 'P1A2', 'P2A1', 'P2A2']
C = {'PP': or2(P1, P2), 'AA': or2(A1, A2), 'P1A1': or2(P1, A1), 'P1A2': or2(P1, A2),
     'P2A1': or2(P2, A1), 'P2A2': or2(P2, A2)}
M = np.array([[C[k][q] for q in Q] for k in NAMES], dtype=float)
rng = np.random.default_rng(42)
idx = rng.integers(0, N, size=(10000, N))
BS = M[:, idx].sum(axis=2)
counts = {k: int(M[i].sum()) for i, k in enumerate(NAMES)}
ci = {k: [float(x) for x in np.percentile(BS[i], [2.5, 97.5])] for i, k in enumerate(NAMES)}
mix_bs = BS[[2, 3, 4, 5]].mean(axis=0)


def fm(a, b):
    n = len(Q); ao = sum(1 for q in Q if a[q] == 1 and b[q] == 0); bo = sum(1 for q in Q if a[q] == 0 and b[q] == 1)
    both = sum(1 for q in Q if a[q] == 1 and b[q] == 1); none = n - ao - bo - both
    nn = ao + bo; m = min(ao, bo); p = 1.0
    if nn:
        lc = math.lgamma(nn + 1) - math.lgamma(m + 1) - math.lgamma(nn - m + 1); t = 1.0; rs = 1.0
        for j in range(1, m + 1):
            t *= (m - (j - 1)) / (nn - m + j); rs += t
        lp = math.log(2) + lc + math.log(rs) - nn * math.log(2); p = 1.0 if lp >= 0 else min(1.0, math.exp(lp))
    return ao, bo, both, none, p


def cmp(a, b):
    ao, bo, both, none, p = fm(C[a], C[b])
    return {'net': ao - bo, 'only_a': ao, 'only_b': bo, 'both': both, 'neither': none, 'p': p}


comp = {}
for a in NAMES:
    for b in NAMES:
        if a < b:
            comp[f'{a}-{b}'] = cmp(a, b)

# 3x3 state matrix: state = number of the two skills that pass (0/1/2) in round1 x round2
st = Counter((P1[q] + A1[q], P2[q] + A2[q]) for q in Q)
state_matrix = [[st[(i, j)] for j in range(3)] for i in range(3)]


def adv(a, b):
    return 'P' if (a, b) == (1, 0) else ('A' if (a, b) == (0, 1) else ('both' if (a, b) == (1, 1) else 'none'))


ad = Counter((adv(P1[q], A1[q]), adv(P2[q], A2[q])) for q in Q)
adv_matrix = {i: {j: ad[(i, j)] for j in ['P', 'A', 'both', 'none']} for i in ['P', 'A', 'both', 'none']}

# Replay: round-1 advantage decides which skill is used in round 2
rep = {}
for name, rule in [('ties->P', {'both': P2, 'none': P2}), ('ties->A', {'both': A2, 'none': A2}),
                   ('both->A,none->P', {'both': A2, 'none': P2}), ('both->P,none->A', {'both': P2, 'none': A2})]:
    tot = 0
    for q in Q:
        s = adv(P1[q], A1[q])
        pick = P2 if s == 'P' else (A2 if s == 'A' else rule[s])
        tot += pick[q]
    rep[name] = tot
sel_A = sum(1 for q in Q if adv(P1[q], A1[q]) == 'A'); sel_P = sum(1 for q in Q if adv(P1[q], A1[q]) == 'P')
# random equal-AR1-ratio control: choose AR1 for each item independently with prob = round-1 AR1 pass rate
r_ar1 = sum(A1.values()) / N
rng2 = np.random.default_rng(7)
tot = []
for _ in range(10000):
    pick = rng2.random(N) < r_ar1
    tot.append(sum((A2[q] if pick[i] else P2[q]) for i, q in enumerate(Q)))
tot = np.array(tot)
# control 2: same number of AR1 selections (54 as in ties->A replay), uniformly at random
tot2 = []
for _ in range(10000):
    sel = rng2.choice(N, size=sel_A, replace=False); ss = set(sel)
    tot2.append(sum((A2[Q[i]] if i in ss else P2[Q[i]]) for i in range(N)))
tot2 = np.array(tot2)
# advantage persistence: among round-1 advantage states, how often is the same-skill better in round 2
persist = {}
for s in ['P', 'A']:
    qs = [q for q in Q if adv(P1[q], A1[q]) == s]
    persist[s] = {'n': len(qs), 'round2_P': sum(P2[q] for q in qs), 'round2_A': sum(A2[q] for q in qs),
                  'same_skill_wins': sum(1 for q in qs if adv(P2[q], A2[q]) == s),
                  'other_skill_wins': sum(1 for q in qs if adv(P2[q], A2[q]) == ('A' if s == 'P' else 'P'))}
# phi / kappa for oracle comparisons? not required.

res = {'counts': counts, 'ci': ci, 'mix_mean': float(mix_bs.mean()), 'mix_ci': [float(x) for x in np.percentile(mix_bs, [2.5, 97.5])],
       'mix_vs_AA_ci': [float(x) for x in np.percentile(mix_bs - BS[1], [2.5, 97.5])],
       'mix_vs_PP_ci': [float(x) for x in np.percentile(mix_bs - BS[0], [2.5, 97.5])],
       'comparisons': comp, 'state_matrix_rows_round1_cols_round2': state_matrix,
       'advantage_matrix_rows_round1_cols_round2': adv_matrix, 'replay': rep,
       'replay_selection': {'A': sel_A, 'P': sel_P, 'ties_or_none': N - sel_A - sel_P},
       'random_equal_ratio_control': {'mean': float(tot.mean()), 'sd': float(tot.std()), 'p_ge_replay_sel_count': float((tot >= rep['both->P,none->A']).mean())},
       'random_fixed_count_control': {'mean': float(tot2.mean()), 'sd': float(tot2.std()), 'p_ge_replay_sel_count': float((tot2 >= rep['ties->A']).mean())},
       'advantage_persistence': persist,
       'baselines': {'P2': sum(P2.values()), 'A2': sum(A2.values()), 'P1': sum(P1.values()), 'A1': sum(A1.values())}}
(HERE / 'results_oracle559.json').write_text(json.dumps(res, indent=1))
# table
L = ['\\begin{tabular}{lrrrr}\\toprule', 'Pair (two K=1 evals of the same 559 items) & Oracle Pass@2 & 95\\% CI & same-skill & mixed \\\\ \\midrule']
L.append(f"P1,P2 (P x2) & {counts['PP']} & [{ci['PP'][0]:.0f},{ci['PP'][1]:.0f}] & same & -- \\\\")
L.append(f"A1,A2 (AR1 x2) & {counts['AA']} & [{ci['AA'][0]:.0f},{ci['AA'][1]:.0f}] & same & -- \\\\")
for k, lab in [('P1A1', 'P1,A1'), ('P1A2', 'P1,A2'), ('P2A1', 'P2,A1'), ('P2A2', 'P2,A2')]:
    L.append(f"{lab} & {counts[k]} & [{ci[k][0]:.0f},{ci[k][1]:.0f}] & -- & mixed \\\\")
L.append(f"mixed mean & {res['mix_mean']:.1f} & [{res['mix_ci'][0]:.0f},{res['mix_ci'][1]:.0f}] & -- & mixed \\\\")
L.append('\\bottomrule\\end{tabular}')
(HERE / 'tables/table_oracle559.tex').write_text('\n'.join(L))
print(json.dumps({k: res[k] for k in ['counts', 'mix_mean', 'replay', 'replay_selection', 'random_equal_ratio_control', 'random_fixed_count_control', 'advantage_persistence', 'state_matrix_rows_round1_cols_round2']}, indent=1))
print(json.dumps(adv_matrix, indent=0))

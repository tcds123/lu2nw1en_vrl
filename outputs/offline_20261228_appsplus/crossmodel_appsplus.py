#!/usr/bin/env python3
"""APPS-Plus cross-model (Flash / Pro) asset recovery + paired recomputation (0 API).

Sources (all read-only, no network):
  Flash  S0      : rl/train/verl1/outputs/crossmodel_baseline/phase3b-static-baseline-2765-20261120/run_20261120_030416_full/all_results.json['s0']  (2003/2765)
  Flash  Arm1    : rl/train/verl1/outputs/crossmodel_baseline/tf48-arm1-full-20261117/run_20261118_091052/test_independent_results.json            (2077/2765)
  Flash  SkillOpt: .../all_results.json['skillopt']                                                                                              (1956/2765)
  Pro    S0      : for_review/results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/test_s0_cache.json                        (2143/2695)
  Pro    Evolved : .../arm_evolved_test_cache.json                                                                                               (2162/2693)
  Pro    SkillOpt: .../arm_skillopt_test_cache.json                                                                                              (2101/2726)

Writes data/flash2765_arms.csv, data/pro2672_arms.csv, out/crossmodel_appsplus.json,
      tables/table_flash_pro.tex
"""
import json, math, csv
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path('/data/zhuldz/lunwen')
HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
DATA = HERE / 'data'; DATA.mkdir(exist_ok=True)
TAB = HERE / 'tables'; TAB.mkdir(exist_ok=True)
CB = ROOT / 'rl/train/verl1/outputs/crossmodel_baseline'
PRO = ROOT / 'for_review/results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214'

ITEMS = {str(x['id']): x for x in json.loads((ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json').read_text())}


def kind(it):
    q = it['question'].lstrip()
    if q.startswith('class Solution'):
        return 'class_solution'
    first = q.split('\n', 1)[0]
    import re
    m = re.match(r'def\s+([A-Za-z_]\w*)\((.*)$', first)
    if m and not re.match(r'^\)\s*(->.*)?:\s*$', m.group(2)):
        return 'fn_style'
    return 'stdin'


KIND = {q: kind(it) for q, it in ITEMS.items()}


def hard_of(x):
    out = {}
    for q, v in x.items():
        if v.get('agent_ok') and v.get('hard') in (0, 1):
            out[str(q)] = int(v['hard'])
    return out


def mcnemar(ao, bo):
    nn = ao + bo; m = min(ao, bo)
    if nn == 0:
        return 1.0
    lc = math.lgamma(nn + 1) - math.lgamma(m + 1) - math.lgamma(nn - m + 1)
    term = 1.0; rs = 1.0
    for j in range(1, m + 1):
        term *= (m - (j - 1)) / (nn - m + j); rs += term
    lp = math.log(2.0) + lc + math.log(rs) - nn * math.log(2.0)
    return 1.0 if lp >= 0 else min(1.0, math.exp(lp))


def paired(a, b, qids=None, n_boot=10000, seed=42):
    qs = sorted(set(a) & set(b) & (set(qids) if qids is not None else set(a)))
    n = len(qs)
    if n == 0:
        return None
    ao = sum(1 for q in qs if a[q] == 1 and b[q] == 0)
    bo = sum(1 for q in qs if a[q] == 0 and b[q] == 1)
    both = sum(1 for q in qs if a[q] == 1 and b[q] == 1)
    d = np.array([a[q] - b[q] for q in qs], dtype=float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1) * 100
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {'n': n, 'a_hard': sum(a[q] for q in qs), 'b_hard': sum(b[q] for q in qs), 'a_only': ao, 'b_only': bo, 'both': both,
            'neither': n - ao - bo - both, 'net': ao - bo, 'diff_pp': 100.0 * (ao - bo) / n,
            'ci_lo_pp': float(lo), 'ci_hi_pp': float(hi), 'mcnemar_p': mcnemar(ao, bo)}


def main():
    res = {}
    # ---- Flash
    p3 = json.loads((CB / 'phase3b-static-baseline-2765-20261120/run_20261120_030416_full/all_results.json').read_text())
    a1 = json.loads((CB / 'tf48-arm1-full-20261117/run_20261118_091052/test_independent_results.json').read_text())
    F = {'s0': hard_of(p3['s0']), 'arm1': hard_of(a1), 'skillopt': hard_of(p3['skillopt'])}
    rows = []
    for q in sorted(ITEMS, key=int):
        r = {'qid': q, 'kind': KIND[q]}
        for a in ['s0', 'arm1', 'skillopt']:
            r[a] = F[a].get(q, '')
        rows.append(r)
    with open(DATA / 'flash2765_arms.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    res['flash'] = {'counts': {a: {'n': len(m), 'hard': sum(m.values())} for a, m in F.items()},
                    'pairs': {'arm1-s0': paired(F['arm1'], F['s0']), 'arm1-skillopt': paired(F['arm1'], F['skillopt']),
                              's0-skillopt': paired(F['s0'], F['skillopt'])},
                    'by_kind': {}}
    for k in ('stdin', 'class_solution', 'fn_style'):
        qk = [q for q in ITEMS if KIND[q] == k]
        res['flash']['by_kind'][k] = {f'{a}-{b}': paired(F[a], F[b], qk) for a, b in
                                       [('arm1', 's0'), ('arm1', 'skillopt'), ('s0', 'skillopt')]}
        res['flash']['by_kind'][k]['pass'] = {a: (sum(F[a].get(q, 0) for q in qk), len([q for q in qk if q in F[a]])) for a in F}
    res['flash']['class_pass'] = {a: sum(F[a].get(q, 0) for q in ITEMS if KIND[q] == 'class_solution') for a in F}
    # harness evidence: count NameError items in arm1 / s0
    res['flash']['nameerror'] = {
        'arm1': sum(1 for v in a1.values() if "NameError" in str(v.get('fail_reason', ''))),
        's0': sum(1 for v in p3['s0'].values() if "NameError" in str(v.get('fail_reason', ''))),
        'skillopt': sum(1 for v in p3['skillopt'].values() if "NameError" in str(v.get('fail_reason', ''))),
    }

    # ---- Pro
    P = {a: hard_of(json.loads((PRO / f).read_text())) for a, f in
         [('s0', 'test_s0_cache.json'), ('evolved', 'arm_evolved_test_cache.json'), ('skillopt', 'arm_skillopt_test_cache.json')]}
    rows = []
    for q in sorted(ITEMS, key=int):
        r = {'qid': q, 'kind': KIND[q]}
        for a in ['s0', 'evolved', 'skillopt']:
            r[a] = P[a].get(q, '')
        rows.append(r)
    with open(DATA / 'pro2765_arms.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    res['pro'] = {'counts': {a: {'n': len(m), 'hard': sum(m.values())} for a, m in P.items()},
                  'pairs_common': {'evolved-s0': paired(P['evolved'], P['s0']), 'evolved-skillopt': paired(P['evolved'], P['skillopt']),
                                   's0-skillopt': paired(P['s0'], P['skillopt'])},
                  'by_kind': {}}
    for k in ('stdin', 'class_solution', 'fn_style'):
        qk = [q for q in ITEMS if KIND[q] == k]
        res['pro']['by_kind'][k] = {f'{a}-{b}': paired(P[a], P[b], qk) for a, b in
                                     [('evolved', 's0'), ('evolved', 'skillopt'), ('s0', 'skillopt')]}
        res['pro']['by_kind'][k]['pass'] = {a: (sum(P[a].get(q, 0) for q in qk), len([q for q in qk if q in P[a]])) for a in P}
    res['pro']['class_pass'] = {a: sum(P[a].get(q, 0) for q in ITEMS if KIND[q] == 'class_solution') for a in P}
    # six-arm common 2667 (GLM 3 + Pro 3): reproduce from the caches in for_review/results
    G = {};
    gbase = ROOT / 'for_review/results/crossmodel_appsplus/glm-5.2'
    G['s0'] = hard_of(json.loads((gbase / 'test_s0_cache.json').read_text()))
    G['skillopt'] = hard_of(json.loads((gbase / 'skillopt_test/arm_skillopt_test_cache.json').read_text()))
    G['routed'] = hard_of(json.loads((gbase / 'routed/arm_skillopt_test_cache.json').read_text()))
    six = set(G['s0']) & set(G['skillopt']) & set(G['routed']) & set(P['s0']) & set(P['evolved']) & set(P['skillopt'])
    res['six_arm_common'] = {'n': len(six),
                             'pass': {'glm_s0': sum(G['s0'][q] for q in six), 'glm_skillopt': sum(G['skillopt'][q] for q in six), 'glm_routed': sum(G['routed'][q] for q in six),
                                      'pro_s0': sum(P['s0'][q] for q in six), 'pro_evolved': sum(P['evolved'][q] for q in six), 'pro_skillopt': sum(P['skillopt'][q] for q in six)}}
    (HERE / 'results_crossmodel_appsplus.json').write_text(json.dumps(res, indent=1))

    # table
    L = ['\\begin{tabular}{llrrrrr}\\toprule', 'Model & Arm & N & Hard & vs S0 & vs SkillOpt & class-Sol \\\\ \\midrule']
    for a, lab in [('s0', 'S0'), ('arm1', 'Arm1(full)'), ('skillopt', 'SkillOpt')]:
        c = res['flash']['counts'][a]
        L.append(f"Flash & {lab} & {c['n']} & {c['hard']} ({c['hard']/c['n']*100:.2f}\\%) & -- & -- & {res['flash']['class_pass'][a]}/260 \\\\")
    for a, lab in [('s0', 'S0'), ('evolved', 'Evolved'), ('skillopt', 'SkillOpt')]:
        c = res['pro']['counts'][a]
        L.append(f"Pro & {lab} & {c['n']} & {c['hard']} ({c['hard']/c['n']*100:.2f}\\%) & -- & -- & {res['pro']['class_pass'][a]}/260 \\\\")
    L.append('\\bottomrule\\end{tabular}')
    (TAB / 'table_flash_pro.tex').write_text('\n'.join(L))
    print(json.dumps(res, indent=1)[:4000])


if __name__ == '__main__':
    main()

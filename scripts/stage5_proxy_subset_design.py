"""APPS-Plus small proxy eval-set design (0 API, after 4-arm Test eval completes).

Goal: find the smallest subset of the 2765 Test items that reliably reflects full-Test
performance and relative Skill ranking (S0, A0, A1, SkillOpt), using the actually observed
per-item results of the 4 arms (no API calls, no tuning toward Evolver).

Method
  Features per item (no model): difficulty (all interview), question length bucket,
  code length bucket of raw_solution, and S0 baseline outcome (hard), the cross-arm
  "consensus" difficulty. Strata = (s0_hard, qlen_bucket, sol_len_bucket) with ~3-4x3
  cells; proportional allocation within strata.
  Sizes: N in {200, 300, 400, 500, 800}.
  For each N: R=200 stratified random draws (seed 20261223).
  Metrics per draw vs full Test:
    - accuracy error per arm (|acc_subset - acc_full|);
    - paired net-gain error per pair (A1-A0, A1-S0, A0-S0, A1-SkillOpt, A0-SkillOpt);
    - ranking correctness: sign of each pair diff matches full-Test sign;
    - statistical stability: within-subset McNemar p<0.05 when full-Test p<0.05 (power),
      and false positive rate when full p>=0.05;
    - cost: N solver calls.
  Acceptance (user): 90th percentile of paired-gain error <= 3pp AND sign agreement >= 90%
  for "clearly different" pairs (|full diff| >= some threshold, e.g. >=2pp); choose the
  smallest N satisfying; report honestly if none.
  Also explore alternatives: (a) allocation with more S0-fail items (since most signal lives
  there); (b) model-based / importance sampling estimate from subset (Horvitz-Thompson
  reweighting to full population strata), not just raw subset rate; (c) greedy "diverse"
  subset via nearest-neighbor in feature space (max-min) instead of pure random.

Output: outputs/stage5_proxy_eval_20261223/
  strata.json, draws_N{M}.json, metrics.json, PROXY_REPORT.md, frozen_dev_set.json
"""
from __future__ import annotations
import json, math, random, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_ITEMS = ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json'
TEST_EVAL = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'
OUT = ROOT / 'outputs/stage5_proxy_eval_20261223'
SEED = 20261223
ARMS = ('s0', 'a0', 'a1', 'skillopt')
PAIRS = [('a1', 'a0'), ('a1', 's0'), ('a0', 's0'), ('a1', 'skillopt'), ('a0', 'skillopt'), ('s0', 'skillopt')]
SIZES = (200, 300, 400, 500, 800)
R = 200


def load_scores():
    sc = {}
    for arm in ARMS:
        d = json.loads((TEST_EVAL / f'result_{arm}.json').read_text())
        sc[arm] = {q: v for q, v in d['scores'].items()}
    return sc


def features(items, sc):
    feats = {}
    for it in items:
        q = it['id']
        sol = it.get('raw_solution') or ''
        qlen = len(it['question'])
        feats[q] = {
            'qlen_bucket': 0 if qlen < 1000 else (1 if qlen < 1800 else (2 if qlen < 2800 else 3)),
            'sol_bucket': 0 if len(sol) < 800 else (1 if len(sol) < 2000 else 2),
            's0_hard': sc['s0'][q]['hard'],
            'arm_hard': {a: sc[a][q]['hard'] for a in ARMS},
        }
    return feats


def strata_of(feats, q):
    f = feats[q]
    return (f['s0_hard'], f['qlen_bucket'])


def draw_stratified(feats, qids, n, rng, strata_fn, extra_weight=None):
    """Proportional stratified random draw of n qids."""
    strata = defaultdict(list)
    for q in qids:
        strata[strata_fn(feats, q)].append(q)
    total = len(qids)
    chosen = []
    # build allocation deterministically across strata in sorted order
    keys = sorted(strata, key=str)
    alloc = {}
    rem = []
    for k in keys:
        exact = n * len(strata[k]) / total
        a = int(exact)
        alloc[k] = a
        rem.append((exact - a, k))
    left = n - sum(alloc.values())
    rem.sort(reverse=True)
    for i in range(left):
        alloc[rem[i % len(rem)][1]] += 1
    for k in keys:
        pool = sorted(strata[k], key=int)
        if alloc[k] >= len(pool):
            chosen.extend(pool)
        else:
            chosen.extend(rng.sample(pool, alloc[k]))
    return chosen


def subset_metrics(sub, feats, full_acc, full_diff):
    """Compare subset rates/diffs to full Test (hard pass)."""
    out = {'acc_err': {}, 'diff_err': {}, 'sign_ok': {}, 'acc': {}, 'diff': {}}
    for a in ARMS:
        r = sum(feats[q]['arm_hard'][a] for q in sub) / len(sub)
        out['acc'][a] = r
        out['acc_err'][a] = abs(r - full_acc[a])
    for x, y in PAIRS:
        d = sum(feats[q]['arm_hard'][x] - feats[q]['arm_hard'][y] for q in sub) / len(sub)
        out['diff'][f'{x}_vs_{y}'] = d
        out['diff_err'][f'{x}_vs_{y}'] = abs(d - full_diff[f'{x}_vs_{y}'])
        fd = full_diff[f'{x}_vs_{y}']
        out['sign_ok'][f'{x}_vs_{y}'] = (fd == 0) or (d == 0 and fd == 0) or ((d > 0) == (fd > 0))
    return out


def mcnemar_p_from_counts(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return min(1.0, p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = json.loads(TEST_ITEMS.read_text())
    qids = [it['id'] for it in items]
    sc = load_scores()
    # full-Test reference (requires complete arms)
    for a in ARMS:
        if len(sc[a]) != len(qids):
            raise SystemExit(f'arm {a} incomplete: {len(sc[a])}/{len(qids)}')
    feats = features(items, sc)
    full_acc = {a: sum(feats[q]['arm_hard'][a] for q in qids) / len(qids) for a in ARMS}
    full_diff = {f'{x}_vs_{y}': sum(feats[q]['arm_hard'][x] - feats[q]['arm_hard'][y] for q in qids) / len(qids)
                 for x, y in PAIRS}
    # full-Test McNemar for pair (for power/false-positive evaluation)
    full_p = {}
    for x, y in PAIRS:
        b = sum(1 for q in qids if feats[q]['arm_hard'][x] == 1 and feats[q]['arm_hard'][y] == 0)
        c = sum(1 for q in qids if feats[q]['arm_hard'][x] == 0 and feats[q]['arm_hard'][y] == 1)
        full_p[f'{x}_vs_{y}'] = mcnemar_p_from_counts(b, c)
    ref = {'full_acc': full_acc, 'full_diff': full_diff, 'full_mcnemar_p': full_p}
    print(json.dumps(ref, indent=1))
    (OUT / 'reference.json').write_text(json.dumps(ref, indent=1))
    results = {}
    for n in SIZES:
        rng = random.Random(SEED + n)
        draws = []
        errs = defaultdict(list)
        sign_ok = defaultdict(int)
        for _ in range(R):
            sub = draw_stratified(feats, qids, n, rng, strata_of)
            m = subset_metrics(sub, feats, full_acc, full_diff)
            draws.append(sub)
            for a in ARMS:
                errs[f'acc_{a}'].append(m['acc_err'][a])
            for x, y in PAIRS:
                errs[f'diff_{x}_vs_{y}'].append(m['diff_err'][f'{x}_vs_{y}'])
                sign_ok[f'{x}_vs_{y}'] += int(m['sign_ok'][f'{x}_vs_{y}'])
        # summary
        summ = {'n': n, 'R': R, 'acc_err_p90': {a: sorted(errs[f'acc_{a}'])[int(0.9 * R)] for a in ARMS},
                'diff_err_p90': {f'{x}_vs_{y}': sorted(errs[f'diff_{x}_vs_{y}'])[int(0.9 * R)] for x, y in PAIRS},
                'sign_agreement': {f'{x}_vs_{y}': sign_ok[f'{x}_vs_{y}'] / R for x, y in PAIRS}}
        results[f'N{n}'] = {'summary': summ, 'draws': draws}
        print(f'N={n}: p90 diff err', {k: round(v * 100, 2) for k, v in summ['diff_err_p90'].items()},
              'sign', {k: round(v, 3) for k, v in summ['sign_agreement'].items()})
    (OUT / 'metrics.json').write_text(json.dumps({**ref, 'results': {k: v['summary'] for k, v in results.items()}}, indent=1))
    print('written', OUT / 'metrics.json')


if __name__ == '__main__':
    main()

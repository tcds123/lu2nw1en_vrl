"""Stage 5 Mini Benchmark — design study (0 API).

Compares candidate subset designs using the full-Test per-item outcomes that are
complete so far (S0 + A1; A0 / SkillOpt are added automatically once their journals
commit).  No item selection here: this only measures estimator reliability on
repeated stratified draws, for each design and size.

Designs (all item-level features are MODE-INVARIANT, i.e. definition anchored at a
protocol-visible reference arm chosen a priori — never the evaluated skill):
  D1 meta_ql_sl         : strata (ql, sl)            pure metadata, no arm
  D2 meta_listed_ql_sl  : strata (listed, ql, sl)    pure metadata, no arm
  D3 s0_ql_sl           : strata (S0, ql, sl)        baseline-pass-rate strata (phase-1)
  D4 s0_listed_bigmod   : strata (S0, listed, bigmod)
  D5 s0_listed          : strata (S0, listed)        coarse: largest feasible N in every stratum
  D6 s0_x_meta          : strata (S0, listed, ql, sl) coarsest feasible
  D7 s0_only            : strata (S0)                only 2 strata

Metric per draw: paired net gain g(sub) = mean_q [B - A] over the subset; error vs full
Test gain; p90 of |error| over R draws.  For each pair (A,B) available in full Test.

Selection rule (fixed before looking at the A0/SkillOpt numbers, written into
MINI_BENCHMARK_SPEC.md): the smallest size N in {200,300,400,500,800} whose design has
p90 |gain error| <= 3pp for every available pair AND direction agreement >= 90% for
pairs with |full diff| >= 3pp.  For pairs with |full diff| < 3pp direction agreement
is not meaningful and is reported only for information.
"""
from __future__ import annotations

import json
import math
import random
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import stage5_mini_stats as MS  # noqa: E402

OUT = ROOT / 'outputs/stage5_proxy_eval_20261223'
TEST_EVAL = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'
SEED = 20261223
SIZES = (200, 300, 400, 500, 800)
R = 300


def items_path():
    return ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json'


def meta_features(it):
    q = it['question']; low = q.lower()
    qlen = len(q); slen = len(it.get('raw_solution') or '')
    return {
        'ql': 0 if qlen < 1000 else (1 if qlen < 1800 else (2 if qlen < 2800 else 3)),
        'sl': 0 if slen < 800 else (1 if slen < 2000 else 2),
        'listed': int('there are t test cases' in low or 'first line contains a single integer t' in low
                      or 'first line contains an integer t' in low or 'first line contains t' in low
                      or 'number of test cases' in low),
        'bigmod': int('10^9 + 7' in low or '10^9+7' in low or '1000000007' in low),
    }


def load_outcomes():
    """Return {arm: {qid: hard01}} for arms with a committed Test result."""
    res = {}
    for arm in ('s0', 'a1', 'a0', 'skillopt'):
        p = TEST_EVAL / f'result_{arm}.json'
        if not p.exists():
            continue
        sc = json.loads(p.read_text())['scores']
        d = {}
        for q, v in sc.items():
            if v.get('infra') or not v.get('agent_ok'):
                d[str(q)] = None
            else:
                d[str(q)] = int(v.get('hard') == 1)
        res[arm] = d
    return res


def build_designs(qids, meta, base):
    def mk(fn):
        return MS.make_strata(qids, fn)
    designs = {
        'meta_ql_sl': mk(lambda q: (meta[q]['ql'], meta[q]['sl'])),
        'meta_listed_ql_sl': mk(lambda q: (meta[q]['listed'], meta[q]['ql'], meta[q]['sl'])),
        's0_ql_sl': mk(lambda q: (base[q], meta[q]['ql'], meta[q]['sl'])),
        's0_listed_bigmod': mk(lambda q: (base[q], meta[q]['listed'], meta[q]['bigmod'])),
        's0_listed': mk(lambda q: (base[q], meta[q]['listed'])),
        's0_x_meta': mk(lambda q: (base[q], meta[q]['listed'], meta[q]['ql'], meta[q]['sl'])),
        's0_only': mk(lambda q: (base[q],)),
    }
    return designs


def study_design(designs, outcomes_arms, pairs, qids, sizes=SIZES, R=R, seed=SEED, alloc_mode='prop', power=0.5, floor=0):
    """For each design x size x pair, repeated draws -> p90 |gain error|, direction agreement."""
    full = {}
    for a, b in pairs:
        full[(a, b)] = sum((outcomes_arms[b][q] or 0) - (outcomes_arms[a][q] or 0) for q in qids) / len(qids)
    out = {}
    for name, st in designs.items():
        for n in sizes:
            rng = random.Random(seed * 31 + n)
            errs = {p: [] for p in pairs}
            signs = {p: [] for p in pairs}
            for _ in range(R):
                sub = MS.draw_strat(st, n, rng, alloc_mode=alloc_mode, power=power, floor=floor)
                for (a, b) in pairs:
                    g = sum((outcomes_arms[b][q] or 0) - (outcomes_arms[a][q] or 0) for q in sub) / len(sub)
                    errs[(a, b)].append(abs(g - full[(a, b)]))
                    if abs(full[(a, b)]) >= 0.03:
                        signs[(a, b)].append(int((g > 0) == (full[(a, b)] > 0)))
            rec = {'design': name, 'n': n, 'alloc': alloc_mode, 'power': power, 'floor': floor,
                   'pairs': {}}
            for p in pairs:
                rec['pairs'][f'{p[0]}->{p[1]}'] = {
                    'full_diff_pp': round(100 * full[p], 3),
                    'p90_gain_err_pp': round(100 * MS.p90(errs[p]), 3),
                    'direction_agree': (sum(signs[p]) / len(signs[p])) if signs[p] else None,
                }
            out[f'{name}_N{n}'] = rec
    return out, {f'{a}->{b}': round(100 * v, 3) for (a, b), v in full.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--r', type=int, default=R)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    items = json.loads(items_path().read_text())
    qids = [str(it['id']) for it in items]
    meta = {str(it['id']): meta_features(it) for it in items}
    arms = load_outcomes()
    print('arms available:', sorted(arms))
    assert 's0' in arms and 'a1' in arms
    base = arms['s0']
    pairs = []
    for b in ('a1', 'a0', 'skillopt'):
        if b in arms:
            pairs.append(('s0', b))
    if 'a0' in arms:
        pairs.append(('a1', 'a0'))
    if 'skillopt' in arms:
        pairs.append(('a1', 'skillopt'))
        if 'a0' in arms:
            pairs.append(('a0', 'skillopt'))
    designs = build_designs(qids, meta, base)
    out, full = study_design(designs, arms, pairs, qids, R=args.r)
    print('full diffs (pp):', full)
    # compact table
    for k, rec in out.items():
        cells = []
        for p, v in rec['pairs'].items():
            s = 'NA' if v['direction_agree'] is None else f'{v["direction_agree"]:.2f}'
            cells.append(f'{p}:{v["p90_gain_err_pp"]:.2f}/{s}')
        print(k, ' '.join(cells))
    outp = Path(args.out) if args.out else OUT / 'design_study_4arm.json'
    outp.write_text(json.dumps({'seed': SEED, 'R': args.r, 'sizes': SIZES, 'full_diff_pp': full,
                                'arms': sorted(arms), 'results': out}, indent=1))
    print('written', outp)


if __name__ == '__main__':
    main()

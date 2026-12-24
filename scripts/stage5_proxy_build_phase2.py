"""Mini Benchmark — phase 2 (0 API): explore better proxy designs with S0+A1 only.

Ideas tested:
  A. meta-only strata (ql, sl) — unbiased for ANY new Skill (no result-based strata).
  B. strata (s0, ql) proportional (phase-1 design).
  C. strata (s0, ql, sl) proportional — finer baseline strata.
  D. importance weighting: meta-only strata sampling but estimate overall rate by
     post-stratification reweighting to full (s0,ql,sl) population counts.
  E. adaptive: allocate half to S0-fail strata / disagreements is NOT used (would use
     A1 info -> disallowed for new Skill eval).
  For each: R=200 draws at N in {200,300,400,500,800}; report p90 acc error for S0 & A1,
  p90 |gain - full_gain|, sign agreement, and 95% CI half-width.

Selection rule (fixed now): get p90 paired-gain error <= 3pp and direction consistency for
'clearly different' pairs (|full diff| >= 3pp) >= 90%. With only S0/A1 the only pair has
|diff| = 0.58pp (<3pp), so 'clearly different' is vacuous — we must wait for A0 & SkillOpt
for the real check. Phase 2 estimates the size curve for partner pairs with larger diffs
by simulating pairs (S0 vs A1+delta) to confirm N needed.
"""
from __future__ import annotations
import json, math, random
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/stage5_proxy_eval_20261223'
SEED = 20261223
SIZES = (200, 300, 400, 500, 800)
R = 200


def draw_strat(feats, qids, n, rng, fn):
    strata = defaultdict(list)
    for q in qids:
        strata[fn(feats, q)].append(q)
    total = len(qids)
    keys = sorted(strata, key=str)
    alloc, rem = {}, []
    for k in keys:
        exact = n * len(strata[k]) / total
        a = int(exact); alloc[k] = a; rem.append((exact - a, k))
    rem.sort(key=lambda t: (-t[0], str(t[1])))
    for i in range(n - sum(alloc.values())):
        alloc[rem[i % len(rem)][1]] += 1
    out = []
    for k in keys:
        pool = sorted(strata[k], key=int)
        a = min(alloc[k], len(pool))
        out.extend(rng.sample(pool, a) if a < len(pool) else pool)
    return out


def poststrat(feats, qids, sub, fn_est):
    """Estimate a rate by post-stratification reweighting to full population (s0,ql,sl) counts."""
    pop = Counter(fn_est(feats, q) for q in qids)
    got = defaultdict(list)
    for q in sub:
        got[fn_est(feats, q)].append(q)
    tot = 0.0
    for k, pool in got.items():
        tot += pop[k] * (sum(pool) / len(pool))
    return tot / len(qids)


def run(feats, qids, n, rng, fn, label, full_s0, full_a1, gain):
    e0, e1, eg, eg_ps, sign = [], [], [], [], []
    for _ in range(R):
        sub = draw_strat(feats, qids, n, rng, fn)
        s0 = sum(feats[q]['s0'] for q in sub) / n
        a1 = sum(feats[q]['a1'] for q in sub) / n
        e0.append(abs(s0 - full_s0)); e1.append(abs(a1 - full_a1)); eg.append(abs((a1 - s0) - gain))
        pop = Counter((feats[q]['s0'], feats[q]['ql'], feats[q]['sl']) for q in qids)
        got = defaultdict(list)
        for q in sub:
            got[(feats[q]['s0'], feats[q]['ql'], feats[q]['sl'])].append(feats[q]['a1'] - feats[q]['s0'])
        gps = sum(pop[k] * (sum(v) / len(v)) for k, v in got.items()) / len(qids)
        eg_ps.append(abs(gps - gain))
        sign.append(int(((a1 - s0) > 0) == (gain > 0)))
    p90 = lambda v: sorted(v)[int(0.9 * R)]
    return {'label': label, 'n': n, 'acc_p90_s0': p90(e0), 'acc_p90_a1': p90(e1),
            'gain_p90': p90(eg), 'gain_p90_ps': p90(eg_ps), 'sign': sum(sign) / R}


def main():
    feats = json.loads((OUT / 'features.json').read_text())
    qids = list(feats)
    full_s0 = sum(feats[q]['s0'] for q in qids) / len(qids)
    full_a1 = sum(feats[q]['a1'] for q in qids) / len(qids)
    gain = full_a1 - full_s0
    print('full', full_s0, full_a1, gain)
    designs = {
        'meta_ql_sl': lambda f, q: (f[q]['ql'], f[q]['sl']),
        's0_ql': lambda f, q: (f[q]['s0'], f[q]['ql']),
        's0_ql_sl': lambda f, q: (f[q]['s0'], f[q]['ql'], f[q]['sl']),
    }
    out = {}
    for name, fn in designs.items():
        for n in SIZES:
            rng = random.Random(SEED + n)
            r = run(feats, qids, n, rng, fn, name, full_s0, full_a1, gain)
            out[f'{name}_N{n}'] = r
            print(r)
    (OUT / 'phase2_results.json').write_text(json.dumps(out, indent=1))
    # simulate a "clearly different pair": a synthetic skill that equals S0 except flips k qids (delta=+3pp, +5pp)
    # For each n measure p90 err of delta and sign agreement; using the same strata fn meta_ql_sl & s0_ql.
    sims = {}
    for delta in (0.03, 0.05, 0.10):
        k = round(delta * len(qids))
        rng0 = random.Random(7)
        flip = set(rng0.sample(qids, k))
        syn = {q: (1 if q in flip and feats[q]['s0'] == 0 else feats[q]['s0']) if q in flip else feats[q]['s0'] for q in qids}
        # positive effect: those flipped to 1 are S0-fail
        sf = [q for q in qids if feats[q]['s0'] == 0]
        flip = set(rng0.sample(sf, k))
        syn = {q: (1 if q in flip else feats[q]['s0']) for q in qids}
        for name, fn in designs.items():
            for n in SIZES:
                rng = random.Random(SEED + 99 + n)
                errs, signs = [], []
                for _ in range(R):
                    sub = draw_strat(feats, qids, n, rng, fn)
                    g = sum(syn[q] - feats[q]['s0'] for q in sub) / n
                    errs.append(abs(g - delta)); signs.append(int(g > 0))
                p90 = sorted(errs)[int(0.9 * R)]
                sims[f'{name}_N{n}_delta{int(delta*100)}pp'] = {'p90': p90, 'sign': sum(signs) / R}
    (OUT / 'phase2_sim.json').write_text(json.dumps(sims, indent=1))
    print('sims written')


if __name__ == '__main__':
    main()

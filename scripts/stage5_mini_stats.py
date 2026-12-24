"""Stage 5 Mini Benchmark — statistics for small-subset evaluation results (0 API).

Pure functions shared by the sizing study (scripts/stage5_proxy_*.py), the designer
(scripts/stage5_mini_design_study.py), and the evaluator analysis CLI.

Conventions: a "score" per qid is hard pass 0/1 (agent_ok and not infra).  Paired net
gain between skill B and skill A:  g = (1/n) * sum_q (B[q] - A[q]) = rescue_rate - regress_rate.

CLI:
  python scripts/stage5_mini_stats.py --results <arm_dir>/result.json \
      [--baseline <arm_dir>/result.json] [--bootstrap 5000] [--seed 20261223]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n < 1000:
        p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        return min(1.0, 2 * p)
    z = (abs(b - c) - 1) / math.sqrt(n)
    return math.erfc(z / math.sqrt(2))


def valid(scores: dict, q: str):
    v = scores.get(q)
    if v is None:
        return None
    if v.get('infra') or not v.get('agent_ok'):
        return None
    return v.get('hard')


def paired(scores_a: dict, scores_b: dict, qids, bootstrap: int = 0, seed: int = 20261223):
    """Paired comparison mean[B]-mean[A] over qids valid in both."""
    b = c = both = neither = 0
    rows = []
    for q in qids:
        a = valid(scores_a, q); bb = valid(scores_b, q)
        if a is None or bb is None:
            continue
        a = int(a == 1); bb = int(bb == 1)
        rows.append((q, a, bb))
        if a == 0 and bb == 1:
            b += 1
        elif a == 1 and bb == 0:
            c += 1
        elif a == 1 and bb == 1:
            both += 1
        else:
            neither += 1
    n = len(rows)
    if n == 0:
        return None
    out = {
        'n': n, 'rate_a': (both + c) / n, 'rate_b': (both + b) / n,
        'rate_a_ci95': list(wilson(both + c, n)), 'rate_b_ci95': list(wilson(both + b, n)),
        'rescue_b_over_a': b, 'regress_b_over_a': c,
        'diff_pp': 100.0 * (b - c) / n, 'mcnemar_p': mcnemar_exact(b, c),
        'both': both, 'neither': neither,
    }
    if bootstrap:
        try:
            import numpy as np
            rng = np.random.default_rng(seed)
            d = np.array([bb - a for _, a, bb in rows], dtype=np.float64)
            idx = rng.integers(0, n, size=(bootstrap, n))
            g = d[idx].mean(axis=1) * 100.0
            out['diff_pp_ci95_boot'] = [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]
        except Exception as e:  # pragma: no cover
            out['boot_error'] = str(e)
    return out


def summarize(scores: dict, qids, bootstrap: int = 0, seed: int = 20261223):
    ks = []
    for q in qids:
        h = valid(scores, q)
        if h is not None:
            ks.append(int(h == 1))
    n = len(ks); k = sum(ks)
    out = {'n_valid': n, 'n_infra_or_invalid': len(qids) - n, 'hard_pass': k,
           'rate': k / n if n else None, 'wilson_ci95': list(wilson(k, n)) if n else None}
    if bootstrap and n:
        try:
            import numpy as np
            rng = np.random.default_rng(seed)
            arr = np.array(ks, dtype=np.float64)
            idx = rng.integers(0, n, size=(bootstrap, n))
            g = arr[idx].mean(axis=1) * 100.0
            out['rate_ci95_boot'] = [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]
        except Exception as e:  # pragma: no cover
            out['boot_error'] = str(e)
    return out


def draw_strat(strata: dict, n: int, rng, alloc_mode: str = 'prop', power: float = 0.5, floor: int = 0):
    """Allocate n over strata (dict key -> list of qids).

    prop:   proportional to stratum size (remainder by largest fractional part)
    sqrt:   size**power (power=0.5 -> Neyman-ish for equal within-stratum variance)
    floor:  guarantee at least `floor` items per stratum when the stratum is big enough
    """
    keys = sorted(strata, key=str)
    total = sum(len(strata[k]) for k in keys)
    if alloc_mode == 'prop':
        w = {k: len(strata[k]) / total for k in keys}
    elif alloc_mode == 'sqrt':
        raw = {k: len(strata[k]) ** power for k in keys}
        s = sum(raw.values())
        w = {k: raw[k] / s for k in keys}
    else:
        raise ValueError(alloc_mode)
    exact = {k: n * w[k] for k in keys}
    alloc = {k: int(exact[k]) for k in keys}
    if floor > 0:
        for k in keys:
            if alloc[k] < min(floor, len(strata[k])):
                alloc[k] = min(floor, len(strata[k]))
    diff = n - sum(alloc.values())
    if diff > 0:
        rem = sorted(keys, key=lambda k: (-(exact[k] - int(exact[k])), str(k)))
        i = 0
        while diff > 0 and i < 100000:
            k = rem[i % len(rem)]
            if alloc[k] < len(strata[k]):
                alloc[k] += 1; diff -= 1
            i += 1
    elif diff < 0:
        rem = sorted(keys, key=lambda k: (exact[k] - int(exact[k]), str(k)))
        i = 0
        while diff < 0 and i < 100000:
            k = rem[i % len(rem)]
            lo = min(floor, len(strata[k])) if floor > 0 else 0
            if alloc[k] > lo:
                alloc[k] -= 1; diff += 1
            i += 1
    out = []
    for k in keys:
        pool = sorted(strata[k], key=str)
        a = alloc[k]
        out.extend(rng.sample(pool, a) if a < len(pool) else pool)
    return out


def make_strata(qids, fn) -> dict:
    d = defaultdict(list)
    for q in qids:
        d[fn(q)].append(q)
    return d


def p90(vals):
    if not vals:
        return float('nan')
    return sorted(vals)[min(len(vals) - 1, int(math.ceil(0.9 * len(vals))) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--baseline', default=None)
    ap.add_argument('--bootstrap', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=20261223)
    a = ap.parse_args()

    def load(p):
        d = json.loads(Path(p).read_text())
        return d['scores'], d

    sc, meta = load(a.results)
    qids = sorted(sc, key=str)
    qids = sorted(sc, key=lambda x: (len(x), x))
    out = {'arm': meta.get('arm'), 'subset': meta.get('subset'), 'skill_file': meta.get('manifest', {}).get('skill_file'),
           'skill_sha256': meta.get('manifest', {}).get('skill_file_sha256'),
           'summary': summarize(sc, qids, a.bootstrap, a.seed)}
    if a.baseline:
        sb, mb = load(a.baseline)
        cq = sorted(set(sc) & set(sb), key=lambda x: (len(x), x))
        out['baseline_arm'] = mb.get('arm')
        out['baseline_summary'] = summarize(sb, cq, a.bootstrap, a.seed)
        out['paired_vs_baseline'] = paired(sb, sc, cq, a.bootstrap, a.seed)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == '__main__':
    main()

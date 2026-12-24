"""Stage 5 v3 Test analysis (0 API): rate, CI, paired rescue/regression, McNemar, cost.

Reads outputs/stage5_formal_20261219/TEST_EVAL/journal_<arm>.sqlite for s0, a0, a1, skillopt.
Protocol: outputs/stage5_formal_20261219/TEST_PROTOCOL_FROZEN.md.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'
ARMS = ('s0', 'a0', 'a1', 'skillopt')
SEED = 20261216
BOOT_N = 20000


def load_arm(arm):
    d = sqlite3.connect(OUT / f'journal_{arm}.sqlite')
    row = d.execute('SELECT value FROM rounds WHERE round=1').fetchone()
    d.close()
    return json.loads(row[0]) if row else None


def mcnemar_exact(b, c):
    """Two-sided exact (binomial) McNemar p.

    Computed in log space: with n = b + c up to ~600 the direct float ratio
    2*sum_{i<=min(b,c)} C(n,i)/2**n underflows to 0.0 (2**n > 1e300),
    so the p-value must be evaluated via log/ratio accumulation.
    """
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    # C(n,m) in log space; sum over i<=m dominated by the last term, use ratios
    log_c = math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(n - m + 1)
    term = 1.0
    ratio_sum = 1.0
    for j in range(1, m + 1):
        term *= (m - (j - 1)) / (n - m + j)
        ratio_sum += term
    log_p = math.log(2.0) + log_c + math.log(ratio_sum) - n * math.log(2.0)
    if log_p >= 0.0:
        return 1.0
    return min(1.0, math.exp(log_p))


def bootstrap_diff(a, b, qids):
    """20,000 qid-paired bootstrap of mean(a)-mean(b) over qids; returns (point, lo, hi).

    Vectorised with numpy; seed 20261216 (fixed by frozen protocol)."""
    import numpy as np
    rng = np.random.default_rng(SEED)
    diffs = np.array([a[q] - b[q] for q in qids], dtype=float)
    n = len(diffs)
    point = float(diffs.mean())
    idx = rng.integers(0, n, size=(BOOT_N, n))
    vals = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def main():
    data = {}
    for arm in ARMS:
        r = load_arm(arm)
        if not r:
            print(f'[analyze] missing arm {arm}')
            continue
        data[arm] = r
    if len(data) < 2:
        print('not enough arms yet')
        return
    # per-arm summary
    summ = {}
    for arm, r in data.items():
        scores = r['scores']
        n = len(scores)
        ok = {q: v for q, v in scores.items() if v.get('agent_ok') and not v.get('infra')}
        hard = {q: v['hard'] for q, v in ok.items()}
        n_hard = sum(hard.values())
        rate = n_hard / len(ok) if ok else None
        # 95% CI on rate (Wilson)
        z = 1.959964
        p = rate or 0
        denom = 1 + z * z / max(1, len(ok))
        centre = (p + z * z / (2 * len(ok))) / denom
        half = z * math.sqrt(p * (1 - p) / len(ok) + z * z / (4 * len(ok) ** 2)) / denom
        summ[arm] = {'n': n, 'n_ok': len(ok), 'n_infra': n - len(ok), 'hard_pass': n_hard, 'rate': rate,
                     'wilson_lo': centre - half, 'wilson_hi': centre + half, 'calls': r.get('spent'),
                     'wall_s': r.get('wall_s'), 'infra_qids': [q for q, v in scores.items()
                                                               if not (v.get('agent_ok') and not v.get('infra'))]}
    # common valid set across all arms present
    arms = list(data)
    common = set(next(iter(data[a]['scores'].values())).keys() if False else data[arms[0]]['scores'].keys())
    for a in arms[1:]:
        common &= set(data[a]['scores'].keys())
    valid = []
    for q in common:
        vs = [data[a]['scores'][q] for a in arms]
        if all(v.get('agent_ok') and not v.get('infra') for v in vs):
            valid.append(q)
    valid.sort(key=int)
    hard = {a: {q: data[a]['scores'][q]['hard'] for q in valid} for a in arms}
    # paired-common accuracy (same n for every arm, so single-arm rates and paired
    # differences are on one footing; the per-arm all-valid rates in `arms` stay
    # for reference — they are NOT comparable across arms when one has infra).
    paired = {}
    for a in arms:
        din = sum(hard[a].values())
        prate = din / len(valid) if valid else None
        z = 1.959964
        p = prate or 0
        denom = 1 + z * z / max(1, len(valid))
        centre = (p + z * z / (2 * len(valid))) / denom
        half = z * math.sqrt(p * (1 - p) / len(valid) + z * z / (4 * len(valid) ** 2)) / denom
        paired[a] = {'n_common': len(valid), 'hard_pass_common': din, 'rate_common': prate,
                     'wilson_lo_common': centre - half, 'wilson_hi_common': centre + half}
    pairs = {}
    import itertools
    for x, y in itertools.permutations(arms, 2):
        b = sum(1 for q in valid if hard[x][q] == 1 and hard[y][q] == 0)
        c = sum(1 for q in valid if hard[x][q] == 0 and hard[y][q] == 1)
        pt, lo, hi = bootstrap_diff({q: hard[x][q] for q in valid}, {q: hard[y][q] for q in valid}, valid)
        p_exact = mcnemar_exact(b, c)
        pairs[f'{x}_vs_{y}'] = {'b_only_x': b, 'c_only_y': c, 'diff_pp': round(pt * 100, 3),
                                'ci95_lo_pp': round(lo * 100, 3), 'ci95_hi_pp': round(hi * 100, 3),
                                'mcnemar_p': float(f'{p_exact:.3e}') if p_exact < 1e-4 else round(p_exact, 5)}
    # layered: S0-pass kept / S0-fail rescued
    layered = {}
    if 's0' in hard:
        for a in ('a0', 'a1', 'skillopt'):
            if a in hard:
                s0p = [q for q in valid if hard['s0'][q] == 1]
                s0f = [q for q in valid if hard['s0'][q] == 0]
                layered[a] = {'s0_pass_kept': f'{sum(hard[a][q] for q in s0p)}/{len(s0p)}',
                              's0_fail_rescued': f'{sum(hard[a][q] for q in s0f)}/{len(s0f)}', }
    # cost from journals (prompt/completion tokens)
    cost = {}
    for arm in data:
        d = sqlite3.connect(OUT / f'journal_{arm}.sqlite')
        tin = tout = 0
        n_call = 0
        for (resp,) in d.execute('select response from calls where response is not null'):
            u = json.loads(resp).get('usage') or {}
            tin += u.get('prompt_tokens', 0); tout += u.get('completion_tokens', 0); n_call += 1
        d.close()
        cost[arm] = {'calls': n_call, 'in_tokens': tin, 'out_tokens': tout,
                     'avg_total_per_item': round((tin + tout) / max(1, n_call), 1)}
    import hashlib
    _pp = ROOT / 'outputs/stage5_formal_20261219/TEST_PROTOCOL_FROZEN.md'
    out = {'protocol_sha256': hashlib.sha256(_pp.read_bytes()).hexdigest() if _pp.exists() else None, 'arms': summ,
           'paired_common': paired,
           'common_valid_n': len(valid), 'pairs': pairs, 'layered_vs_s0': layered, 'cost': cost}
    (OUT / 'test_analysis.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ('arms', 'common_valid_n', 'layered_vs_s0', 'cost')}, indent=1))
    print(json.dumps(pairs, indent=1))


if __name__ == '__main__':
    main()

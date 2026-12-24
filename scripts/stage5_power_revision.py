"""Stage 5 power planning: read only the three original GLM Val logs, never Test."""
from itertools import combinations
from pathlib import Path
from math import ceil
import hashlib
import json

import numpy as np
from scipy.stats import binom, norm

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'


def pair(a, b):
    if a.keys() != b.keys():
        raise ValueError('Val ID mismatch')
    valid = sorted(k for k in a if None not in (a[k], b[k]))
    wins = sum((a[k], b[k]) == (0, 1) for k in valid)
    losses = sum((a[k], b[k]) == (1, 0) for k in valid)
    return dict(n=len(valid), wins=wins, losses=losses, discordance=(wins + losses) / len(valid),
                paired_ids_sha256=hashlib.sha256(json.dumps(valid, separators=(',', ':')).encode()).hexdigest())


def exact_power(n, q, delta, alpha=.05, min_observed=None):
    """Unconditional over D~Bin(n,q); conditional exact two-sided McNemar."""
    d = np.arange(n + 1)
    low = binom.ppf(alpha / 2, d, .5).astype(int)
    low -= binom.cdf(low, d, .5) > alpha / 2
    p = (1 + delta / q) / 2
    if min_observed is None:
        reject = binom.cdf(low, d, p) + binom.sf(d - low - 1, d, p)
    else:
        # Positive observed direction and point threshold in net integer units.
        required_wins = (d + ceil(n * min_observed) + 1) // 2
        reject = binom.sf(np.maximum(d - low, required_wins) - 1, d, p)
    return float(np.dot(binom.pmf(d, n, q), reject))


def plan(q, delta, target):
    # Round upward and verify exact achieved power; not a claim of smallest exact n.
    approx = ceil(((norm.ppf(.975) * q**.5 + norm.ppf(target) * (q - delta**2)**.5) / delta)**2)
    n = ceil(approx / 10) * 10
    while exact_power(n, q, delta) < target:
        n += 10
    return dict(normal_n=approx, plan_n=n, exact_power=exact_power(n, q, delta))


def main():
    versions, base, files = {}, None, {}
    for t in (1, 2, 3):
        f = RUN / f'net_val_iter{t}.jsonl'
        raw = f.read_bytes()
        files[str(f.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(x) for x in raw.splitlines()]
        current = {str(x['id']): x['s0_status'] for x in rows}
        if len(rows) != len(current) or (base is not None and current != base):
            raise ValueError('duplicate ID or changed S0 status')
        base = current
        versions[f'r{t}'] = {str(x['id']): x['cand_status'] if x['cand_agent_ok'] else None for x in rows}
    internal = {f'{a}:{b}': pair(versions[a], versions[b]) for a, b in combinations(versions, 2)}
    by_s0 = {f'S0:{b}': pair(base, v) for b, v in versions.items()}
    qs = [x['discordance'] for x in internal.values()]
    q_plan = max(qs)
    powers = [{'discordance': q, 'delta': delta, 'power': target, **plan(q, delta, target)}
              for q in (min(qs), q_plan, .30) for delta in (.03, .04, .05) for target in (.8, .9)]
    n0 = plan(q_plan, .03, .8)['plan_n']
    missing = []
    for f in (0, .02, .05, .10, .15):
        for arms in (2, 3, 4):
            for mode, keep in [('shared', 1-f), ('independent', (1-f)**arms), ('union_bound', max(0, 1-arms*f))]:
                missing.append(dict(per_arm_missing=f, arms=arms, mode=mode, retained_fraction=keep,
                                    expected_pairs_from_337=337*keep, raw_for_3pp_80=ceil(n0/keep)))
    primary_gate = [{'delta': delta, 'n': n, 'two_sided_power': exact_power(n, q_plan, delta),
                     'point_and_exact_power': exact_power(n, q_plan, delta, min_observed=.03)}
                    for n in (337, 720, 940, 1110, 1460, 1950, 2590) for delta in (.03, .04, .05)]
    partial_gate_plans = []
    for delta in (.04, .05):
        for target in (.8, .9):
            n = plan(q_plan, delta, target)['plan_n']
            while exact_power(n, q_plan, delta, min_observed=.03) < target:
                n += 10
            partial_gate_plans.append({'delta': delta, 'target': target, 'plan_n': n,
                                       'power': exact_power(n, q_plan, delta, min_observed=.03)})
    print(json.dumps(dict(files=files, vs_s0=by_s0, candidate_pairs=internal, primary_planning_q=q_plan,
                          powers=powers, missingness=missing, primary_gate_power=primary_gate,
                          partial_gate_plans=partial_gate_plans), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

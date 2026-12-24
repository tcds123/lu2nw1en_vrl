"""Mini Benchmark construction — phase 1 (0 API, uses completed S0 + A1 Test results +
all 2765 item metadata).  Runs now, while A0/SkillOpt Test evals still execute.

Steps:
  1. Build item feature table for all 2765 test items from metadata + completed arms
     (S0, A1 hard outcomes). Features: S0 hard, A1 hard, S0/A1 disagreement, question
     length bucket, raw_solution length bucket, difficulty (all interview).
  2. Stratified (proportional) sampling of sizes N in {200,300,400,500,800}, R=200 draws
     each (seed 20261223) — evaluate error of:
       - S0 and A1 accuracy estimate (|subset - full|);
       - A1 vs S0 paired net gain (rescue - regression) error;
       - sign agreement of A1-S0 direction;
       - McNemar stability;
     report p90 errors & sign agreement per size.
  3. Also evaluate TWO alternative proxy estimators:
       (a) Horvitz-Thompson reweighted estimate using strata sizes (unbiased for full);
       (b) allocate extra weight to S0-fail / disagreement strata (design where signal is).
  4. Freeze candidate "dev-size" sets for the smallest approved size and export full
     item data (question, test_code, id) for those qids for future new-Skill eval.
  5. Build the small-eval entrypoint script supporting ANY new Skill (0 API now; the
     script is ready to be invoked later for a given skill file + N).
"""
from __future__ import annotations
import json, math, random, sys
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_ITEMS = ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json'
TEST_EVAL = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'
OUT = ROOT / 'outputs/stage5_proxy_eval_20261223'
SEED = 20261223
SIZES = (200, 300, 400, 500, 800)
R = 200


def load_done(arm):
    p = TEST_EVAL / f'result_{arm}.json'
    if not p.exists():
        return None
    return json.loads(p.read_text())['scores']


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2)


def build_features(items, s0, a1):
    out = {}
    for it in items:
        q = it['id']
        qlen = len(it['question'])
        slen = len(it.get('raw_solution') or '')
        s0h = s0[q]['hard']
        a1h = a1[q]['hard']
        out[q] = {
            's0': s0h, 'a1': a1h,
            'ql': 0 if qlen < 1000 else (1 if qlen < 1800 else (2 if qlen < 2800 else 3)),
            'sl': 0 if slen < 800 else (1 if slen < 2000 else 2),
            'disagree': int(s0h != a1h),
        }
    return out


def strata_s0_ql(feats, q):
    f = feats[q]
    return (f['s0'], f['ql'])


def strata_full(feats, q):
    f = feats[q]
    return (f['s0'], f['a1'], f['ql'])


def draw(feats, qids, n, rng, strata_fn):
    strata = defaultdict(list)
    for q in qids:
        strata[strata_fn(feats, q)].append(q)
    total = len(qids)
    keys = sorted(strata, key=str)
    alloc = {}
    rem = []
    for k in keys:
        exact = n * len(strata[k]) / total
        a = int(exact)
        alloc[k] = a
        rem.append((exact - a, k))
    left = n - sum(alloc.values())
    rem.sort(key=lambda t: (-t[0], str(t[1])))
    for i in range(left):
        alloc[rem[i % len(rem)][1]] += 1
    out = []
    for k in keys:
        pool = sorted(strata[k], key=int)
        a = min(alloc[k], len(pool))
        out.extend(rng.sample(pool, a) if a < len(pool) else pool)
    return out


def estimate_ht(feats, qids, sub, strata_fn, metric):
    """Horvitz-Thompson: sum over sampled items metric(q) * N_h / n_h / N."""
    N = len(qids)
    strata = defaultdict(list)
    for q in qids:
        strata[strata_fn(feats, q)].append(q)
    enc = Counter(strata_fn(feats, q) for q in sub)
    tot = 0.0
    for q in sub:
        k = strata_fn(feats, q)
        tot += metric(q) * (len(strata[k]) / enc[k])
    return tot / N


def stats_for_size(feats, qids, n, rng, strata_fn, label, full_s0, full_a1, full_gain):
    R = 200
    acc_s0, acc_a1, gain, gain_ht, sign_ok, p_values = [], [], [], [], [], []
    for _ in range(R):
        sub = draw(feats, qids, n, rng, strata_fn)
        a0 = sum(feats[q]['s0'] for q in sub) / len(sub)
        a1 = sum(feats[q]['a1'] for q in sub) / len(sub)
        g = a1 - a0
        acc_s0.append(abs(a0 - full_s0))
        acc_a1.append(abs(a1 - full_a1))
        gain.append(abs(g - full_gain))
        gh = estimate_ht(feats, qids, sub, strata_fn, lambda q: feats[q]['a1'] - feats[q]['s0'])
        gain_ht.append(abs(gh - full_gain))
        sign_ok.append(int((g > 0) == (full_gain > 0)) if full_gain != 0 else int(g == 0))
        b = sum(1 for q in sub if feats[q]['a1'] == 1 and feats[q]['s0'] == 0)
        c = sum(1 for q in sub if feats[q]['a1'] == 0 and feats[q]['s0'] == 1)
        p_values.append(mcnemar(b, c))
    p90 = lambda v: sorted(v)[int(0.9 * R)]
    return {'label': label, 'n': n, 'acc_err_p90_s0': p90(acc_s0), 'acc_err_p90_a1': p90(acc_a1),
            'gain_err_p90': p90(gain), 'gain_err_p90_HT': p90(gain_ht),
            'gain_max_err': max(gain), 'sign_agree': sum(sign_ok) / R,
            'mc_sig_rate': sum(1 for p in p_values if p < 0.05) / R,
            'full_gain': full_gain}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = json.loads(TEST_ITEMS.read_text())
    qids = [it['id'] for it in items]
    s0 = load_done('s0'); a1 = load_done('a1')
    if s0 is None or a1 is None:
        raise SystemExit('need s0 and a1 results first')
    feats = build_features(items, s0, a1)
    (OUT / 'features.json').write_text(json.dumps(feats))
    full_s0 = sum(feats[q]['s0'] for q in qids) / len(qids)
    full_a1 = sum(feats[q]['a1'] for q in qids) / len(qids)
    full_gain = full_a1 - full_s0
    print(f'full: S0={full_s0:.4f} A1={full_a1:.4f} gain={full_gain:+.4f}')
    res = {}
    for n in SIZES:
        rng = random.Random(SEED + n)
        res[f'N{n}'] = stats_for_size(feats, qids, n, rng, strata_s0_ql, 's0_ql_prop', full_s0, full_a1, full_gain)
        print(res[f'N{n}'])
    (OUT / 'phase1_results.json').write_text(json.dumps(res, indent=1))
    # export: for each N, save a materialized candidate subset (draw 0) with full item data
    for n in SIZES:
        rng = random.Random(SEED + n)
        sub = draw(feats, qids, n, rng, strata_s0_ql)
        sub_sorted = sorted(sub, key=int)
        (OUT / f'candidate_N{n}_qids.json').write_text(json.dumps(sub_sorted))
        byid = {it['id']: it for it in items}
        items_sub = [byid[q] for q in sub_sorted]
        (OUT / f'candidate_N{n}_items.json').write_text(json.dumps(items_sub, ensure_ascii=False))
    print('written phase1 results + candidate exports')


if __name__ == '__main__':
    main()

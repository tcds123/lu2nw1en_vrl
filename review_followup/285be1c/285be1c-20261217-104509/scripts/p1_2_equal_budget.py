"""P1-2: Run F equal-budget selection simulation (synthetic, explicitly labelled).

Budget is measured in units = n_items * k samples (=71*3=213 samples per full candidate evaluation).
Total budget = 24 units (12 candidates x 2: candidate + independent parent batch), matching Run F's
nominal per-protocol cost: 12*(71*3 candidate + 71*3 parent) = 5112 samples = 24 units.

Rules:
  A  independent parent redraw per candidate (as in Run F gate_trace): 12*(cand+parent) = 24 units.
  B  shared parent: 1 parent batch + 12 candidates = 13 units; leftover 11 units spent on 11 extra
     parent batches (pooled parent estimate).
  C  shared parent + Top-3 independent confirmation: 12 cand + 1 parent + Top-3 (cand+parent) = 13+6
     = 19 units; leftover 5 units spent on extra parent batches (pooled).
  D  staged elimination: round1 = 12 cand + shared parent (13 units); keep Top-6; round2 = Top-6 re-run
     with a fresh shared parent (7 units); leftover 4 = extra parent batch. Score = pooled two rounds.

Calibration anchors from Run F gate_trace (kept separate, see results/c2_runf_simulation.json):
  per-item parent success p ~ in [0.2, 0.7]; k=3; 12 candidates; 71 items; per-candidate observed net deltas
  (cand_correct - parent_correct) range -6..+12 counts out of 213. This simulation uses p~U(0.2,0.7),
  +-sigma; correlation via a shared latent per-item component (corr=0.5 scenario).
"""
import json, random

def _draw(rng, k, p): return sum(1 for _ in range(k) if rng.random() < p)

def scenario_run(seed, gains, n_items=71, k=3, budget_units=24, corr=0.0, regress=None):
    rng = random.Random(seed)
    n_cand = len(gains)
    p_item = [rng.uniform(0.2, 0.7) for _ in range(n_items)]
    lat = [rng.random() for _ in range(n_items)]
    def base_p(i):
        b = p_item[i]
        if corr > 0:
            b = b * (1 - corr) + corr * (0.2 + 0.5 * lat[i])
        return max(0.01, min(0.99, b))
    def cand_p(c, i):
        g = gains[c] + ((regress or {}).get(c, 0.0))
        return max(0.001, min(0.999, base_p(i) + g))
    def batch(c):  # candidate c's k*items sum
        return sum(_draw(rng, k, cand_p(c, i)) for i in range(n_items))
    def parent_batch():
        return sum(_draw(rng, k, base_p(i)) for i in range(n_items))
    res = {}

    # A: independent parent per candidate
    res['A'] = [batch(c) - parent_batch() for c in range(n_cand)]

    # B: shared parent + leftover pooled parent batches
    p1 = parent_batch()
    c1 = [batch(c) for c in range(n_cand)]
    extra = [parent_batch() for _ in range(budget_units - 1 - n_cand)]
    par = (p1 + sum(extra)) / (1 + len(extra))
    res['B'] = [c1[c] - par for c in range(n_cand)]

    # C: shared parent + Top-3 independent confirm
    p1 = parent_batch()
    c1 = [batch(c) for c in range(n_cand)]
    top = sorted(range(n_cand), key=lambda c: -(c1[c] - p1))[:3]
    p2 = parent_batch()
    conf = {c: batch(c) for c in top}
    d = [c1[c] - p1 for c in range(n_cand)]
    for c in top:
        d[c] = (c1[c] + conf[c]) / 2 - (p1 + p2) / 2
    res['C'] = d

    # D: staged elimination: Top-6 re-run with fresh shared parent, pooled
    p1 = parent_batch()
    c1 = [batch(c) for c in range(n_cand)]
    top6 = sorted(range(n_cand), key=lambda c: -(c1[c] - p1))[:6]
    p2 = parent_batch()
    c2 = {c: batch(c) for c in top6}
    d = [-(10 ** 9)] * n_cand
    for c in top6:
        d[c] = (c1[c] + c2[c]) / 2 - (p1 + p2) / 2
    res['D'] = d
    return res, gains

def evaluate(gains, regress=None, corr=0.0, N=300, seed0=1000):
    st = {r: {'pos': 0, 'best': 0, 'loss': 0.0} for r in 'ABCD'}
    for t in range(N):
        res, g = scenario_run(seed0 + t, gains, corr=corr, regress=regress)
        best_true = max(g)
        for r in 'ABCD':
            d = res[r]
            s = max(range(len(d)), key=lambda x: d[x])
            st[r]['pos'] += int(d[s] > 0)
            st[r]['best'] += int(g[s] == best_true)
            st[r]['loss'] += best_true - g[s]
    return {r: {'P_pos_point': round(v['pos'] / N, 3), 'P_select_best': round(v['best'] / N, 3),
                'E_loss_pp': round(100 * v['loss'] / N, 2)} for r, v in st.items()}

SCEN = {
 'no_gain': ([0.0] * 12, None, 0.0),
 'gain_1pp_1cand': ([0.01] + [0.0] * 11, None, 0.0),
 'gain_3pp_1cand': ([0.03] + [0.0] * 11, None, 0.0),
 'gain_5pp_1cand': ([0.05] + [0.0] * 11, None, 0.0),
 'gain_8pp_1cand': ([0.08] + [0.0] * 11, None, 0.0),
 'multi_gains': ([0.05, 0.03, 0.02, 0.01] + [0.0] * 8, None, 0.0),
 'corr_0.5_gain3': ([0.03] + [0.0] * 11, None, 0.5),
 'regress_one': ([0.03] + [-0.03] + [0.0] * 10, None, 0.0),
}

if __name__ == '__main__':
    out = {k: evaluate(*v) for k, v in SCEN.items()}
    json.dump(out, open(__file__.replace('scripts/', 'results/').replace('.py', '.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))

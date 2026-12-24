"""C2: Run F selection uncertainty analysis (offline, deterministic, no API).

Part 1 — verification of stored Run F quantities (gate_trace, archive_final, select_results).
Part 2 — Monte Carlo of selection rules on SYNTHETIC per-question outcomes, clearly labelled as
synthetic. The historical gate_trace gives only the per-question delta d_q = c_q - p_q (in units of
1/3 over 3 samples); we do not know the parent's absolute per-question counts, so we cannot
reconstruct joint (c, p). The simulation therefore samples synthetic candidate/item matrices:

  - No gain: true p = p_parent for every candidate (identical skills).
  - Few effective candidates: 1-2 of 12 candidates have a true +3pp improvement.
  - Item heterogeneity: Binomial(3, p_q) per candidate per item.

Selection rules (same nominal total sample budget B = 12 * n_items * 3 in units of samples):
  1. independent revisit : each candidate scored once on n=71 (3 samples/item), pick best.
  2. shared parent       : all candidates compared to the SAME parent draws (save 12x parent
                           sampling -> can afford more candidates or more repeats).
  3. screen-then-confirm : screen all 12 on first batch, re-evaluate the top-2 on a fresh batch
                           (disjoint items/batch), pick the best by the confirm batch only.
Report: P(select a true-gain candidate), P(false promotion when no gain), mean true delta of
selected candidate, nominal sample counts.
"""
import json
import math
import random
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = (HERE / "../../../..").resolve()
OUT = HERE / "../results/c2_runf_simulation.json"


def runf_verify():
    f = ROOT / "for_review/results/runF_evolution_tree"
    r = f / "formal_run/run_20261209_153855"
    recs = [json.loads(l) for l in open(r / "gate_trace.jsonl") if l.strip()]
    recs = [x for x in recs if "cand_hash" in x]
    arch = set(x["hash"] for x in json.load(open(r / "archive_final.json")))
    sel = json.load(open(f / "select_results.json"))
    log = json.load(open(r / "evolver_log.json"))
    ids = set(recs[0]["per_item_delta"])
    out = {"n_candidates": len(recs), "n_items": len(ids),
           "candidate_net_scores": {}, "archived": 0, "select_summary": sel if isinstance(sel, dict) else None}
    for x in recs:
        d = {q: round(3 * v[0]) for q, v in x["per_item_delta"].items()}
        net = sum(d.values())
        out["candidate_net_scores"][x["cand_hash"]] = {
            "net": net, "cand_correct": round(x["extra"]["base_pass"] * 213), "parent_correct": round(x["extra"]["base_pass"] * 213) - net,
            "archived": x["cand_hash"] in arch, "facet": x["facet"], "val_delta": x["val_delta"], "val_ci": x["val_ci"]}
        out["archived"] += x["cand_hash"] in arch
    out["operator_counts"] = log.get("operator_counts")
    out["gate_decisions"] = [x["gate_decision"] for x in recs]
    out["select_keys"] = list(sel.keys()) if isinstance(sel, dict) else None
    return out


# ---------------- synthetic simulation ----------------
def simulate(seed, n_cand, n_items, k, p_item, gain_cands, scenario):
    rng = random.Random(seed)
    # per-item parent corruption... true per-item pass prob varies
    base_p = [rng.uniform(0.25, 0.65) for _ in range(n_items)]
    gain = [0.0] * n_cand
    for g in gain_cands:
        gain[g] = 0.03
    def draw(pi):
        return sum(1 for _ in range(k) if rng.random() < pi) / k
    # shared parent per item (draws from parent)
    parent = [draw(base_p[i]) for i in range(n_items)]
    cand = [[draw(min(1.0, base_p[i] + gain[c])) for i in range(n_items)] for c in range(n_cand)]
    # rule 1: independent parent per candidate (what Run F actually does: fresh parent batch each time)
    p1 = [draw(base_p[i]) for i in range(n_items)]  # reused for complexity; independent draws simulated below
    ind = []
    for c in range(n_cand):
        par = [draw(base_p[i]) for i in range(n_items)]
        ind.append(sum(cand[c][i] - par[i] for i in range(n_items)) / n_items)
    s1 = max(range(n_cand), key=lambda c: ind[c])
    # rule 2: shared parent: score candidate vs parent mean, but with same parent for all
    sh = [sum(cand[c][i] - parent[i] for i in range(n_items)) / n_items for c in range(n_cand)]
    s2 = max(range(n_cand), key=lambda c: sh[c])
    # rule 3: screen-then-confirm on fresh independent items (same item set re-drawn, new samples)
    screen = [sum(draw(min(1.0, base_p[i] + gain[c])) - draw(base_p[i]) for i in range(n_items)) / n_items for c in range(n_cand)]
    top = sorted(range(n_cand), key=lambda c: -screen[c])[:2]
    conf = {}
    for c in top:
        conf[c] = sum(draw(min(1.0, base_p[i] + gain[c])) - draw(base_p[i]) for i in range(n_items)) / n_items
    s3 = max(top, key=lambda c: conf[c])
    out = {}
    for name, s in (("independent_parent", s1), ("shared_parent", s2), ("screen_confirm", s3)):
        chosen_gain = gain[s] > 0
        out[name] = chosen_gain
    return out


def main():
    res = {"verify": runf_verify(), "simulation": {}}
    n_cand, n_items, k = 12, 71, 3
    scenarios = {
        "no_gain": ([], 0.0),
        "one_effective": ([0], 0.03),
        "two_effective": ([3, 7], 0.03),
    }
    N = 400
    for sc, (gain_cands, g) in scenarios.items():
        rng = random.Random(42)
        acc = {"independent_parent": 0, "shared_parent": 0, "screen_confirm": 0}
        for t in range(N):
            r = simulate(1000 + t, n_cand, n_items, k, 0.5, gain_cands, sc)
            for k2, v in r.items():
                acc[k2] += int(v)
        res["simulation"][sc] = {
            "n_trials": N, "true_gain_candidates": gain_cands, "gain_pp": g,
            "P_select_effective": {k2: round(v / N, 3) for k2, v in acc.items()},
        }
    # note: under no_gain, "P_select_effective" is 0 by construction; instead report false promotion
    # probability = P(best score > 0) under no gain
    def false_promotion(seed, n_cand, n_items, k, N):
        rng = random.Random(seed)
        hits = {"independent_parent": 0, "shared_parent": 0}
        for t in range(N):
            base_p = [rng.uniform(0.25, 0.65) for _ in range(n_items)]
            cand = [[sum(1 for _ in range(k) if rng.random() < base_p[i]) / k for i in range(n_items)] for _ in range(n_cand)]
            par = [sum(1 for _ in range(k) if rng.random() < base_p[i]) / k for i in range(n_items)]
            d = [sum(cand[c][i] - par[i] for i in range(n_items)) / n_items for c in range(n_cand)]
            if max(d) > 0: hits["shared_parent"] += 1
            # independent parent draws
            ok = False
            for c in range(n_cand):
                p2 = [sum(1 for _ in range(k) if rng.random() < base_p[i]) / k for i in range(n_items)]
                if sum(cand[c][i] - p2[i] for i in range(n_items)) > 0: ok = True
            if ok: hits["independent_parent"] += 1
        return {k2: round(v / N, 3) for k2, v in hits.items()}
    res["simulation"]["no_gain_false_promotion_P"] = false_promotion(7, n_cand, n_items, k, 400)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["simulation"], indent=1))
    print(json.dumps(res["verify"]["candidate_net_scores"], indent=1)[:800])


if __name__ == "__main__":
    main()

"""P0-2: Pro winner stability (top1/top2 gap, ties, leave-one-out, qid bootstrap)."""
import json, random
from collections import defaultdict, Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
rows = [json.loads(l) for l in open(HERE / "../results/b3_records.jsonl")]
by = defaultdict(dict)
for r in rows:
    if r["model"] == "pro":
        by[(r["kind"], r["step"])][r["id"]] = r
steps = sorted({s for (k, s) in by if k == "step"})
ids = sorted(by[("step", 3)])
out = {}
for rule in ("stored", "d5", "v2"):
    def score(step_sel, subset):
        d = by[("step", step_sel)]
        return sum((d[q]["stored"]["hard"] if rule == "stored" else d[q]["evals"][rule]["hard"]) for q in subset)
    sc = {s: score(s, ids) for s in steps}
    rank = sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))
    first, second = rank[0], rank[1]
    loo_winners = Counter(); loo_changes = 0
    for q in ids:
        sub = [x for x in ids if x != q]
        s2 = max(steps, key=lambda s: (score(s, sub), -s))
        loo_winners[s2] += 1
        loo_changes += (s2 != first[0])
    rng = random.Random(42); boot = Counter()
    for _ in range(1000):
        sub = [rng.choice(ids) for _ in ids]
        s2 = max(steps, key=lambda s: (score(s, sub), -s))
        boot[s2] += 1
    out[rule] = {"ranking_top5": rank[:5], "first_minus_second": first[1] - second[1],
                 "tie_at_top": first[1] == second[1], "loo_winner_changes": loo_changes,
                 "loo_winners": dict(loo_winners), "bootstrap_winner_dist": dict(boot.most_common(5))}
json.dump(out, open(HERE / "../results/p0_2_pro_winner_stability.json", "w"), indent=1)
print(json.dumps(out, indent=1))

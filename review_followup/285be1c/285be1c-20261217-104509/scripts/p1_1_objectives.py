"""P1-1b: objective-sensitivity analysis (J_lambda and J_w) over the candidate panels.

J_lambda = gains - lambda * regressions  (vs S0, overall 99 items, gains = rescued, regressions = regressed)
J_w = (1-w) * acc_other + w * acc_function  (weight on the 21 function-contract items; others = the 78)

For each lambda in [1, 1.25, 1.5, 2, 3, 5] report the best candidate (by J_lambda) under each evaluator
protocol (stored/d5/v2) and whether the winner differs from the J_1 winner (= net accuracy).
For J_w, report the breakpoint w* where the winner switches between the best "other" and best "function"
candidate. This is exploratory only; no weight is selected for any claim.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = (HERE / "../../../..").resolve()
EX = set(json.load(open(ROOT / "for_review/progress/stage5_appsplus_20261216/stage5_appsplus_manifest_20261216.json"))["historical_val_excluded_ids"])


def main():
    import json as J
    rows = [J.loads(l) for l in open(HERE / "../results/b3_records.jsonl")]
    from collections import defaultdict
    by = defaultdict(dict)
    for r in rows:
        by[(r["model"], r["kind"], r["step"])][r["id"]] = r
    out = {}
    for model in ("glm-5.2", "pro"):
        base = by[(model, "baseline", 0)]
        panel = []
        steps = sorted({s for (m, k, s) in by if m == model and k == "step"})
        for s in steps:
            d = by[(model, "step", s)]
            rec = {"step": s}
            for rule, get in (("stored", lambda r: r["stored"]["hard"]), ("d5", lambda r: 1 if r["evals"]["d5"]["hard"] == 1 else 0), ("v2", lambda r: 1 if r["evals"]["v2"]["hard"] == 1 else 0)):
                g = sum(1 for q in d if get(base[q]) == 0 and get(d[q]) == 1)
                r = sum(1 for q in d if get(base[q]) == 1 and get(d[q]) == 0)
                fo = sum(get(d[q]) for q in d if q not in EX)
                fn = sum(get(d[q]) for q in d if q in EX)
                rec[rule] = {"gains": g, "regs": r, "acc_other": fo / 78, "acc_func": fn / 21, "net": g - r}
            panel.append(rec)
        res = {}
        for rule in ("stored", "d5", "v2"):
            winners = {}
            for lam in (1, 1.25, 1.5, 2, 3, 5):
                best = max(panel, key=lambda x: x[rule]["gains"] - lam * x[rule]["regs"])
                winners[str(lam)] = {"step": best["step"], "J": round(best[rule]["gains"] - lam * best[rule]["regs"], 2),
                                     "gains": best[rule]["gains"], "regs": best[rule]["regs"]}
            # J_w breakpoint: compare candidate A = best at w=0 (highest acc_other) vs B = best at w=1 (highest acc_func)
            A = max(panel, key=lambda x: x[rule]["acc_other"])
            B = max(panel, key=lambda x: x[rule]["acc_func"])
            def obj(c, w): return (1 - w) * c[rule]["acc_other"] + w * c[rule]["acc_func"]
            switch = None
            if A["step"] != B["step"]:
                for i in range(1, 1000):
                    w = i / 1000
                    if obj(B, w) > obj(A, w):
                        switch = round(w, 3)
                        break
            res[rule] = {"J_lambda_winners": winners, "J_w_endpoints": {"w0_best": {"step": A["step"], "acc_other": round(A[rule]["acc_other"], 4)},
                                                                         "w1_best": {"step": B["step"], "acc_func": round(B[rule]["acc_func"], 4)},
                                                                         "breakpoint_w": switch}}
        out[model] = res
    json.dump(out, open(HERE / "../results/p1_1_objectives.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""B3 leave-one-special-question-out sensitivity of the R2 replay (d5/v2)."""
import json, os
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = (HERE / "../../../..").resolve()
ex = sorted(json.load(open(ROOT / "for_review/progress/stage5_appsplus_20261216/stage5_appsplus_manifest_20261216.json"))["historical_val_excluded_ids"])
rows = [json.loads(l) for l in open(HERE / "../results/b3_records.jsonl")]
by = defaultdict(dict)
for r in rows:
    by[(r["model"], r["kind"], r["step"])][r["id"]] = r
A = ROOT / "for_review/results/crossmodel_appsplus"
out = {}
for model in ("glm-5.2", "pro"):
    hist = json.load(open(A / model / "skillopt_train/history.json"))
    for ev in ("d5", "v2"):
        def replay(drop):
            def sc(kind, step):
                d = by[(model, kind, step)]
                tot = 0; n = 0
                for q, r in d.items():
                    if q in ex:
                        if q == drop: continue
                        v = 1 if r["evals"][ev]["hard"] == 1 else 0
                    else:
                        v = r["stored"]["hard"]
                    tot += v; n += 1
                return tot / n
            cur = sc("baseline", 0); best = cur; bk = "baseline"
            for h in hist:
                s = h["step"]
                if (model, "step", s) not in by: continue
                m = sc("step", s)
                if m > cur + 1e-12:
                    if m > best + 1e-12: best = m; bk = s
                    cur = m
            return bk, cur
        base = replay(None)
        ch = [(q, replay(q)[0]) for q in ex if replay(q)[0] != base[0]]
        out[f"{model}|{ev}"] = {"full_best_step": base[0], "full_final_current": round(base[1], 4), "single_q_drop_changes_best": ch}
print(json.dumps(out, indent=1))

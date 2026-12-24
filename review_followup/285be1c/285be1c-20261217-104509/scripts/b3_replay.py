"""B3: full re-evaluation of the 861 stored selection answers + counterfactual replay.

For every stored selection record (GLM: baseline + 19 step tables; Pro: baseline + 19 step tables;
Pro step 11 reuses step 8 candidate and has no table), evaluate the *stored code* (extracted once,
unchanged) under, all executed in the Stage 5 chroot jail:

  native  : the evaluator that actually produced the stored scores (truncated test_code, stdin
            text = str(list) for fn-call items). Must reproduce the stored hard 1:1 (R0 sanity).
  d5      : for_review production `_evaluate_d5` (fn-call dispatch on literal_eval(stdin[0]) is list).
  contract: route decided by appsplus_contract_oracle.route (question signature + list-literal args);
            fn-call via the D5 driver semantics (per-case subprocess, _d5_values_equal),
            stdin via the native evaluator. (runner_v2_contract_route)
  v2      : appsplus_eval_v2.evaluate_v2 on the truncated test_code (with its multi-shape fallback).

Outputs (in results/):
  b3_records.jsonl   one line per (model, table, id): stored hard, codes hashes, per-evaluator
                     hard/soft/error_type/route after normalization, call-level flags
  b3_summary.json    aggregates + replay trajectories R0/R1/R2 for both models and both evaluators
                     (d5, contract)
"""
import hashlib
import json
import os
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "data/OpenCodeInstruct"))

import b2_fixtures as bf  # noqa: E402
from json2parquet_skillopt import truncate_test_code  # noqa: E402

RES = os.path.join(HERE, "..", "results")


def sha(s):
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()[:16]


def load_tables():
    a = os.path.join(ROOT, "for_review/results/crossmodel_appsplus")
    tabs = []
    for model in ("glm-5.2", "pro"):
        base = os.path.join(a, model, "skillopt_train")
        hist = json.load(open(os.path.join(base, "history.json")))
        tabs.append(("baseline", 0, os.path.join(base, "selection_eval_baseline/results.json"), hist[0]["candidate_hash"] if hist else None))
        for s in range(1, len(hist) + 1):
            p = os.path.join(base, "steps/step_%04d/selection_eval/results.json" % s)
            if os.path.exists(p):
                tabs.append(("step", s, p, hist[s - 1]["candidate_hash"]))
            else:
                # reuse step: no table
                tabs.append(("step_reuse", s, None, hist[s - 1]["candidate_hash"]))
    return tabs


def main():
    ev = bf.load_evaluators()
    tabs = load_tables()
    B = {str(x["id"]): x for x in json.load(open(os.path.join(ROOT, "data/appsplus_seed42_boltonsplit/val/items.json")))}
    TC = {k: truncate_test_code(v["test_code"]) for k, v in B.items()}
    Q = {k: v["question"] for k, v in B.items()}

    out_path = os.path.join(RES, "b3_records.jsonl")
    done = {}
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            done[(r["model"], r["kind"], r["step"], r["id"])] = r

    fout = open(out_path, "a")
    a = os.path.join(ROOT, "for_review/results/crossmodel_appsplus")
    shard = os.environ.get("B3_SHARD")
    nshard = int(os.environ.get("B3_NSHARD", "1"))
    alltabs = [(m, t) for m in ("glm-5.2", "pro") for t in tabs if t[2] and t[2].startswith(os.path.join(a, m) + os.sep)]
    if shard is not None:
        alltabs = [t for i, t in enumerate(alltabs) if i % nshard == int(shard)]
    for model, (kind, step, path, chash) in alltabs:
        if True:
            d = json.load(open(path))
            for x in d:
                key = (model, kind, step, x["id"])
                if key in done:
                    continue
                tc = TC[x["id"]]
                code = x["code"]
                pred = x["response"]
                q = Q[x["id"]]
                rec = {"model": model, "kind": kind, "step": step, "id": x["id"],
                       "cand_hash": chash, "code_sha": sha(code), "resp_sha": sha(pred),
                       "stored": {"hard": x["hard"], "soft": x["soft"], "pass_rate": x["pass_rate"],
                                  "error_type": x["error_type"], "fail_reason_head": (x["fail_reason"] or "")[:80]},
                       "evals": {}}
                for name in ("d5", "runner_oracle", "v2", "native"):
                    try:
                        if name == "native":
                            r = ev["native"](pred, tc)
                        elif name == "d5":
                            r = ev["d5"](pred, tc, q)
                        else:
                            r = ev[name](pred, tc, q)
                    except Exception as e:  # noqa
                        r = {"hard": None, "soft": None, "error_type": "EXC", "fail_reason": repr(e)[:200]}
                    fr = (r.get("fail_reason") or "")
                    rec["evals"][name] = {
                        "hard": r.get("hard"), "soft": r.get("soft"), "pass_rate": r.get("pass_rate"),
                        "error_type": r.get("error_type"), "route": r.get("route"),
                        "reason_head": fr[:200].replace("\n", " "),
                        "entry_missing": ("NameError" in fr and ("Solution" in fr or "name '" in fr)),
                        "has_nameerror": "NameError" in fr,
                    }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
    fout.close()
    print("done")


if __name__ == "__main__":
    main()

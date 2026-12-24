"""B3 analysis: replay the SkillOpt selection gate under different scoring protocols.

Rules replicated from skillopt/evaluation/gate.py:
    cand_score = hard
    accept_new_best if cand > current and cand > best
    accept           if cand > current (and <= best)
    reject           otherwise
(hence an equal-to-best score is NOT accepted: strict new high is required)

Protocols:
  R0 : stored 99-item hard (native stdin evaluator)                          -> must reproduce history
  R0s: R0 restricted to the 78 gate-eligible questions (reduced denominator) -> reviewer check
  R1 : R1 = 99-item under the alternative evaluator (d5 or v2), excluding the 21 -> (same as R0 for 78)
       i.e. "R1" in the task spec: keep the other 78 stored scores, drop the 21, recount -> same acceptorial
  R2 : 78 stored scores + the 21 re-scored under the alternative evaluator (d5 / v2)
  R3 : all 99 re-scored under the alternative evaluator (d5 / v2), i.e. what the run would have seen if
       its evaluator had been the alternative one (approximation; the 78 do not change under d5 since
       they are not fn-call routed; v2 may change a few stdin items -> record which).

For each model, the candidate sequence is history steps 1..20 (same candidate_hash sequence as the stored
history; a step with a reused candidate (pro step 11) has no new evaluation and inherits previous
current/best). For a candidate step, the candidate's score under a protocol enters the gate.

Reports:
  - best candidate hash / step under each protocol
  - first divergence step
  - per-step table: incumbent, delta, tie, accept
  - counts of 21-question hard flips across candidates (distinct ids with any hard=1 or any change)
  - per-item table: for 21 questions: stored hard vs d5/v2 hard by model/table (compact)
"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
RES = os.path.join(HERE, "..", "results")
MAN = os.path.join(ROOT, "for_review/progress/stage5_appsplus_20261216/stage5_appsplus_manifest_20261216.json")
A = os.path.join(ROOT, "for_review/results/crossmodel_appsplus")


def gate_replay(hist, scores_for_step, n_items=99):
    """scores_for_step(s) -> float total (already the chosen protocol). Replays the gate."""
    cur = 0.0
    best = -1.0
    best_step = 0
    cur_step = 0
    rows = []
    for h in hist:
        s = h["step"]
        eS = h.get("timing", {}).get("evaluate_s", None)
        if eS == 0 or s not in scores_for_step:
            # reused candidate: no new evaluation -> reject (as stored)
            rows.append({"step": s, "reused": True, "action": "reject"})
            continue
        sc = scores_for_step[s]
        n = len(sc)
        tot = sum(sc.values()) if isinstance(sc, dict) else sc
        cand_metric = tot / n if isinstance(sc, dict) else sc
        if cand_metric > cur + 1e-12:
            if cand_metric > best + 1e-12:
                action = "accept_new_best"
                cur, best, best_step, cur_step = cand_metric, cand_metric, s, s
            else:
                action = "accept"
                cur, cur_step = cand_metric, s
        else:
            action = "reject"
        rows.append({"step": s, "cand": round(cand_metric, 6), "cur_before": None, "action": action,
                     "is_new_high": action == "accept_new_best", "tie_with_best": abs(cand_metric - best) < 1e-12})
    return rows, best_step


def load():
    rows = [json.loads(l) for l in open(os.path.join(RES, "b3_records.jsonl"))]
    by = defaultdict(dict)  # (model, kind, step) -> id -> rec
    for r in rows:
        by[(r["model"], r["kind"], r["step"])][r["id"]] = r
    return rows, by


def main():
    rows, by = load()
    ex = set(json.load(open(MAN))["historical_val_excluded_ids"])
    out = {"n_records": len(rows), "per_model": {}}
    for model in ("glm-5.2", "pro"):
        hist = json.load(open(os.path.join(A, model, "skillopt_train/history.json")))
        steps = [h["step"] for h in hist]

        def table(kind, step):
            return by[(model, kind, step)]

        detail = {}
        # (label, evaluator, subset_mode)
        # subset_mode: "all99" -> 99 items; "78only" -> drop the 21; "78plus21_alt" -> 78 stored + 21 alt
        configs = [
            ("R0_stored_all99", None, "all99"),
            ("R0_stored_78", None, "78only"),
            ("R2_d5", "d5", "78plus21_alt"),
            ("R2_oracle", "runner_oracle", "78plus21_alt"),
            ("R2_v2", "v2", "78plus21_alt"),
            ("R3_d5_all99", "d5", "all99"),
            ("R3_v2_all99", "v2", "all99"),
        ]
        for label, evname, mode in configs:
            scores = {}
            for s in ([0] + steps):
                d = table("baseline", 0) if s == 0 else table("step", s)
                if not d:
                    continue
                sc = {}
                for qid, r in d.items():
                    if mode == "78only" and qid in ex:
                        continue
                    if evname is None or (mode == "78plus21_alt" and qid not in ex):
                        sc[qid] = r["stored"]["hard"]
                    else:
                        sc[qid] = 1 if r["evals"][evname]["hard"] == 1 else 0
                scores[s] = sc
            base_sc = scores[0]
            n0 = len(base_sc)
            base_tot = sum(base_sc.values())
            cur = best = base_tot / n0
            first_div = None
            traj = []
            for h in hist:
                s = h["step"]
                if s not in scores or s == 0:
                    traj.append({"step": s, "action": "reject", "reused": True})
                    continue
                sc = scores[s]
                tot = sum(sc.values())
                cm = tot / len(sc)
                if cm > cur + 1e-12:
                    if cm > best + 1e-12:
                        act = "accept_new_best"
                        cur = best = cm
                    else:
                        act = "accept"
                        cur = cm
                else:
                    act = "reject"
                if h["action"] != act and first_div is None:
                    first_div = s
                traj.append({"step": s, "cand_total": tot, "cand_metric": round(cm, 5),
                             "stored_action": h["action"], "replayed_action": act,
                             "cand_hash": h["candidate_hash"]})
            detail[label] = {"base_total": base_tot, "n": n0, "first_divergence_vs_stored": first_div,
                             "replayed_accepts": [t["step"] for t in traj if t.get("replayed_action") == "accept_new_best"],
                             "stored_accepts": [h["step"] for h in hist if h["action"] == "accept_new_best"],
                             "trajectory": traj}
        out["per_model"][model] = detail

    # per-item table on the 21
    per_item = {}
    for r in rows:
        if r["id"] in ex:
            k = r["model"]
            d = per_item.setdefault(k, {}).setdefault(r["id"], {"stored": 0, "d5": 0, "v2": 0, "runner_oracle": 0, "n": 0})
            d["n"] += 1
            d["stored"] += r["stored"]["hard"]
            for nm in ("d5", "v2", "runner_oracle"):
                d[nm] += 1 if r["evals"][nm]["hard"] == 1 else 0
    out["special21_pass_counts"] = per_item
    # any case where d5 differs from oracle
    out["d5_vs_oracle_diff"] = sum(1 for r in rows if r["evals"]["d5"]["hard"] != r["evals"]["runner_oracle"]["hard"])
    out["native_vs_stored_diff"] = sum(1 for r in rows if r["evals"]["native"]["hard"] != r["stored"]["hard"])
    # 78-question: v2 vs stored differences
    out["v2_changes_on_78"] = sum(1 for r in rows if r["id"] not in ex and r["evals"]["v2"]["hard"] != r["stored"]["hard"])
    for ev in ("stored", "d5", "v2"):
        hit_ids = set()
        for r in rows:
            if r["id"] in ex:
                h = r["stored"]["hard"] if ev == "stored" else (1 if r["evals"][ev]["hard"] == 1 else 0)
                if h:
                    hit_ids.add((r["model"], r["id"]))
        out.setdefault("distinct_special_pass", {})[ev] = sorted([f"{m}:{q}" for m, q in hit_ids])
    tabs = defaultdict(lambda: {"d5": 0, "v2": 0, "stored": 0, "n": 0})
    for r in rows:
        if r["id"] in ex:
            t = tabs[(r["model"], r["kind"], r["step"])]
            t["n"] += 1
            t["stored"] += r["stored"]["hard"]
            t["d5"] += 1 if r["evals"]["d5"]["hard"] == 1 else 0
            t["v2"] += 1 if r["evals"]["v2"]["hard"] == 1 else 0
    out["special21_by_table"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in tabs.items()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

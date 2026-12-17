"""P0-1: reconcile B3 counts & D5-vs-v2 disagreement taxonomy (reads b3_records.jsonl + stored tables).

Outputs:
  results/p0_1_counts.json     distinct qid / (model,qid) / (model,step,qid) / records / test-case counts
  results/p0_1_d5_v2_2x2.json  2x2 table + attribution classes per discordant item
"""
import json, re, sys, os
from collections import defaultdict, Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = (HERE / "../../../..").resolve()
sys.path.insert(0, str(ROOT / "data/OpenCodeInstruct"))
from json2parquet_skillopt import truncate_test_code  # noqa

MAN = json.load(open(ROOT / "for_review/progress/stage5_appsplus_20261216/stage5_appsplus_manifest_20261216.json"))
EX_ALL = set(MAN["historical_val_excluded_ids"])
ITEMS = {str(x["id"]): x for x in json.load(open(ROOT / "data/appsplus_seed42_boltonsplit/val/items.json"))}


def main():
    rows = [json.loads(l) for l in open(HERE / "../results/b3_records.jsonl")]
    sp = [r for r in rows if r["id"] in EX_ALL]
    counts = {
        "total_records": len(rows),
        "special_21": {
            "unique_qid": len(set(r["id"] for r in sp)),
            "unique_model_qid": len(set((r["model"], r["id"]) for r in sp)),
            "unique_model_step_qid": len(set((r["model"], r["kind"], r["step"], r["id"]) for r in sp)),
            "answer_records": len(sp),
            "test_cases_used": sum(min(len(json.loads(ITEMS[r["id"]]["test_code"])["stdin"]),
                                       len(json.loads(ITEMS[r["id"]]["test_code"])["stdout"])) for r in sp),
            "by_model_records": dict(Counter(r["model"] for r in sp)),
            "by_model_steps": {m: len(set((r["kind"], r["step"]) for r in sp if r["model"] == m)) for m in ("glm-5.2", "pro")},
        },
        "pass_counts": {},
    }
    for ev, label in (("stored", "native(stored)"), ("d5", "d5"), ("v2", "v2")):
        d = {}
        for m in ("glm-5.2", "pro", "total"):
            sub = sp if m == "total" else [r for r in sp if r["model"] == m]
            if ev == "stored":
                val = lambda r: r["stored"]["hard"]
            else:
                val = lambda r: 1 if r["evals"][ev]["hard"] == 1 else 0
            d[m] = {"pass_records": sum(val(r) for r in sub),
                    "pass_denominator": len(sub),
                    "distinct_qid_pass": len(set(r["id"] for r in sub if val(r)))}
        counts["pass_counts"][label] = d
    # 2x2 d5 vs v2 over the 861
    ct = Counter((r["evals"]["d5"]["hard"], r["evals"]["v2"]["hard"]) for r in sp)
    two = {"cells": {f"d5={k[0]},v2={k[1]}": v for k, v in ct.items()}}
    disc = [r for r in sp if r["evals"]["d5"]["hard"] != r["evals"]["v2"]["hard"]]
    reasons = Counter()
    for r in disc:
        rh = (r["evals"]["d5"].get("reason_head") or "")
        if "no parseable output" in rh:
            reasons["multi_case_json_lines: D5 json.loads(whole output) fails on >1 JSON line; v2 parses last line"] += 1
        else:
            reasons["other: " + rh[:60]] += 1
    two["discordant_n"] = len(disc)
    two["discordant_reasons"] = dict(reasons)
    two["discordant_by_qid"] = dict(Counter(r["id"] for r in disc))
    two["discordant_by_multicase"] = dict(Counter(len(json.loads(ITEMS[r["id"]]["test_code"])["stdin"]) for r in disc))
    # also: on all 21 (not just discordant), reason for "both fail" ids and whether multi-case
    both_fail = [r for r in sp if r["evals"]["d5"]["hard"] == 0 and r["evals"]["v2"]["hard"] == 0]
    two["both_fail_by_qid"] = dict(Counter(r["id"] for r in both_fail))
    two["both_fail_reason_types"] = dict(Counter((r["evals"]["v2"].get("error_type")) for r in both_fail))
    # single-factor check: lenient D5 (only fix B) on a deterministic sample of discordant rows
    json.dump(counts, open(HERE / "../results/p0_1_counts.json", "w"), indent=1)
    json.dump(two, open(HERE / "../results/p0_1_d5_v2_2x2.json", "w"), indent=1)
    print(json.dumps(counts, indent=1))
    print(json.dumps(two, indent=1)[:2000])


if __name__ == "__main__":
    main()

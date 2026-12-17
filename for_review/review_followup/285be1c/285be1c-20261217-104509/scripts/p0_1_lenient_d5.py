"""P0-1 single-factor check: patch ONLY the D5 multi-line JSON parsing (read parser of v2: last JSON line)
on a deterministic sample (seed 0, n=24) of the 137 discordant answers; everything else identical to D5.
Run in the Stage 5 jail. Output: results/p0_1_lenient_d5_sample.json
"""
import json, sys, random, ast
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = (HERE / "../../../..").resolve()
sys.path.insert(0, str(ROOT / "data/OpenCodeInstruct"))
sys.path.insert(0, str(HERE))
from json2parquet_skillopt import truncate_test_code
import isolated_eval as ie
import b2_fixtures as bf

prod = bf._load("prod_tf_appsplus", str(ROOT / "for_review/code/appsplus/tf_skill_optimizer_appsplus.py"))
EX_ALL = set(json.load(open(ROOT / "for_review/progress/stage5_appsplus_20261216/stage5_appsplus_manifest_20261216.json"))["historical_val_excluded_ids"])
ITEMS = {str(x["id"]): x for x in json.load(open(ROOT / "data/appsplus_seed42_boltonsplit/val/items.json"))}
A = ROOT / "for_review/results/crossmodel_appsplus"


def d5_lenient(code, tc, question):
    try:
        obj = json.loads(tc)
    except Exception:
        return 0
    is_class, fn_name, _ = prod._d5_extract_sig(question)
    if fn_name is None:
        return 0
    stdins = obj.get("stdin") or []; stdouts = obj.get("stdout") or []
    n = min(len(stdins), len(stdouts)); pairs = []
    for i in range(n):
        try:
            raw_args = ast.literal_eval(stdins[i]); args = [prod._d5_coerce_arg(a) for a in raw_args]
            raw_out = ast.literal_eval(stdouts[i])
            expected = prod._d5_coerce_arg(raw_out[0]) if isinstance(raw_out, list) and len(raw_out) == 1 else prod._d5_coerce_arg(raw_out)
        except Exception:
            return 0
        pairs.append((args, expected))
    files = {"sol.py": "from typing import List, Dict, Set, Tuple, Optional\nimport heapq\nfrom collections import deque, defaultdict, Counter\n\n" + code + "\n"}
    for args, expected in pairs:
        call = prod._d5_build_call(is_class, fn_name, args)
        drv = prod._D5_FN_HARNESS_PRE + "from sol import *\n" + call + "\nexp = " + repr(expected) + "\nok = _d5_values_equal(_d5_normalize_strict(got), _d5_normalize_strict(exp))\nprint(_J.dumps({'ok': bool(ok)}))\n"
        r = ie.run_fncall_case(files, "drv.py", drv, timeout=6.0)
        if not r.get("ok") or r.get("returncode", 1) != 0:
            return 0
        last = None
        for line in r["stdout"].strip().splitlines():
            try:
                j = json.loads(line)
                if "ok" in j: last = j
            except Exception:
                pass
        if not (last and last.get("ok")):
            return 0
    return 1


def main():
    rows = [json.loads(l) for l in open(HERE / "../results/b3_records.jsonl")]
    disc = [r for r in rows if r["id"] in EX_ALL and r["evals"]["d5"]["hard"] == 0 and r["evals"]["v2"]["hard"] == 1]
    random.seed(0)
    sample = random.sample(disc, 24)
    out = {"n_discordant": len(disc), "n_sample": len(sample), "results": []}
    for r in sample:
        q = r["id"]
        tc = truncate_test_code(ITEMS[q]["test_code"])
        p = (A / r["model"] / "skillopt_train" / "selection_eval_baseline/results.json") if r["kind"] == "baseline" else \
            (A / r["model"] / "skillopt_train" / f"steps/step_{r['step']:04d}/selection_eval/results.json")
        d = {x["id"]: x for x in json.load(open(p))}
        got = d5_lenient(d[q]["code"], tc, d[q]["question"])
        out["results"].append({"model": r["model"], "kind": r["kind"], "step": r["step"], "id": q, "v2": 1, "lenient_d5": got})
    out["lenient_pass"] = sum(x["lenient_d5"] for x in out["results"])
    json.dump(out, open(HERE / "../results/p0_1_lenient_d5_sample.json", "w"), indent=1)
    print(out["lenient_pass"], "/", len(sample))


if __name__ == "__main__":
    main()

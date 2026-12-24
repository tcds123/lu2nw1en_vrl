"""P1-1: unified per-candidate capability table (GLM + Pro), using b3_records + skill artifacts.

Outputs results/p1_1_candidates.json and derived plots (text/markdown tables) in results/p1_1_trajectory.md.
"""
import json, hashlib, re, os
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = (HERE / "../../../..").resolve()
A = ROOT / "for_review/results/crossmodel_appsplus"
MAN = json.load(open(ROOT / "for_review/progress/stage5_appsplus_20261216/stage5_appsplus_manifest_20261216.json"))
EX = set(MAN["historical_val_excluded_ids"])
ITEMS = {str(x["id"]): x for x in json.load(open(ROOT / "data/appsplus_seed42_boltonsplit/val/items.json"))}


def sig_of(question):
    m = re.search(r"^class\s+Solution\b.*?\n\s+def\s+(\w+)\s*\(self", question, re.S)
    if m: return ("cls", m.group(1))
    m = re.search(r"^\s*def\s+(\w+)\s*\(", question, re.M)
    if m: return ("def", m.group(1))
    return (None, None)


def main():
    rows = [json.loads(l) for l in open(HERE / "../results/b3_records.jsonl")]
    by = defaultdict(dict)
    for r in rows:
        by[(r["model"], r["kind"], r["step"])][r["id"]] = r

    # code declarations: load stored code per (model,kind,step) to check entry presence
    code_cache = {}
    for model in ("glm-5.2", "pro"):
        base = A / model / "skillopt_train"
        hist = json.load(open(base / "history.json"))
        steps = {("baseline", 0): base / "selection_eval_baseline/results.json"}
        for s in range(1, 21):
            p = base / f"steps/step_{s:04d}/selection_eval/results.json"
            if p.exists():
                steps[("step", s)] = p
        for key, p in steps.items():
            code_cache[(model,) + key] = {x["id"]: x for x in json.load(open(p))}

    out = {"glm-5.2": [], "pro": []}
    for model in ("glm-5.2", "pro"):
        hist = json.load(open(A / model / "skillopt_train/history.json"))
        # parent map: candidate at step s is generated from current skill at start of step s = best_origin of step s-1
        best_step = 0
        prev_best = 0
        for h in hist:
            s = h["step"]
            key = ("step", s) if ("step", s) in by[(model, "step", s)] or (model, "step", s) in by else None
            kind = "step" if (model, "step", s) in by else None
            if kind is None: continue
            if (model, kind, s) not in code_cache: continue  # e.g. pro step 11 reused candidate: no table
            d = by[(model, kind, s)]
            base_d = by[(model, "baseline", 0)]
            rec = {"step": s, "cand_hash": h["candidate_hash"], "action": h["action"],
                   "accepted": h["action"] == "accept_new_best",
                   "selection_hard": round(h["selection_hard"], 4),
                   "parent_step": prev_best,
                   "hard_stored": sum(d[q]["stored"]["hard"] for q in d),
                   "hard_d5": sum(1 for q in d if d[q]["evals"]["d5"]["hard"] == 1),
                   "hard_v2": sum(1 for q in d if d[q]["evals"]["v2"]["hard"] == 1),
                   "special_d5": sum(1 for q in d if q in EX and d[q]["evals"]["d5"]["hard"] == 1),
                   "special_v2": sum(1 for q in d if q in EX and d[q]["evals"]["v2"]["hard"] == 1),
                   "other78_stored": sum(d[q]["stored"]["hard"] for q in d if q not in EX),
                   "other78_d5": sum(1 for q in d if q not in EX and d[q]["evals"]["d5"]["hard"] == 1),
                   "other78_v2": sum(1 for q in d if q not in EX and d[q]["evals"]["v2"]["hard"] == 1),
                   }
            # class / signature presence over special21 (textual declaration)
            codes = code_cache[(model, kind, s)]
            cls_decl = 0; sig_decl = 0
            sp_ids = [q for q in codes if q in EX]
            for q in sp_ids:
                c = codes[q].get("code") or ""
                kind_, name = sig_of(ITEMS[q]["question"])
                if re.search(r"(?m)^\s*class\s+Solution\b", c):
                    cls_decl += 1
                if kind_ == "cls" and re.search(r"(?m)^\s*def\s+" + re.escape(name) + r"\s*\(", c):
                    sig_decl += 1
                if kind_ == "def" and re.search(r"(?m)^\s*def\s+" + re.escape(name) + r"\s*\(", c):
                    sig_decl += 1
            rec["special21_class_decl"] = cls_decl
            rec["special21_signature_decl"] = sig_decl
            # rescue/regress vs S0 baseline under stored / d5 / v2
            for rule, get in (("stored", lambda r: r["stored"]["hard"]),
                              ("d5", lambda r: 1 if r["evals"]["d5"]["hard"] == 1 else 0),
                              ("v2", lambda r: 1 if r["evals"]["v2"]["hard"] == 1 else 0)):
                res = reg = 0
                for q in d:
                    a = get(base_d[q]); b = get(d[q])
                    if a == 0 and b == 1: res += 1
                    elif a == 1 and b == 0: reg += 1
                rec[f"rescue_{rule}"] = res
                rec[f"regress_{rule}"] = reg
            out[model].append(rec)
            if h["action"] == "accept_new_best":
                prev_best = s
    # ranks per rule
    for model in out:
        for rule in ("stored", "d5", "v2"):
            order = sorted(out[model], key=lambda x: -x["hard_" + rule])
            for i, c in enumerate(order):
                c["rank_" + rule] = i + 1
    json.dump(out, open(HERE / "../results/p1_1_candidates.json", "w"), indent=1)
    # markdown summary table
    lines = ["# P1-1 candidate capability table\n"]
    for model in out:
        lines.append(f"\n## {model}\n")
        lines.append("| step | hash | accepted | hard_s | hard_d5 | hard_v2 | sp21_d5 | sp21_v2 | class_decl/21 | sig_decl/21 | rescue_d5 | regress_d5 | recall_vs_parent |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in out[model]:
            lines.append(f"| {c['step']} | {c['cand_hash'][:10]} | {c['accepted']} | {c['hard_stored']} | {c['hard_d5']} | {c['hard_v2']} | {c['special_d5']} | {c['special_v2']} | {c['special21_class_decl']} | {c['special21_signature_decl']} | {c['rescue_d5']} | {c['regress_d5']} | {c['parent_step']} |")
    open(HERE / "../results/p1_1_candidates.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Collect semantic evidence from afb16d8 or assert the repair contract on another checkout."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import traceback

from fixture import AX_A, AX_B, FROZEN, S0, load_repo, run_l2, run_tree, tag

BASELINE = "afb16d83bd54745f772e4403147b937ce6d670dc"
A54, A55, A56, A60, A64, A68 = [tag(a=f"A{v}") for v in (54, 55, 56, 60, 64, 68)]
B55, B60, B64 = [tag(b=f"B{v}") for v in (55, 60, 64)]
AB = tag(a="A60", b="B55")
COMBO = tag(a="A64", b="B60")
INHERITED_WEAKER = tag(a="A68", b="B64")
START_MODULE, NEW_MODULE = tag(m="M"), tag(a="A64", m="M")


@dataclass(frozen=True)
class Case:
    name: str
    reproduce: object
    baseline: dict
    repaired: dict


def refs(result, candidate):
    return sorted({r["reference"] for r in result["calls"]
                   if r["entry"] == "paired" and r["candidate"] == candidate})


def promoted(result, operator="facet_edit"):
    return result["promotions"].get(operator, 0)


def consecutive(env):
    raw = run_tree(env, "e", {S0: 50, A60: 60, A64: 64}, [[["A60"]], [["A64"]]])
    return {"winner": raw["winner"], "commits": promoted(raw), "second_refs": refs(raw, A64)}, raw


def cross_facet(env, variant):
    raw = run_tree(env, variant, {S0: 50, A55: 55, B60: 60, A64: 64},
                   [[["A55"], ["B60"]], [["A64"], [None]]], axes=(AX_A, AX_B))
    return {"winner": raw["winner"], "a_leaf": raw["leaves"][AX_A], "new_refs": refs(raw, A64)}, raw


def inherit(env, variant):
    raw = run_tree(env, variant, {S0: 50, A60: 60, AB: 72},
                   [[["A60"], ["B55"]]], axes=(AX_A, AX_B), global_inherit=True)
    return {"winner": raw["winner"], "b_leaf": raw["leaves"][AX_B], "child_refs": refs(raw, AB)}, raw


def inherit_leaf_only(env, variant):
    raw = run_tree(env, variant, {S0: 50, A68: 68, INHERITED_WEAKER: 64},
                   [[["A68"], ["B64"]]], axes=(AX_A, AX_B), global_inherit=True)
    return {"winner": raw["winner"], "b_leaf": raw["leaves"][AX_B],
            "child_refs": refs(raw, INHERITED_WEAKER)}, raw


def two_candidates(env, variant, reverse):
    candidates = ["A56", "A54"] if reverse else ["A54", "A56"]
    raw = run_tree(env, variant, {S0: 50, A54: 54, A56: 56}, [[candidates]], width=2)
    evaluated = sorted({r["candidate"] for r in raw["calls"] if r["entry"] == "paired"})
    return {"winner": raw["winner"], "commits": promoted(raw), "evaluated": evaluated}, raw


def warm_start(env, variant):
    raw = run_tree(env, variant, {S0: 50, A68: 68, A64: 64}, [[["A64"]]],
                   start=A68, paired_rescore=False)
    return {"winner": raw["winner"], "leaf": raw["leaves"][AX_A], "commits": promoted(raw)}, raw


def noop(env, variant, target):
    # When L==C the existing S0 text should be measured against G, even though this fixture loses.
    # When G==C only the leaf comparison is legitimate and should update the weaker B branch.
    raw = run_tree(env, variant, {S0: 50, A60: 60}, [[["A60"], [None]]],
                   axes=(AX_A, AX_B), global_inherit=(target == "global"))
    candidate = S0 if target == "leaf" else A60
    wanted_ref = A60 if target == "leaf" else S0
    # For G==C, the first axis already scores A60 vs S0, so assert using the second leaf's state.
    comparisons = [r for r in raw["calls"]
                   if r["entry"] == "paired" and r["candidate"] == candidate and r["reference"] == wanted_ref]
    if target == "leaf":
        other = bool(comparisons)
    else:
        other = raw["leaves"][AX_B] == A60
    self_compared = any(r["entry"] == "paired" and r["candidate"] == candidate
                        and r["reference"] == candidate for r in raw["calls"])
    return {"winner": raw["winner"], "b_leaf": raw["leaves"][AX_B],
            "other_route": other, "self_compared": self_compared, "commits": promoted(raw)}, raw


def prune(env):
    # Real failure classification, real Expand adds the fifth module in round 1. In round 3
    # the real inherit path carries it into A64+M (68%). Its deletion produces A64 (64%).
    raw = run_tree(env, "e", {S0: 50, START_MODULE: 60, NEW_MODULE: 68, A64: 64},
                   [[[None]], [[None]], [["A64"]]], diagnostic=4, global_inherit=True,
                   dynamic_registry=True, merge_prune=True, expand=True, expansions=("M", None),
                   paired_rescore=False)
    # Keeping the new module makes the optional last Expand refusal unnecessary.
    actual_refs = sorted({r["reference"] for r in raw["calls"]
                          if r["candidate"] == A64 and (
                              r["entry"] == "operator_report"
                              or (r["entry"] == "paired" and "prune" in r["stage"])
                          )})
    return {"winner": raw["winner"], "first": raw["rounds"][0],
            "prune_commits": promoted(raw, "merge_prune"), "prune_refs": actual_refs}, raw


def mismatch(env):
    module = env["classic"]
    qids = [f"q{i}" for i in range(100)]
    diffs = dict.fromkeys(qids, [0.2])
    wrong = module.build_report("C", "P", "WRONG", "L", "G",
                                module.PROTO_PAIRED, module.SCORE_PAIRED, qids, diffs, .7, .5)
    good = module.build_report("C", "P", "G", "L", "G",
                               module.PROTO_PAIRED, module.SCORE_PAIRED, qids, diffs, .7, .5)
    return {
        "wrong_accepted": bool(module._op_commit(wrong)),
        "valid_accepted": bool(module._op_commit(good)),
    }, {"wrong_report": wrong, "valid_report": good, "entry": "skill_evolver_math._op_commit"}


def coverage(env, variant, mode):
    if mode == "half":
        scores = {S0: 20, A60: 45}
        errors = lambda skill, stage, idx: 3 if idx >= 50 else 0
    else:
        scores = {S0: 100, A60: 100}
        errors = lambda skill, stage, idx: int(skill == S0)
    raw = run_tree(env, variant, scores, [[["A60"]]], k=3, errors=errors)
    return {"winner": raw["winner"], "commits": promoted(raw)}, raw


def partial_winner(env):
    raw = run_tree(env, "classic", {S0: 0, A54: 40, A60: 30}, [[["A54", "A60"]]], width=2,
                   errors=lambda skill, stage, idx: int(skill == A60 and idx >= 50))
    return {"winner": raw["winner"], "commits": promoted(raw)}, raw


def crossover_mp(env, prescreen):
    # Only the old preliminary S0-cache sample supplies no improvement. The independently
    # declared paired model returns are 74 vs 64. Production still aggregates both arms.
    overrides = {("evolver_crossover_mp_val", COMBO): frozenset(range(50))} if prescreen else {}
    raw = run_tree(env, "classic", {S0: 50, A64: 64, B60: 60, COMBO: 74},
                   [[["A64"], ["B60"]], [[None], [None]]], axes=(AX_A, AX_B),
                   crossover=True, xo_multiparent=2, overrides=overrides)
    return {"winner": raw["winner"], "compared_to_G": A64 in refs(raw, COMBO),
            "commits": promoted(raw, "crossover")}, raw


def admission(env):
    raw = run_tree(env, "classic", {S0: 50, A54: 54, A60: 60}, [[["A54", "A60"]]], width=2,
                   pool_filter=True)
    observed = {r["candidate"]: r["delta"] for r in raw["calls"] if r["entry"] == "admission"}
    return {"deltas": observed}, raw


def donor(env):
    module = env["classic"]
    old = module._ArchiveNode("old-text", {AX_A: "historical changed text"}, AX_A, val_ci=.9)
    one = module._ArchiveNode("ref-one", {AX_A: "first changed strategy checks iff"}, AX_A, val_ci=.05,
                              evidence={"ref": "L1", "proto": "paired", "kind": "paired_delta",
                                        "ci": .9, "delta": .2})
    two = module._ArchiveNode("ref-two", {AX_A: "second changed strategy checks iff"}, AX_A, val_ci=.15,
                              evidence={"ref": "L2", "proto": "interactive", "kind": "interactive_abs_pass_delta",
                                        "ci": .01, "delta": .03})

    def selected():
        nodes = module.select_section_donors([one, two], {AX_A: "initial"}, FROZEN, topk=1)
        return [n.skill for n in nodes.get(AX_A, [])]

    def directed():
        counts = {module.FAILURE_FOCI[0]: 5}
        return [nd.skill for _, nd in module.select_donors_directed(
            [one, two], {AX_A: "initial"}, FROZEN, counts, topk=1)]
 
    before, directed_before = selected(), directed()
    one.val_ci, two.val_ci = two.val_ci, one.val_ci
    after, directed_after = selected(), directed()
    samples = {module.sample_mutation_parent([old, one], AX_A, one, seed=0, t=i, eps=0).skill
               for i in range(128)}
    return {"rank_independent_of_legacy_ci": before == after, "has_ranked_donor": bool(before and after),
            "directed_independent_of_legacy_ci": directed_before == directed_after,
            "has_directed_donor": bool(directed_before and directed_after),
            "historical_text_reachable": old.skill in samples}, {
        "rank_before": before, "rank_after": after, "sampled_texts": sorted(samples),
        "directed_before": directed_before, "directed_after": directed_after,
        "n_seeds": 128, "entry": "select_section_donors and sample_mutation_parent",
    }


def terminal(env, variant, mode):
    if mode == "partial":
        scores = {S0: 106, A60: 106}
        errors = lambda skill, stage, idx: int(skill == S0)
    else:
        scores = {S0: 0, A60: 106}
        errors = lambda skill, stage, idx: 3 if idx >= mode else 0
    raw = run_l2(env, variant, scores, A60, errors)
    return {"verdict": raw["L2"]["verdict"]}, raw


def cases():
    both = ("classic", "e")
    yield Case("e-paired-continuation", consecutive, {"winner": A60, "commits": 1, "second_refs": [A60]},
               {"winner": A64, "commits": 2, "second_refs": [A60]})
    for variant in both:
        cross_ok = {"winner": A64, "a_leaf": A64, "new_refs": sorted([A55, B60])}
        yield Case(f"{variant}-noninherit-global", lambda env, v=variant: cross_facet(env, v),
                   cross_ok if variant == "classic" else {"winner": B60, "a_leaf": A64, "new_refs": [A55]}, cross_ok)
        inherit_ok = {"winner": AB, "b_leaf": AB, "child_refs": sorted([S0, A60])}
        yield Case(f"{variant}-inherit-reference", lambda env, v=variant: inherit(env, v),
                   inherit_ok if variant == "classic" else {"winner": AB, "b_leaf": AB, "child_refs": [A60]}, inherit_ok)
        leaf_only = {"winner": A68, "b_leaf": INHERITED_WEAKER, "child_refs": sorted([S0, A68])}
        yield Case(f"{variant}-inherit-leaf-only", lambda env, v=variant: inherit_leaf_only(env, v),
                   leaf_only if variant == "classic" else {"winner": A68, "b_leaf": S0, "child_refs": [A68]}, leaf_only)
        for reverse in (False, True):
            final = {"winner": A56, "commits": 1, "evaluated": sorted([A54, A56])}
            yield Case(f"{variant}-batch-{'reverse' if reverse else 'forward'}",
                       lambda env, v=variant, r=reverse: two_candidates(env, v, r),
                       final if variant == "classic" or reverse else {**final, "commits": 2}, final)
        yield Case(f"{variant}-nonpaired-warm-start", lambda env, v=variant: warm_start(env, v),
                   {"winner": A64, "leaf": A64, "commits": 1}, {"winner": A68, "leaf": A68, "commits": 0})
        for target in ("leaf", "global"):
            current = {"winner": A60, "b_leaf": S0, "other_route": False, "self_compared": False, "commits": 1}
            yield Case(f"{variant}-noop-{target}", lambda env, v=variant, q=target: noop(env, v, q), current,
                       {**current, "b_leaf": S0 if target == "leaf" else A60, "other_route": True})
        for mode in ("half", "partial"):
            yield Case(f"{variant}-l1-{mode}", lambda env, v=variant, m=mode: coverage(env, v, m),
                       {"winner": A60, "commits": 1}, {"winner": S0, "commits": 0})
    yield Case("e-prune-current-g", prune,
               {"winner": A64, "first": START_MODULE, "prune_commits": 1, "prune_refs": [START_MODULE]},
               {"winner": NEW_MODULE, "first": START_MODULE, "prune_commits": 0, "prune_refs": [NEW_MODULE]})
    yield Case("commit-reference-mismatch", mismatch, {"wrong_accepted": True, "valid_accepted": True},
               {"wrong_accepted": False, "valid_accepted": True})
    yield Case("classic-incomplete-batch-winner", partial_winner,
               {"winner": A60, "commits": 1}, {"winner": A54, "commits": 1})
    yield Case("classic-mp-direct-control", lambda env: crossover_mp(env, False),
               {"winner": COMBO, "compared_to_G": True, "commits": 1},
               {"winner": COMBO, "compared_to_G": True, "commits": 1})
    yield Case("classic-mp-prescreen", lambda env: crossover_mp(env, True),
               {"winner": A64, "compared_to_G": False, "commits": 0},
               {"winner": COMBO, "compared_to_G": True, "commits": 1})
    yield Case("classic-admission-candidate-evidence", admission,
               {"deltas": {A54: .10, A60: .10}}, {"deltas": {A54: .04, A60: .10}})
    yield Case("classic-donor-and-parent", donor,
               {"rank_independent_of_legacy_ci": False, "has_ranked_donor": True,
                "directed_independent_of_legacy_ci": False, "has_directed_donor": True, "historical_text_reachable": False},
               {"rank_independent_of_legacy_ci": True, "has_ranked_donor": True,
                "directed_independent_of_legacy_ci": True, "has_directed_donor": True, "historical_text_reachable": True})
    for target in ("l2", "skillopt"):
        for sample in (1, 53, "partial", 106):
            yield Case(f"{target}-coverage-{sample}", lambda env, t=target, s=sample: terminal(env, t, s),
                       {"verdict": "incomplete" if sample == 1 else "strong"},
                       {"verdict": "strong" if sample == 106 else "incomplete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Path to the isolated Evolver worktree.")
    parser.add_argument("--mode", choices=("baseline", "repair"), default="repair")
    parser.add_argument("--case", action="append", help="Run an exact case name. Repeat to select several.")
    parser.add_argument("--json", type=Path, help="Write observations and raw trace summaries to this path.")
    args = parser.parse_args()
    repo = args.repo.resolve()
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if args.mode == "baseline" and sha != BASELINE:
        parser.error(f"Baseline mode requires {BASELINE}, got {sha}.")
    selected = [case for case in cases() if not args.case or case.name in args.case]
    if args.case and {case.name for case in selected} != set(args.case):
        parser.error("An unknown --case was supplied.")
    env = load_repo(repo)
    rows = []
    for case in selected:
        expected = case.baseline if args.mode == "baseline" else case.repaired
        row = {"case": case.name, "baseline_expected": case.baseline, "repair_expected": case.repaired}
        try:
            actual, evidence = case.reproduce(env)
            row.update(actual=actual, evidence=evidence, ok=actual == expected)
            if row["ok"]:
                status = "REPRODUCED" if args.mode == "baseline" and case.baseline != case.repaired else "PASS"
                print(f"{status} {case.name}", flush=True)
            else:
                print(f"FAIL {case.name}\n  expected {expected}\n  observed {actual}", flush=True)
        except BaseException as error:
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            row.update(ok=False, fixture_error=traceback.format_exc())
            print(f"ERROR {case.name}: {error}", flush=True)
        rows.append(row)
    failed = sum(not row["ok"] for row in rows)
    if args.json:
        args.json.write_text(json.dumps({"sha": sha, "mode": args.mode, "cases": rows},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{sha[:8]} {args.mode}: {len(rows)-failed}/{len(rows)} matched, {failed} failed")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())

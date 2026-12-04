#!/usr/bin/env python3
"""Zero-API deterministic verification script for Gemini independent review (2026-12-03)."""
import ast
import glob
import hashlib
import json
import math
import os
import random
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def load_json(rel_path):
    with open(os.path.join(ROOT, rel_path), encoding="utf-8") as f:
        return json.load(f)


def mcnemar_exact_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # exact binomial tail sum_{i=0..k} C(n, i) / 2^n * 2
    log2_n = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_pmf = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n
        tail += math.exp(log_pmf)
    return min(1.0, 2.0 * tail)


def bootstrap_ci_95(vals, n_boot=1000, seed=42):
    if len(vals) < 2:
        v = vals[0] if vals else 0.0
        return v, v
    rng = random.Random(seed)
    n = len(vals)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def audit_point1():
    paired = load_json("outputs/rq3_pro_arm1_analysis/rq3c_paired_report.json")
    miss = load_json("outputs/rq3_pro_arm1_analysis/rq3c_missing_sensitivity.json")
    arm1_comb = load_json("outputs/rq3_pro_arm1_analysis/arm1_test_combined.json")
    arm1_meta = load_json("outputs/rq3_pro_arm1_analysis/arm1_test_combined_meta.json")
    arm1_sum = load_json("outputs/rq3_pro_arm1_analysis/arm1_test_summary.json")
    test_s0_sum = load_json("outputs/rq3_pro_arm1_analysis/test_s0_summary.json")
    val_cache = load_json("outputs/rq3_pro_arm1_analysis/val_s0_cache.json")
    train_cache = load_json("outputs/rq3_pro_arm1_analysis/train_s0_cache.json")
    tf_log = load_json("outputs/rq3_pro_arm1_analysis/tf_run_log.json")
    val_split = load_json("data/appsplus_seed42/val/items.json")
    test_split = load_json("data/appsplus_seed42/test/items.json")
    train_split = load_json("data/appsplus_seed42/train/items.json")

    # 1. Paired 2676 check
    bp = paired["mcnemar_arm1_vs_s0"]["both_pass"]
    bf = paired["mcnemar_arm1_vs_s0"]["both_fail"]
    resc = paired["mcnemar_arm1_vs_s0"]["rescue_s0fail_arm1pass"]
    regr = paired["mcnemar_arm1_vs_s0"]["regress_s0pass_arm1fail"]
    n_com = bp + bf + resc + regr
    s0_common_rate = (bp + regr) / n_com
    arm1_common_rate = (bp + resc) / n_com
    net_rate = (resc - regr) / n_com
    p_mcn = mcnemar_exact_two_sided(resc, regr)

    # Verify arm1_test_combined consistency on rescue/regress/s0_missing
    ids_s0_miss = miss["missing"]["ids_s0_missing"]
    ids_arm1_miss = miss["missing"]["ids_arm1_missing"]
    ids_both_miss = miss["missing"]["ids_both_missing"]
    s0_only_arm1_pass = sum(int(arm1_comb[qid]["hard"]) for qid in ids_s0_miss)
    s0_only_arm1_fail = len(ids_s0_miss) - s0_only_arm1_pass
    arm_only_s0_pass = miss["sensitivity"]["tightened_known_side_bounds"]["detail"]["arm_only_s0_pass"]
    arm_only_s0_fail = len(ids_arm1_miss) - arm_only_s0_pass

    # Sharp Manski bounds over N=2765
    n_split = len(test_split)
    net_obs = resc - regr  # -19
    sharp_lo_n = net_obs - arm_only_s0_pass - s0_only_arm1_fail - len(ids_both_miss)
    sharp_hi_n = net_obs + arm_only_s0_fail + s0_only_arm1_pass + len(ids_both_miss)

    # 2. Val100 sentinel & D5 wipeout exact reconstruction
    vc_items = list(val_cache.values()) if isinstance(val_cache, dict) else val_cache
    vc_by_id = {str(r["id"]): r for r in vc_items}
    vmeta = {str(it["id"]): it for it in val_split}

    def is_fncall_trunc(tc):
        if isinstance(tc, str):
            tc = json.loads(tc)
        si = tc.get("stdin", [])
        if not si:
            return False
        try:
            return isinstance(ast.literal_eval(str(si[0])), list)
        except Exception:
            return False

    val_raw_soft_mean = sum(r["pass_rate"] for r in vc_items) / len(vc_items)
    val_ok = [r for r in vc_items if r.get("agent_ok") is True]
    val_infra = [r for r in vc_items if r.get("agent_ok") is not True]
    val_ok_hard_rate = sum(r["hard"] for r in val_ok) / len(val_ok)
    val_ok_soft_rate = sum(r["pass_rate"] for r in val_ok) / len(val_ok)

    fn_val_ids = [q for q in vc_by_id if is_fncall_trunc(vmeta[q]["test_code"])]
    d5_corrupted_mean = sum(-3.0 if q in fn_val_ids else vc_by_id[q]["pass_rate"] for q in vc_by_id) / len(vc_by_id)
    iter1_val_pass_exact = 473.0 / 600.0
    iter1_reconstructed_delta = iter1_val_pass_exact - d5_corrupted_mean

    # Train 21 sentinel check
    tc_items = list(train_cache.values()) if isinstance(train_cache, dict) else train_cache
    tr_fail21 = [r for r in tc_items if int(r["hard"]) == 0]
    tr_legal17 = [r for r in tc_items if r.get("agent_ok") is True and int(r["hard"]) == 0]
    tr_infra4 = [r for r in tc_items if r.get("agent_ok") is not True]

    # Flash 2765 checks
    flash_static = load_json("outputs/appsplus_static_s0_2765/run_summary.json")
    flash_audit = load_json("outputs/flash_baseline/flash_audit.json")
    f_resc = flash_audit["CD_test2765"]["overlap"]["n_rescued"]
    f_regr = flash_audit["CD_test2765"]["overlap"]["n_regressed"]
    f_p = mcnemar_exact_two_sided(f_resc, f_regr)

    return {
        "paired_2676": {
            "n_common": n_com,
            "both_pass": bp,
            "both_fail": bf,
            "rescue": resc,
            "regress": regr,
            "s0_common_hard_rate": round(s0_common_rate, 6),
            "arm1_common_hard_rate": round(arm1_common_rate, 6),
            "readme_s0_2141_2689": round(2141 / 2689, 6),
            "readme_arm1_2131_2707": round(2131 / 2707, 6),
            "net_gain": net_obs,
            "net_gain_pp": round(net_rate * 100, 4),
            "mcnemar_p_two_sided": round(p_mcn, 8),
            "tested_arm1_skill_chars": arm1_sum["skill_chars"],
            "tested_arm1_skill_sha256": arm1_meta["skill_sha256"],
        },
        "missing_bounds_2765": {
            "n_split": n_split,
            "arm1_missing_18": {"s0_pass": arm_only_s0_pass, "s0_fail": arm_only_s0_fail},
            "s0_missing_31": {"arm1_pass": s0_only_arm1_pass, "arm1_fail": s0_only_arm1_fail},
            "both_missing": len(ids_both_miss),
            "sharp_manski_count": [sharp_lo_n, sharp_hi_n],
            "sharp_manski_pp": [round(sharp_lo_n / n_split * 100, 4), round(sharp_hi_n / n_split * 100, 4)],
            "report_tightened_pp_invalid": [
                round(miss["sensitivity"]["tightened_known_side_bounds"]["lower_bound"]["net_gain_rate"] * 100, 4),
                round(miss["sensitivity"]["tightened_known_side_bounds"]["upper_bound"]["net_gain_rate"] * 100, 4),
            ],
        },
        "val_gate_reconstruction": {
            "logged_baseline_val_pass": tf_log["baseline_val"]["pass"],
            "reconstructed_raw_soft_with_neg3": val_raw_soft_mean,
            "valid_96_hard_rate": round(val_ok_hard_rate, 6),
            "valid_96_soft_rate": round(val_ok_soft_rate, 6),
            "n_val_infra_neg3": len(val_infra),
            "n_val_fncall_wiped_to_neg3": len(fn_val_ids),
            "n_val_fncall_orig_s0_pass": sum(vc_by_id[q]["hard"] for q in fn_val_ids),
            "d5_in_memory_baseline_mean": round(d5_corrupted_mean, 6),
            "logged_iter1_val_pass": tf_log["iters"][0]["val_new_pass"],
            "logged_iter1_val_delta": tf_log["iters"][0]["val_new_delta"],
            "reconstructed_iter1_val_delta": round(iter1_reconstructed_delta, 6),
            "fncall_share_pct": {
                "train790": round(sum(1 for it in train_split if is_fncall_trunc(it["test_code"])) / len(train_split) * 100, 2),
                "val395": round(sum(1 for it in val_split if is_fncall_trunc(it["test_code"])) / len(val_split) * 100, 2),
                "val100_prefix": len(fn_val_ids),
                "test2765": round(sum(1 for it in test_split if is_fncall_trunc(it["test_code"])) / len(test_split) * 100, 2),
            },
        },
        "train_pool": {
            "raw_hard0": len(tr_fail21),
            "legal_fail": len(tr_legal17),
            "infra_neg3": len(tr_infra4),
            "logged_iter1_train_mean_best_delta": tf_log["iters"][0]["train_mean_best_delta"],
            "exact_25_div_21": round(25 / 21, 4),
        },
        "flash_comparison": {
            "s0_2765_hard_rate": flash_static["s0"]["hard_rate"],
            "skillopt_2765_hard_rate": flash_static["skillopt"]["hard_rate"],
            "skillopt_vs_s0_2765_delta_pp": round((flash_static["skillopt"]["hard"] - flash_static["s0"]["hard"]) / 2765 * 100, 4),
            "arm1_vs_s0_2765_delta_pp": round((f_resc - f_regr) / 2765 * 100, 4),
            "arm1_vs_s0_mcnemar_p": round(f_p, 8),
        },
    }


def audit_point2():
    raw_by_qid = {}
    meta_qids = set()
    for p in sorted(glob.glob(os.path.join(ROOT, "data/livemath_raw/*.json"))):
        for it in json.load(open(p, encoding="utf-8")):
            qid = f"{it['month']}:{it['no']}"
            mcq = ast.literal_eval(it["mcq"]) if isinstance(it["mcq"], str) else it["mcq"]
            raw_by_qid[qid] = mcq
            if "stronger result can be proven" in mcq["correct_choice"]["text"].lower():
                meta_qids.add(qid)

    c_cache = load_json("outputs/fullrun_livemath/run_c/s0_cache.json")
    e_cache = load_json("outputs/fullrun_livemath/run_e/s0_cache.json")
    select71 = {k for k in c_cache if k != "_manifest"}

    runs_out = {}
    for name, rel in [
        ("run_a", "outputs/fullrun_livemath/run_a/L2_L3_test_results.json"),
        ("run_b", "outputs/fullrun_livemath/run_b/L2_L3_test_results.json"),
        ("run_d", "outputs/fullrun_livemath/run_d/L2_L3_test_results.json"),
        ("run_e", "outputs/fullrun_livemath/run_e/L2_L3_test_results.json"),
        ("skillopt", "outputs/fullrun_livemath/skillopt/skillopt_L2_L3_test_results.json"),
    ]:
        j = load_json(rel)
        pid = j["per_item_delta"]
        all_v = [v[0] for v in pid.values()]
        meta_v = [v[0] for q, v in pid.items() if q in meta_qids]
        non_v = [v[0] for q, v in pid.items() if q not in meta_qids]
        ci_lo, ci_hi = bootstrap_ci_95(all_v)
        m_lo, m_hi = bootstrap_ci_95(meta_v)
        nm_lo, nm_hi = bootstrap_ci_95(non_v)
        implied_s0 = j["L2"]["mean_pass"] - j["L2"]["delta"]
        runs_out[name] = {
            "n_test": len(all_v),
            "mean_pass_pct": round(j["L2"]["mean_pass"] * 100, 2),
            "implied_s0_pct": round(implied_s0 * 100, 2),
            "overall_delta_pp": round(sum(all_v) / len(all_v) * 100, 2),
            "overall_ci95_pp": [round(ci_lo * 100, 2), round(ci_hi * 100, 2)],
            "meta46_delta_pp": round(sum(meta_v) / len(meta_v) * 100, 2),
            "meta46_ci95_pp": [round(m_lo * 100, 2), round(m_hi * 100, 2)],
            "not_meta60_delta_pp": round(sum(non_v) / len(non_v) * 100, 2),
            "not_meta60_ci95_pp": [round(nm_lo * 100, 2), round(nm_hi * 100, 2)],
            "meta_share_of_total_gain_pp": round(sum(meta_v) / len(all_v) * 100, 2),
            "not_meta_share_of_total_gain_pp": round(sum(non_v) / len(all_v) * 100, 2),
        }

    # Check packaged livemath_seed42 split vs select71/test106
    pkg_splits = {
        sp: {str(it["id"]) for it in load_json(f"data/livemath_seed42/{sp}/items.json")}
        for sp in ("train", "val", "test")
    }
    test106 = set(load_json("outputs/fullrun_livemath/run_b/L2_L3_test_results.json")["per_item_delta"].keys())

    return {
        "total_items": len(raw_by_qid),
        "options_per_item": 5,
        "literal_meta_total": len(meta_qids),
        "literal_meta_gold_rate": 1.0,
        "select71_meta_split": {"meta": len(select71 & meta_qids), "not_meta": len(select71 - meta_qids)},
        "test106_meta_split": {"meta": len(test106 & meta_qids), "not_meta": len(test106 - meta_qids)},
        "select71_s0_stratified": {
            "run_c": {
                "overall": round(sum(c_cache[q]["pass_rate"] for q in select71) / 71, 4),
                "meta39": round(sum(c_cache[q]["pass_rate"] for q in (select71 & meta_qids)) / 39, 4),
                "not_meta32": round(sum(c_cache[q]["pass_rate"] for q in (select71 - meta_qids)) / 32, 4),
            },
            "run_e": {
                "overall": round(sum(e_cache[q]["pass_rate"] for q in select71) / 71, 4),
                "meta39": round(sum(e_cache[q]["pass_rate"] for q in (select71 & meta_qids)) / 39, 4),
                "not_meta32": round(sum(e_cache[q]["pass_rate"] for q in (select71 - meta_qids)) / 32, 4),
            },
        },
        "packaged_seed42_counts": {k: len(v) for k, v in pkg_splits.items()},
        "test106_overlap_with_pkg_train_val": len(test106 & (pkg_splits["train"] | pkg_splits["val"])),
        "l2_l3_runs": runs_out,
    }


def audit_point3():
    math_src = open(os.path.join(ROOT, "code/skill_evolver_math.py"), encoding="utf-8").read()
    e_src = open(os.path.join(ROOT, "code/skill_evolver_math_e.py"), encoding="utf-8").read()
    tf_src = open(os.path.join(ROOT, "code/tf_global_v2_math.py"), encoding="utf-8").read()

    return {
        "skill_evolver_math_e_present_in_code": os.path.exists(os.path.join(ROOT, "code/skill_evolver_math_e.py")),
        "appsplus_evolver_present_in_code": os.path.exists(os.path.join(ROOT, "code/tf_skill_optimizer_appsplus.py")),
        "f0_in_math_non_e": "candidate_validity_gate" in math_src,
        "f0_in_math_e": "candidate_validity_gate" in e_src,
        "f0_skip_v2_hardcoded_true_in_e": e_src.count("skip_v2=True"),
        "rescue_on_reject_consumed_in_math": 'getattr(args, "rescue_on_reject"' in math_src or "args.rescue_on_reject" in math_src,
        "rescue_on_reject_consumed_in_e": 'getattr(args, "rescue_on_reject"' in e_src or "args.rescue_on_reject" in e_src,
        "facet_adaptive_in_e": 'getattr(args, "facet_adaptive"' in e_src,
        "merge_prune_in_e": 'getattr(args, "merge_prune"' in e_src,
        "non_paired_global_regression_bug_present": "_has_G_evidence and child.val_delta > 0 and child.val_ci > 0" in math_src,
        "crossover_uses_eval_on_when_paired": 'stage="evolver_crossover_val"' in math_src and 'stage="evolver_crossover_paired"' not in math_src,
        "budget_exceeded_resets_unreturned_best_in_e": "except budget_guard.BudgetExceeded" in e_src,
        "precompute_s0_clamps_neg_pass_to_zero": 'max(0.0, r["pass_rate"])' in tf_src,
    }


def main():
    out = {
        "point1_pro_and_flash": audit_point1(),
        "point2_livemath": audit_point2(),
        "point3_code_vs_spec": audit_point3(),
    }
    out_path = os.path.join(os.path.dirname(__file__), "audit_verification.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

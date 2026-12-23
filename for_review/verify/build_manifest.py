#!/usr/bin/env python3
"""Build MANIFEST.json — unified experiment index with real sha256 hashes.
Computes hashes of result files; assembles experiment metadata from result files
and the authoritative weekly report (for runs whose primary archive is not in package).
No API, no network. Run: python build_manifest.py
"""
import hashlib, json, os, time
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def file_ref(rel):
    """Return {path, sha256} for a file relative to PKG. Skip if missing."""
    p = PKG / rel
    if not p.exists():
        return None
    return {"path": rel, "sha256": sha256(p)}

def files_in(rel_dir, suffixes=None, exclude_dirs=("skills",)):
    """List files in a dir relative to PKG, computing hashes. Skip huge skill-checkpoint dirs."""
    d = PKG / rel_dir
    if not d.exists():
        return []
    out = []
    for p in sorted(d.rglob("*")):
        if p.is_dir():
            continue
        if exclude_dirs and any(ed in p.parts for ed in exclude_dirs):
            continue
        if suffixes and p.suffix not in suffixes:
            continue
        rel = str(p.relative_to(PKG))
        out.append({"path": rel, "sha256": sha256(p)})
    return out

def skill_blob_hash(h):
    """Compute sha256 of a skill blob if present in skills/evolution_tree_blobs."""
    p = PKG / "skills/evolution_tree_blobs" / f"{h}.md"
    return sha256(p) if p.exists() else None

# ---------------------------------------------------------------------------
# EXPERIMENTS
# ---------------------------------------------------------------------------
EXPS = []
EXCLUDED = []
def E(**kw):
    EXPS.append(kw)

# Exclusion support: E_excluded records experiments kept in the package
# (originals preserved, NOT deleted) but out of the review delivery scope.
def E_excluded(**kw):
    EXCLUDED.append(kw)
    EXPS.append(kw)

# ===== LIVE MATH (DeepSeek-V3.2, test106 k=3 paired vs S0 68571cb2a6) =====
# S0 baseline
E(exp_id="livemath-s0-baseline-v32", line="math/livemath", model="deepseek-v3.2",
  method="S0 baseline", algorithm_version="—",
  dataset="LiveMath test106", eval_protocol="test106, k=3",
  skill_hash="68571cb2a6",
  result_files=files_in("results/livemath_v32/common_paired"),
  key_result={"pass_rate": 0.3680, "delta_pp": 0.0, "verdict": "baseline",
              "note": "S0 test106 pass ~0.368 (weekly_report); common_paired s0 k3_mean=0.3396"},
  budget={"calls": "n/a (baseline)"}, status="completed",
  conclusion="Fixed baseline S0 68571cb2a6 (1017 chars)")

for sid, name, mp, dpp, cil, ver, sk_hash, note in [
    ("G1","G1 (987b015dfc)",0.3805,3.14,-2.52,"not_sig","987b015dfc","正式(升)"),
    ("G3","G3 (d60bba73bf)",0.3994,5.66,0.63,"significant","d60bba73bf","正式"),
    ("G4","G4 (cbab480ae4)",0.3522,0.94,-4.40,"not_sig","cbab480ae4","正式(终点, 退化)"),
    ("LEAF1","LEAF1 (89c7e17765)",0.4025,5.66,0.31,"significant","89c7e17765","叶晋升(回顾测)"),
    ("LEAF2","LEAF2 (0c05cbd8a8)",0.3962,8.18,3.46,"significant","0c05cbd8a8","叶晋升(回顾择优)"),
]:
    rf = [file_ref(f"results/livemath_v32/midL2_eval_{sid}/{'G1' if sid=='G1' else 'G3' if sid=='G3' else sid}_L2_results.json" if sid in ('G1','G3') else f"results/livemath_v32/midL2_eval_{sid}/{sid}_TP_iter{'1' if sid=='LEAF1' else '2'}_L2_results.json")]
    if sid == "G1": rf = [file_ref("results/livemath_v32/midL2_eval_G1/G1_L2_results.json")]
    elif sid == "G3": rf = [file_ref("results/livemath_v32/midL2_eval_G3/G3_L2_results.json")]
    elif sid == "LEAF1": rf = [file_ref("results/livemath_v32/midL2_eval_LEAF1/LEAF1_TP_iter1_L2_results.json")]
    elif sid == "LEAF2": rf = [file_ref("results/livemath_v32/midL2_eval_LEAF2/LEAF2_TP_iter2_L2_results.json")]
    else:
        # G4 has no midL2 file in package
        rf = [file_ref(f"paper_results/livemath_skill_evolution/results/{sid}_L2_results.json")]
    rf = [r for r in rf if r]
    E(exp_id=f"livemath-{sid.lower()}-v32-test106", line="math/livemath", model="deepseek-v3.2",
      method=f"Evolver {name}", algorithm_version="Run E v2 facet_tree (skill_evolver_math_e.py / runf_lib)",
      dataset="LiveMath test106", eval_protocol="test106, k=3, paired vs S0 68571cb2a6",
      skill_hash=sk_hash, result_files=rf,
      key_result={"pass_rate": mp, "delta_pp": dpp, "ci_lower": cil, "verdict": ver, "nature": note},
      budget={"calls": "see midL2 budget_ledger"}, status="completed",
      conclusion=f"{name}: Δ +{dpp}pp vs S0 ({ver})")

# Run A/B/D/E (primary full-run archives NOT in package; numbers from weekly_report)
for run, dpp, cil, ver, calls in [
    ("Run A", 3.77, -1.57, "not_sig", 15640),
    ("Run B", 6.60, 1.26, "significant", 38347),
    ("Run D", 2.52, -2.20, "not_sig", 39333),
    ("Run E original", 6.92, 0.94, "significant", 44917),
]:
    E(exp_id=f"livemath-{run.lower().replace(' ','-')}-v32-test106", line="math/livemath",
      model="deepseek-v3.2", method=f"Evolver {run}",
      algorithm_version="Run E original (skill_evolver_math.py single-chain patch)" if "E" in run else "Run E v2 facet_tree",
      dataset="LiveMath test106", eval_protocol="test106, k=3, paired vs S0 68571cb2a6",
      skill_hash=None,
      result_files=[file_ref("results/livemath_v32/common_paired/SUMMARY.json")],
      key_result={"delta_pp": dpp, "ci_lower": cil, "verdict": ver,
                  "note": "primary run archive not in package; numbers from weekly_report_20261215.md"},
      budget={"calls": calls}, status="completed",
      conclusion=f"{run}: Δ +{dpp}pp vs S0 ({ver})")

# SkillOpt P0-D
E(exp_id="livemath-skillopt-p0d-v32-test106", line="math/livemath", model="deepseek-v3.2",
  method="SkillOpt P0-D", algorithm_version="SkillOpt (baselines/skillopt, greedy net-improvement)",
  dataset="LiveMath test106", eval_protocol="test106, k=3, paired vs S0 68571cb2a6",
  skill_hash="785ad8170f2a",
  result_files=[file_ref("results/livemath_v32/skillopt_L2_L3_test_results.json")],
  key_result={"pass_rate": 0.421384, "delta_pp": 7.2327, "ci_lower": 0.6289, "verdict": "significant",
              "primary_source": "results/livemath_v32/skillopt_L2_L3_test_results.json (authoritative paired L2/L3; parent-dir midL2_eval_SUMMARY.json covers the Evolver arms, not SkillOpt)",
              "note": "highest point estimate on LiveMath; skill hash per ledger 94031ea359d (cand_md5) vs file md5 785ad8170f2a"},
  budget={"calls_lower_bound": 1481, "calls_legacy_estimate": 1725,
          "breakdown": "training 845 (skillopt summary.json token_summary._total.calls) + L2 eval 636 (skillopt_L2_L3_test_results.json budget_final.n_requests); ledger's ~1,089 training unverifiable"}, status="completed",
  conclusion="SkillOpt P0-D: Δ +7.23pp — the strongest LiveMath result; Evolver does not exceed it")

# Run F (persistent evolution tree)
E(exp_id="livemath-runF-v32-select71", line="math/livemath", model="deepseek-v3.2",
  method="Run F (persistent Evolution Tree + Unified Select)",
  algorithm_version="Run F (runf_lib/skill_evolver_math_f.py, fork from LEAF2)",
  dataset="LiveMath select71", eval_protocol="select71, k=3, NOT test106",
  skill_hash="0c05cbd8a8",
  result_files=files_in("results/runF_evolution_tree/formal_run") + [file_ref("results/runF_evolution_tree/select_results.json")] + files_in("results/runF_evolution_tree", suffixes={".json",".jsonl",".mmd"}, exclude_dirs=("nodes","formal_run")),
  key_result={"pass_rate": 0.3192, "delta_vs_S0_select71": 0.0939, "verdict": "0 promotions",
              "note": "12 candidates all KEEP-PARENT; Best=Last Global=LEAF2; test106_used=false"},
  budget={"calls": 10662, "wall_h": 6.68}, status="completed",
  conclusion="12/12 KEEP-PARENT, 0 promotions; persistent tree V1-V7 acceptance PASS")

# Run E v3 warm
E(exp_id="livemath-runE-v3-warm-v32", line="math/livemath", model="deepseek-v3.2",
  method="Run E v3 warm (restart from G4)",
  algorithm_version="Run E v3 (skill_evolver_math_e.py)",
  dataset="LiveMath select71", eval_protocol="select71, k=3",
  skill_hash="cbab480ae4",
  result_files=files_in("results/livemath_v32/runE_v3_warm"),
  key_result={"verdict": "0 promotions", "note": "49 candidates, 0 promotions; statistical resolution insufficient"},
  budget={"calls": 40250}, status="completed",
  conclusion="Restart from G4: 49 candidates, 0 promotions")

# Shared baseline pairing (fairness correction)
E(exp_id="livemath-common-paired-fairness", line="math/livemath", model="deepseek-v3.2",
  method="Shared-baseline paired re-eval",
  algorithm_version="—", dataset="LiveMath test106",
  eval_protocol="test106, k=3, same-batch S0 re-eval",
  skill_hash=None,
  result_files=files_in("results/livemath_v32/common_paired"),
  key_result={"verdict": "LEAF2/G1/G3/G4 pairwise CI all cross 0",
              "note": "Under fair comparison LEAF2 not distinguishable from G1/G3; challenges 'LEAF2 best'"},
  budget={"calls": "n/a (re-eval)"}, status="completed",
  conclusion="Fair shared-baseline: LEAF2/G1/G3/G4 statistically indistinguishable at k=3")

# ===== APPS-Plus (code, test~2765) =====
# Flash Evolver Arm1 (+2.68pp p=8e-4) — historical positive (D5 judge)
# PROVENANCE CORRECTION 2026-12-17 (round3 review):
#   * formal Arm1 = tf48-arm1-full-20261117/run_20261118_091052, trajectory A/K/K
#     (val +0.1067 / +0.0717 / +0.0833, only iter1 accepted), exported iter1
#     md5 9cd6d602e4e6 (3683 B). It is NOT the Nov 13 A/A/A trial.
#   * the packaged run log file is the Nov 13 pilot log (A/A/A, iter3, md5 3abc15e8cf1a),
#     renamed ..._20261113_pilot.json and kept as historical evidence.
#   * algorithm = routing-era D5 evolver (rewrite), NOT facet_tree / Run E v2 math.
#   * +2.68pp is a D5-judged historical score; pending scorer/Provenance re-check.
#   * the old 0.7982 / +7.38pp narrative was the Pro old Arm1 number, deleted.
E(exp_id="appsplus-flash-evolver-arm1", line="code/appsplus", model="deepseek-v4-flash",
  method="APPS-Plus Evolver Arm1 (rewrite, D5 judge, 3 iters, only iter1 accepted)",
  algorithm_version="tf_skill_optimizer_appsplus.py (D5 routing evolver); NOT facet_tree",
  dataset="APPS-Plus test 2765", eval_protocol="test, hard_rate paired vs S0 (D5 judge)",
  skill_hash="9cd6d602e4e6",
  result_files=[file_ref("results/crossmodel_appsplus/flash/appsplus_evolver_flash_tf_run_log_20261113_pilot.json"),
                file_ref("results/crossmodel_appsplus/flash/flash_baseline/flash_audit.json")],
  key_result={"delta_pp": 2.68, "p": 8e-4, "verdict": "significant (historical, D5 judge)",
              "note": "formal Arm1 A/K/K only iter1 accepted (val +0.1067); exported iter1 md5 9cd6d602e4e6 (3683B). Packaged run log is the Nov 13 A/A/A pilot (iter3, md5 3abc15e8cf1a) kept as historical evidence. +2.68pp is D5-judged, pending scorer re-check."},
  budget={"calls": "see tf_run_log"}, status="completed",
  conclusion="Flash Evolver Arm1: +2.68pp (p=8e-4) — historical positive; scoring/provenance caveat in round3 review")

# Flash SkillOpt (n=300, +1pp n.s.)
E(exp_id="appsplus-flash-skillopt", line="code/appsplus", model="deepseek-v4-flash",
  method="SkillOpt (LLM text rewrite, greedy)",
  algorithm_version="SkillOpt (baselines/skillopt)",
  dataset="APPS-Plus capped n=300", eval_protocol="capped, paired vs S0",
  skill_hash=None,
  result_files=[file_ref(f) for f in [
      "results/crossmodel_appsplus/flash/appsplus_skillopt_flash/summary.json",
      "results/crossmodel_appsplus/flash/appsplus_skillopt_flash/s0_baseline_summary.json",
      "results/crossmodel_appsplus/flash/appsplus_skillopt_flash/test_eval_best_summary.json"] if (PKG/f).exists()],
  key_result={"delta_pp": 1.0, "p": 0.72, "verdict": "not_sig", "note": "n=300 capped"},
  budget={"calls": "see summary"}, status="completed",
  conclusion="Flash SkillOpt: +1.0pp (n=300, n.s.) — essentially noise")

# Flash static S0 2765
E(exp_id="appsplus-flash-static-s0-2765", line="code/appsplus", model="deepseek-v4-flash",
  method="Static S0 + SkillOpt eval",
  algorithm_version="—", dataset="APPS-Plus test 2765",
  eval_protocol="test, hard_rate",
  skill_hash="68571cb2a6",
  result_files=[file_ref("results/crossmodel_appsplus/flash/appsplus_static_s0_2765/run_summary.json"),
                file_ref("results/crossmodel_appsplus/flash/appsplus_static_s0_2765/protocol.json")],
  key_result={"s0_hard_rate": 0.7244, "skillopt_hard_rate": 0.7074, "verdict": "static protocol"},
  budget={"calls": 0, "prompt_tokens": 3505103, "completion_tokens": 4120104}, status="completed",
  conclusion="Flash static S0 2765: hard_rate 0.7244")

# Pro: Evolver / SkillOpt / S0 (corrected 12-14)
for arm, hr, note in [
    ("s0", 0.7972, "Pro S0 baseline (test_s0_cache)"),
    ("evolved", 0.8051, "Pro Evolver iter3"),
    ("skillopt", 0.7751, "Pro SkillOpt"),
]:
    rf = []
    if arm == "skillopt":
        rf = [file_ref("results/crossmodel_appsplus/deepseek-v4-pro/formal_test/arm_skillopt_test_summary.json"),
              file_ref("results/crossmodel_appsplus/deepseek-v4-pro/formal_test/arm_skillopt_test_cache.json")]
    elif arm == "evolved":
        rf = [file_ref("results/crossmodel_appsplus/deepseek-v4-pro/formal_test/arm_evolved_test_cache.json"),
              file_ref("results/crossmodel_appsplus/deepseek-v4-pro/formal_test/evolved_arm_skill/skill_iter3_DEC_FORMAL_RUN.md")]
    elif arm == "s0":
        rf = [file_ref("results/crossmodel_appsplus/deepseek-v4-pro/formal_test/test_s0_cache.json")]
    rf += [file_ref(f"results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/{'test_s0' if arm=='s0' else 'arm_'+arm}_test_cache.json")]
    rf = [r for r in rf if r]
    E(exp_id=f"appsplus-pro-{arm}-test2765", line="code/appsplus", model="deepseek-v4-pro",
      method=f"Evolver {arm}" if arm=="evolved" else f"SkillOpt" if arm=="skillopt" else "S0 baseline",
      algorithm_version=("APPS-Plus Evolver (rewrite, D5 judge); NOT Run E v2 math" if arm=="evolved" else ("SkillOpt" if arm=="skillopt" else "—")),
      dataset="APPS-Plus test 2765", eval_protocol="test, thinking-off, 16K, hard_rate paired",
      skill_hash=("06ed548f7126" if arm=="evolved" else None), result_files=rf,
      key_result={"hard_rate": hr, "verdict": "see paired", "note": note,
                  **({"provenance": "formal run used Dec iter3 (md5 06ed548f7126, 3525 chars/3552B, accepted iter3_state.json; evolver.launch.log logs skill=skill_iter3.md(3525B) = python len chars) — NOT the Nov25 238530fa93b1 (3494 chars, iter3 rejected) previously packaged as evolved_arm_skill/skill_iter3.md (renamed ..._NOV25_REJECTED_iter3_WRONG_BINDING.md). No prompt-byte hash receipt; UNRESOLVED-high-confidence"} if arm=="evolved" else {})},
      budget={"calls": "see summary"}, status="completed",
      conclusion=note)

E(exp_id="appsplus-pro-paired-corrected", line="code/appsplus", model="deepseek-v4-pro",
  method="Paired comparison (corrected 12-14)",
  algorithm_version="—", dataset="APPS-Plus test ~2689 common-valid",
  eval_protocol="McNemar exact + bootstrap 5000, seed42",
  skill_hash=None,
  result_files=[file_ref("results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/test_s0_cache.json"),
                file_ref("results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/arm_evolved_test_cache.json"),
                file_ref("results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/arm_skillopt_test_cache.json"),
                file_ref("results/crossmodel_appsplus/deepseek-v4-pro/rq3c_missing_sensitivity.json")],
  key_result={"evolver_vs_skillopt": {"delta_pp": 2.79, "ci": [1.38,4.20], "p": 1.5e-4, "verdict": "strong", "scope": "pairwise n=2689"},
              "evolver_vs_skillopt_triple_set": {"delta_pp": 2.66, "n": 2672, "scope": "three-arm common-valid (S0 2130 / Evolver 2151 / SkillOpt 2080)"},
              "evolver_vs_s0": {"delta_pp": 0.79, "ci": [-0.52,2.13], "p": 0.28, "verdict": "n.s.", "scope": "pairwise n=2673"},
              "skillopt_vs_s0": {"delta_pp": -1.82, "ci": [-3.27,-0.37], "p": 0.0146, "verdict": "significant↓", "scope": "pairwise n=2688"},
              "ordering": "Evolver(0.805) ≈ S0(0.797) > SkillOpt(0.777)",
              "note": "All deltas recomputed offline from formal_test/_recover_20261214/ per-item caches. rq3c_paired_report.json is BLOCKED (missing 71 items, Issue #122) — DO NOT cite."},
  budget={"calls": 0}, status="completed",
  conclusion="Pro: Evolver significant > SkillOpt (+2.79 pairwise n=2689 / +2.66 three-arm n=2672); Evolver only ties S0; SkillOpt significantly < S0")

# GLM: SkillOpt(true) / Routed / Soft / S0
for arm, hr, fpath, cache, note in [
    ("s0", 0.5957, "results/crossmodel_appsplus/glm-5.2/test_s0_summary.json", "results/crossmodel_appsplus/glm-5.2/test_s0_cache.json", "GLM S0 baseline"),
    ("soft", 0.5931, "results/crossmodel_appsplus/glm-5.2/soft/arm_skillopt_test_summary.json", "results/crossmodel_appsplus/glm-5.2/soft_test_cache.json", "GLM Soft arm (MISLABELED as SkillOpt in early reports; summary relocated to soft/, its cache is soft_test_cache.json at the parent dir)"),
    ("routed", 0.6429, "results/crossmodel_appsplus/glm-5.2/routed/arm_skillopt_test_summary.json", "results/crossmodel_appsplus/glm-5.2/routed/arm_skillopt_test_cache.json", "GLM Routed arm"),
]:
    rf = [file_ref(fpath), file_ref(cache)]
    rf = [r for r in rf if r]
    E(exp_id=f"appsplus-glm-{arm}-test2765", line="code/appsplus", model="glm-5.2",
      method=f"{'Routed' if arm=='routed' else 'Soft' if arm=='soft' else 'S0 baseline'}",
      algorithm_version="Evolver routed/soft trajectory" if arm in ("routed","soft") else "—",
      dataset="APPS-Plus test 2765", eval_protocol="test, thinking-off, 16K, stream, hard_rate paired",
      skill_hash=None, result_files=rf,
      key_result={"hard_rate": hr, "verdict": "see paired", "note": note},
      budget={"calls": "see summary"}, status="completed",
      conclusion=(f"GLM Soft arm hard_rate {hr} (1640/2765). Historical file formal_test_20261211/arm_skillopt_test_cache.json is THIS arm (mislabeled as SkillOpt); relocated to soft_test_cache.json."
                  if arm == "soft" else note))

# GLM true SkillOpt (from rq3_test_20261207, not in package as separate cache)
E(exp_id="appsplus-glm-skillopt-true-test2765", line="code/appsplus", model="glm-5.2",
  method="SkillOpt (true, rq3_test_20261207)",
  algorithm_version="SkillOpt (baselines/skillopt)",
  dataset="APPS-Plus test 2765", eval_protocol="test, paired",
  skill_hash="4c28dfd6",
  result_files=[file_ref("results/crossmodel_appsplus/glm-5.2/skillopt_test/arm_skillopt_test_cache.json"),
                file_ref("results/crossmodel_appsplus/glm-5.2/skillopt_test/arm_skillopt_test_summary.json"),
                file_ref("results/crossmodel_appsplus/glm-5.2/skillopt_test/rq3c_paired_skillopt_vs_s0_FINAL.json")],
  key_result={"hard_rate": 0.6864, "vs_s0_delta_pp": 8.83, "ci": [7.12,10.54], "p": 6.6e-24, "verdict": "strong",
              "note": "skill 17598 bytes md5 4c28dfd6; the TRUE GLM SkillOpt (not the soft arm mislabeled)"},
  budget={"calls": "see rq3_test_20261207"}, status="completed",
  conclusion="GLM true SkillOpt: +8.83pp vs S0 (p=6.6e-24) — strongest GLM result")

E(exp_id="appsplus-glm-paired-corrected", line="code/appsplus", model="glm-5.2",
  method="Paired comparison (corrected 12-15)",
  algorithm_version="—", dataset="APPS-Plus test ~2752 common-valid",
  eval_protocol="McNemar exact + bootstrap 5000, seed42",
  skill_hash=None,
  result_files=[file_ref("results/crossmodel_appsplus/glm-5.2/glm_all_pairs.json")],
  key_result={"routed_vs_s0": {"delta_pp": 4.67, "ci": [3.04,6.37], "p": 4.6e-8, "verdict": "strong"},
              "routed_vs_skillopt_true": {"delta_pp": -4.22, "ci": [-5.93,-2.51], "p": 1.7e-6, "verdict": "strong (routed LOWER)"},
              "soft_vs_s0": {"delta_pp": -0.25, "ci": [-1.88,1.37], "p": 0.80, "verdict": "n.s."},
              "ordering": "SkillOpt(0.686) > Routed(0.645) > S0(0.596) ≈ Soft(0.593)",
              "retraction": "'routed > SkillOpt' RETRACTED — root cause: Soft arm mislabeled as SkillOpt",
              "provenance": "Regenerated offline by verify/make_glm_paired.py from packaged per-item caches; SkillOpt-vs-S0 cross-checked vs skillopt_test/rq3c_paired_skillopt_vs_s0_FINAL.json (independent producer)."},
  budget={"calls": 0}, status="completed",
  conclusion="GLM corrected: SkillOpt > Routed > S0 ≈ Soft. 'routed>SkillOpt' retracted (Soft mislabel).")

# ===== AIME (math, held-out) — OUT OF DELIVERY SCOPE (LiveMathBench + APPS-Plus only) =====
# Kept in-package (originals preserved, NOT deleted); excluded from review focus.
# Recorded here so the index stays complete and the exclusion is auditable.
_AIME_SCOPE = "超出本次交付口径（仅 LiveMathBench + APPS-Plus）；原资产保留于仓库，未删除。仅供旁注/provenance，不在审查焦点内。见 EXCLUDED.json。"
E_excluded(exp_id="aime26-heldout-evolver", line="math/aime", model="deepseek-v3.2",
  method="Evolver best_skill (e00ed96a)",
  algorithm_version="skill_evolver_aime_v2.py",
  dataset="AIME26 (30 题, eval_k=8, 3 seeds)", eval_protocol="held-out, multi-seed vs S0",
  skill_hash="e00ed96a", scope="excluded",
  result_files=files_in("results/aime/aime26_heldout"),
  key_result={"s0_mean_pass": 0.6847, "evolved_mean_pass": 0.7111, "delta_pp": 2.6, "per_seed_delta": [2.9,3.3,1.7],
              "verdict": "per-seed CI not cross 0", "rescue": 5, "regress": 1, "scope_note": _AIME_SCOPE},
  budget={"calls": 720, "eval_k": 8, "seeds": 3}, status="completed",
  conclusion="[OUT-OF-SCOPE] AIME26 held-out: Evolver +2.6pp (per-seed CI>0); rescue 5 / regress 1 — 非交付焦点")

E_excluded(exp_id="aime25-heldout-evolver", line="math/aime", model="deepseek-v3.2",
  method="Evolver best_skill",
  algorithm_version="skill_evolver_aime_v2.py",
  dataset="AIME25 (30 题, eval_k=8, 3 seeds)", eval_protocol="held-out, multi-seed vs S0",
  skill_hash=None, scope="excluded",
  result_files=files_in("results/aime/aime25_heldout"),
  key_result={"s0_mean_pass": 0.5933, "evolved_mean_pass": 0.6133, "delta_pp": 1.9, "per_seed_delta": [0.0,0.8,5.0],
              "verdict": "weak (seed1 Δ=0)", "rescue": 3, "regress": 3, "scope_note": _AIME_SCOPE},
  budget={"calls": 720, "eval_k": 8, "seeds": 3}, status="completed",
  conclusion="[OUT-OF-SCOPE] AIME25 held-out: Evolver +1.9pp (weak; seed1 Δ=0); rescue 3 / regress 3 — 非交付焦点")

E_excluded(exp_id="aime-token-budget-ablation", line="math/aime", model="deepseek-v3.2",
  method="Token budget ablation (cap 8192 vs 16384)",
  algorithm_version="—", dataset="AIME",
  eval_protocol="cap comparison",
  skill_hash=None, scope="excluded",
  result_files=files_in("results/aime/token_budget_ablation_aime"),
  key_result={"verdict": "cap=8192 vs 16384 not significant; cap=8192 reasonable default", "scope_note": _AIME_SCOPE},
  budget={"calls": "n/a"}, status="completed",
  conclusion="[OUT-OF-SCOPE] Token budget: cap=8192 is reasonable default — 非交付焦点")

# ===== THINKING =====
E(exp_id="thinking-flash-s0-k5-select71", line="thinking", model="deepseek-v4-flash",
  method="Flash Thinking S0 (thinking.type=enabled, 32K)",
  algorithm_version="—", dataset="LiveMath select71 × k5",
  eval_protocol="select71, k=5, 32K, thinking on",
  skill_hash="68571cb2a6",
  result_files=[file_ref("results/thinking_3arm/flash_s0_k5_summary.json"),
                file_ref("results/thinking_3arm/flash_s0_k5_cache.json"),
                file_ref("results/thinking_3arm/flash_s0_k5_select71.jsonl")],
  key_result={"mean_pass_rate": 0.2366, "items_any_pass": 26, "truncated_tasks": 26, "wall_s": 9109,
              "verdict": "S0 verified (after field fix)"},
  budget={"calls": 355, "completion_tokens": 7222411}, status="completed",
  conclusion="Flash Thinking S0 (post-fix): 0.2366 pass; 26/71 truncated")

E(exp_id="thinking-v32-gate-6q", line="thinking", model="deepseek-v3.2",
  method="V3.2 Thinking gate (reasoning_effort=high, 32K)",
  algorithm_version="—", dataset="LiveMath 6-probe",
  eval_protocol="6 题, 32K, reasoning_effort=high",
  skill_hash=None,
  result_files=[file_ref("results/thinking_3arm/v32_thinking_gate_6q.jsonl"),
                file_ref("results/thinking_3arm/v32_rest_13q.jsonl")],
  key_result={"verdict": "5 stop / 1 length, 2/6 correct", "note": "V3.2 Thinking usable (reasoning_effort)"},
  budget={"calls": 6}, status="completed",
  conclusion="V3.2 Thinking: usable (reasoning_effort=high); 2/6 correct, 1 length-truncated")

E(exp_id="thinking-glm-nb-s0-65q", line="thinking", model="glm-5.2",
  method="GLM NB S0 (no field, backend raw)",
  algorithm_version="—", dataset="LiveMath 65 题",
  eval_protocol="65 题, 16K, no thinking field",
  skill_hash="68571cb2a6",
  result_files=[file_ref("running_experiments/glm_nb_s0/s0_results.jsonl")],
  key_result={"pass_rate": 0.169, "verdict": "completed 65/65"},
  budget={"calls": 65}, status="completed",
  conclusion="GLM NB S0 (no field): pass 0.169")

# ===== RUNNING (not frozen) =====
E(exp_id="running-v32-s0-arm", line="thinking", model="deepseek-v3.2",
  method="V3.2 S0 arm (select71, k=1, 32K, reasoning_effort=high)",
  algorithm_version="—", dataset="LiveMath select71",
  eval_protocol="select71, k=1, 32K, reasoning_effort=high",
  skill_hash="68571cb2a6",
  result_files=[file_ref("results/thinking_3arm/v32_s0_65q_20261215/s0_results.jsonl"),
                file_ref("results/thinking_3arm/v32_s0_65q_20261215/manifest.json"),
                file_ref("results/thinking_3arm/v32_s0_65q_20261215/requests.jsonl.summary.json")],
  key_result={"status": "completed",
              "note": "65/65 qids answered (1 dup row → 66 lines); finish=stop 50 / length 16; hard pass 14/65≈0.2154 (dedup; raw 66 lines has 202512:25 twice → 15/65 counted the dup); ct_total 1,321,066. s0_results.jsonl in package is byte-identical to original repo output (only user/path redacted in manifest.json); requests.jsonl (full request log) NOT packaged."},
  budget={"calls": 65, "completion_tokens": 1321066}, status="completed",
  conclusion="V3.2 S0 arm COMPLETED 2026-12-15 15:34; s0_results.jsonl packaged (byte-identical to repo); full requests.jsonl left in repo.")

E(exp_id="running-glm-nb-v2full", line="math/livemath", model="glm-5.2",
  method="GLM NB v2-full evolver",
  algorithm_version="runf_lib",
  dataset="LiveMath select71", eval_protocol="select71, k=3",
  skill_hash=None,
  result_files=[file_ref("running_experiments/PROCESS_SNAPSHOT.txt")],
  key_result={"status": "abandoned",
              "note": "iter1 only: 12/13 gate_trace candidates EVALUATED (best facet_edit valΔ +0.216), 1 INVALID_NOOP overlay; run writes stopped 12-15 17:40 CST (PID 108514 dead, n_requests 14300). No iter2. User decided not to rerun (thinking line superseded)."},
  budget={"calls": 14300}, status="abandoned",
  conclusion="GLM NB v2-full: ABANDONED at iter1 (user decision). Not a completed three-arm result.")

# ---------------------------------------------------------------------------
# SKILL HASHES
# ---------------------------------------------------------------------------
skill_hashes = {
    "68571cb2a6": "S0 baseline (1017 chars) — fixed reference for all LiveMath runs",
    "987b015dfc": "G1 (Iter1 OC global, +3.14)",
    "d60bba73bf": "G3 (Iter1 HY global, +5.66 sig)",
    "cbab480ae4": "G4 (Iter2 OC global endpoint, +0.94 degraded)",
    "89c7e17765": "LEAF1 (Iter1 TP leaf, +5.66 sig)",
    "0c05cbd8a8": "LEAF2 (Iter2 TP leaf, +8.18 sig) — Run F fork origin",
    "e00ed96a": "AIME Evolver best_skill",
    "785ad8170f2a": "SkillOpt P0-D (LiveMath, file md5)",
    "4c28dfd6": "GLM true SkillOpt (17598 bytes)",
}
# verify skill blobs
for h in list(skill_hashes):
    s = skill_blob_hash(h[:10])
    if s:
        skill_hashes[h] = skill_hashes[h] + f" | blob sha256={s[:16]}..."

# ---------------------------------------------------------------------------
# ASSEMBLE
# ---------------------------------------------------------------------------
manifest = {
    "package_version": "2026-12-15",
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "description": "Unified experiment index for the Skill self-evolution review package. "
                   "Every experiment links to result files with sha256 hashes. Numbers from "
                   "result files where present; from docs/weekly_report_20261215.md for runs "
                   "whose primary archive is not in the package (noted in key_result.note).",
    "protocol_legend": {
        "test106": "LiveMath independent test set (106 items, k=3) — DO NOT mix with select71",
        "select71": "LiveMath selection set (71 items, includes 18 training items) — DO NOT mix with test106",
        "test2765": "APPS-Plus code test set (~2765 items)",
        "verdict": "significant = CI lower > 0; not_sig = CI crosses 0",
    },
    "experiments": EXPS,
    "excluded": [
        {
            "reason": "本次交付口径为 LiveMathBench + APPS-Plus；AIME 专属实验/结果/文档移出审查焦点。",
            "policy": "原资产保留于仓库与包内，未删除（不得删除任何历史资产）。这些条目仍列于 experiments 中，标记 scope=excluded。",
            "exp_ids": [e["exp_id"] for e in EXCLUDED],
            "dirs": ["code/aime/", "results/aime/"],
            "index_file": "EXCLUDED.json",
        }
    ] if EXCLUDED else [],
    "skill_hashes": skill_hashes,
    "retractions": [
        "GLM 'routed > SkillOpt significant' RETRACTED (2026-12-15): Soft arm was mislabeled as SkillOpt. True ordering: SkillOpt(0.686) > Routed(0.645) > S0 ≈ Soft.",
        "Flash 'Thinking full-truncation = model reasoning too long' PARTIALLY RETRACTED: root cause is field-name bug (thinking.type vs enable_thinking) + non-streaming, not model behavior.",
        "'LEAF2 is the best of all methods' NOT SUPPORTED: Run B/E/SkillOpt all >= LEAF2; LEAF2 is only best among v2 mid-skills, and indistinguishable from G1/G3 under shared baseline.",
        "Flash Evolver Arm1 trajectory mislinked to Nov 13 A/A/A pilot (iter3 3abc15e8cf1a); formal Arm1 is A/K/K iter1 9cd6d602e4e6 (tf48-arm1-full-20261117/run_20261118_091052). Old 0.7982/+7.38pp were Pro old Arm1 numbers. (2026-12-17 round3)",
        "Pro formal Evolved arm skill binding corrected (2026-12-17 round3): packaged evolved_arm_skill/skill_iter3.md = 238530fa93b1 was the Nov25 run iter3 (rejected, 3494 chars) and is kept (renamed ..._NOV25_REJECTED_iter3_WRONG_BINDING.md); formal run log names skill=skill_iter3.md(3525B) = Dec iter3 06ed548f7126 (accepted, 3525 chars/3552B), packaged as skill_iter3_DEC_FORMAL_RUN.md. No prompt-byte receipt: UNRESOLVED-high-confidence.",
    ],
}

out = PKG / "MANIFEST.json"
out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {out}")
print(f"Experiments: {len(EXPS)}")
print(f"Skill hashes: {len(skill_hashes)}")

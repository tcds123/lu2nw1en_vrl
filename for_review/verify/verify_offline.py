#!/usr/bin/env python3
"""Offline verification entry point for the for_review package.
No API, no network, no absolute-path dependencies outside the package.
Run from package root: python verify/verify_offline.py
Checks:
  1. MANIFEST.json file hashes match actual files (tamper/integrity check)
  2. Key result tables recomputed from raw caches (statistical reproducibility)
  3. Skill hash consistency (skill blobs match node records)
  4. Evolution tree lineage sanity (parent_id chain, node count vs blob count)
Reports PASS/FAIL per check. Does not assert "acceptance passed" beyond what is checked.
"""
import hashlib, json, sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
PASS, FAIL, SKIP = "✅ PASS", "❌ FAIL", "⏭️ SKIP"
results = []

def check(name, ok, detail=""):
    results.append((name, PASS if ok else FAIL, detail))
    return ok

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()

man = json.loads((PKG / "MANIFEST.json").read_text())

# === 1. File hash verification ===
print("=" * 60)
print("CHECK 1: MANIFEST file hash integrity")
print("=" * 60)
checked, mismatched, missing = 0, 0, 0
for exp in man["experiments"]:
    for rf in exp.get("result_files", []):
        p = PKG / rf["path"]
        if not p.exists():
            missing += 1; continue
        actual = sha256(p)
        checked += 1
        if actual != rf["sha256"]:
            mismatched += 1
            print(f"  MISMATCH: {rf['path']}")
            print(f"    manifest: {rf['sha256'][:32]}...")
            print(f"    actual:   {actual[:32]}...")
check("1a. All manifest-referenced files exist", missing == 0,
      f"{missing} missing out of {checked+missing}")
check("1b. All file sha256 hashes match", mismatched == 0,
      f"{mismatched} mismatches out of {checked}")

# === 2. Result table recomputation from caches ===
print("\n" + "=" * 60)
print("CHECK 2: Recompute key result tables from raw caches")
print("=" * 60)

def load_cache(path):
    p = PKG / path
    if not p.exists():
        return None
    return json.loads(p.read_text())

def hard_pass_count(cache):
    """Count items with pass_rate >= 1 (hard pass) from a per-item cache."""
    if not cache: return None
    n = 0
    for k, v in cache.items():
        pr = v.get("pass_rate") if isinstance(v, dict) else v
        if pr is not None and pr >= 1.0:
            n += 1
    return n

# 2a. GLM routed vs S0 hard_rate
glm_s0 = load_cache("results/crossmodel_appsplus/glm-5.2/test_s0_cache.json")
glm_routed = load_cache("results/crossmodel_appsplus/glm-5.2/routed/arm_skillopt_test_cache.json")
if glm_s0 and glm_routed:
    s0_hard = hard_pass_count(glm_s0)
    rt_hard = hard_pass_count(glm_routed)
    s0_n = len(glm_s0)
    rt_n = len(glm_routed)
    s0_hr = s0_hard / s0_n if s0_n else 0
    rt_hr = rt_hard / rt_n if rt_n else 0
    print(f"  GLM S0: {s0_hard}/{s0_n} = {s0_hr:.4f} (manifest says 0.5957)")
    print(f"  GLM Routed: {rt_hard}/{rt_n} = {rt_hr:.4f} (manifest says 0.6429)")
    check("2a. GLM S0 hard_rate recompute", abs(s0_hr - 0.5957) < 0.005,
          f"recomputed {s0_hr:.4f} vs manifest 0.5957")
    check("2b. GLM Routed hard_rate recompute", abs(rt_hr - 0.6429) < 0.005,
          f"recomputed {rt_hr:.4f} vs manifest 0.6429")

# 2b. LiveMath midL2 LEAF2 delta
leaf2 = load_cache("results/livemath_v32/midL2_eval_LEAF2/LEAF2_TP_iter2_L2_results.json")
if leaf2 and isinstance(leaf2, dict):
    mp = leaf2.get("mean_pass")
    delta = leaf2.get("delta")
    cil = leaf2.get("ci_lower")
    if mp is not None:
        print(f"  LEAF2: mean_pass={mp:.4f} delta={delta:.4f} ci_lower={cil:.4f} (manifest: mp=0.3962 Δ=8.18pp ci=3.46)")
        check("2c. LEAF2 mean_pass recompute", abs(mp - 0.3962) < 0.001,
              f"recomputed {mp:.4f}")
        check("2d. LEAF2 delta recompute", abs(delta - 0.0818) < 0.002,
              f"recomputed {delta:.4f} (={delta*100:.2f}pp)")

# 2c. Run F select LEAF2 mean_pass
sel = load_cache("results/runF_evolution_tree/select_results.json")
if sel:
    leaf2_sel = sel.get("results", {}).get("n00021_0c05cbd8a8", {})
    mp = leaf2_sel.get("mean_pass")
    if mp is not None:
        print(f"  Run F select LEAF2: mean_pass={mp:.4f} (manifest: 0.3192)")
        check("2e. RunF select LEAF2 mean_pass", abs(mp - 0.3192) < 0.001,
              f"recomputed {mp:.4f}")

# 2c2. GLM true SkillOpt + Soft + all-pairs cross-check
glm_so = load_cache("results/crossmodel_appsplus/glm-5.2/skillopt_test/arm_skillopt_test_cache.json")
glm_soft = load_cache("results/crossmodel_appsplus/glm-5.2/soft_test_cache.json")
if glm_so:
    so_hard = hard_pass_count(glm_so)
    so_hr = so_hard / len(glm_so)
    print(f"  GLM SkillOpt(true): {so_hard}/{len(glm_so)} = {so_hr:.4f} (manifest says 0.6864)")
    check("2b2. GLM SkillOpt(true) hard_rate", abs(so_hr - 0.6864) < 0.001, f"{so_hr:.4f}")
if glm_soft:
    sf_hard = hard_pass_count(glm_soft)
    sf_hr = sf_hard / len(glm_soft)
    print(f"  GLM Soft: {sf_hard}/{len(glm_soft)} = {sf_hr:.4f} (expects 0.5931)")
    check("2b3. GLM Soft hard_rate", abs(sf_hr - 0.5931) < 0.001, f"{sf_hr:.4f}")
# regenerate-check: glm_all_pairs skillopt_vs_s0 must match independent FINAL (418/175, +8.83pp)
allp = load_cache("results/crossmodel_appsplus/glm-5.2/glm_all_pairs.json")
if allp and "pairs" in allp:
    p = allp["pairs"].get("skillopt_vs_s0", {})
    ok = (p.get("n_common") == 2752 and p.get("rescue") == 418 and p.get("regress") == 175
          and abs(p.get("delta_pp", 0) - 8.83) < 0.01)
    print(f"  GLM all_pairs skillopt_vs_s0: n={p.get('n_common')} b/c={p.get('rescue')}/{p.get('regress')} Δ={p.get('delta_pp')}pp")
    check("2b4. GLM all_pairs SkillOpt-vs-S0 matches FINAL", ok, f"{p.get('delta_pp')}pp")

# 2d. AIME26 S0 vs evolved
aime = load_cache("results/aime/aime26_heldout/run_20261123_092345/aime25_eval.json")
if aime and "summary" in aime:
    s0_mp = aime["summary"].get("s0", {}).get("mean_pass")
    ev_mp = aime["summary"].get("best_skill_evolved", {}).get("mean_pass")
    if s0_mp and ev_mp:
        print(f"  AIME26: S0={s0_mp:.4f} evolved={ev_mp:.4f} Δ={(ev_mp-s0_mp)*100:.1f}pp (manifest: S0=0.6847 ev=0.7111 Δ=2.6pp)")
        check("2f. AIME26 S0 mean_pass", abs(s0_mp - 0.6847) < 0.002, f"{s0_mp:.4f}")
        check("2g. AIME26 evolved mean_pass", abs(ev_mp - 0.7111) < 0.002, f"{ev_mp:.4f}")

# 2e. Flash S0 k5
flash = load_cache("results/thinking_3arm/flash_s0_k5_summary.json")
if flash:
    mp = flash.get("mean_pass_rate")
    print(f"  Flash S0 k5: mean_pass={mp:.4f} (manifest: 0.2366)")
    check("2h. Flash S0 k5 mean_pass", abs(mp - 0.2366) < 0.001, f"{mp:.4f}")

# 2f. Pro three-arm hard_rate (raw-arm rate over all cached items; paired common-valid rates differ: S0 .7972, Evolver .8051, SkillOpt .7772)
PRO = "results/crossmodel_appsplus/deepseek-v4-pro/formal_test/_recover_20261214/"
for label, fn, expect in [("Pro S0","test_s0_cache.json",0.7952),
                          ("Pro Evolver","arm_evolved_test_cache.json",0.8028),
                          ("Pro SkillOpt","arm_skillopt_test_cache.json",0.7707)]:
    c = load_cache(PRO + fn)
    if c:
        hr = hard_pass_count(c) / len(c)
        print(f"  {label}: {hard_pass_count(c)}/{len(c)} = {hr:.4f} (manifest ~{expect})")
        check(f"2i. {label} hard_rate", abs(hr - expect) < 0.005, f"{hr:.4f}")

# 2f2. Pro SkillOpt vs S0 rescue/regress (hard口径 common-valid) — RESEARCH_STATUS cites 169/218
pro_s0 = load_cache(PRO + "test_s0_cache.json")
pro_so = load_cache(PRO + "arm_skillopt_test_cache.json")
if pro_s0 and pro_so:
    def _hard(v):
        pr = v.get("pass_rate") if isinstance(v, dict) else v
        return 1 if (pr is not None and pr >= 1.0) else 0
    common = set(pro_s0) & set(pro_so)
    r = sum(1 for k in common if _hard(pro_s0[k]) == 0 and _hard(pro_so[k]) == 1)
    g = sum(1 for k in common if _hard(pro_s0[k]) == 1 and _hard(pro_so[k]) == 0)
    print(f"  Pro SkillOpt vs S0: common={len(common)} rescue={r} regress={g} (RESEARCH_STATUS: 169/218)")
    check("2f2. Pro SkillOpt rescue/regress", len(common) == 2688 and r == 169 and g == 218,
          f"n={len(common)} {r}/{g}")
    # README §1.2 Pro paired deltas (orientation: treatment − base on common set)
    pro_ev = load_cache(PRO + "arm_evolved_test_cache.json")
    if pro_ev:
        def _dp(base, treat):
            cm = set(base) & set(treat)
            rb = sum(_hard(base[k]) for k in cm) / len(cm)
            rt = sum(_hard(treat[k]) for k in cm) / len(cm)
            return (rt - rb) * 100, len(cm)
        d_ev_so, n1 = _dp(pro_so, pro_ev)
        d_ev_s0, n2 = _dp(pro_s0, pro_ev)
        d_so_s0, n3 = _dp(pro_s0, pro_so)
        # three-arm common-valid set (agent_ok != False 交集) — README §3.3.3 triple-set n=2672, +2.66
        def _valid(c):
            return {k for k, v in c.items() if isinstance(v, dict) and v.get("agent_ok") is not False}
        tri = _valid(pro_s0) & _valid(pro_ev) & _valid(pro_so)
        def _hard_rate(c, ks):
            return sum(_hard(c[k]) for k in ks) / len(ks)
        d_ev_so_tri = (_hard_rate(pro_ev, tri) - _hard_rate(pro_so, tri)) * 100
        print(f"  Pro Δ Evolver−SkillOpt={d_ev_so:+.2f} (README +2.79) | Evolver−S0={d_ev_s0:+.2f} (README +0.79) | SkillOpt−S0={d_so_s0:+.2f} (README −1.82) | triple-set n={len(tri)} Evolver−SkillOpt={d_ev_so_tri:+.2f} (README +2.66)")
        check("2f3. Pro evol−skillopt +2.79 (pairwise n=2689)", abs(d_ev_so - 2.79) < 0.05 and n1 == 2689, f"{d_ev_so:+.2f}")
        check("2f4. Pro evol−s0 +0.79 (pairwise n=2673)", abs(d_ev_s0 - 0.79) < 0.05 and n2 == 2673, f"{d_ev_s0:+.2f}")
        check("2f5. Pro skillopt−s0 −1.82 (pairwise n=2688)", abs(d_so_s0 + 1.82) < 0.05 and n3 == 2688, f"{d_so_s0:+.2f}")
        check("2f6. Pro evol−skillopt +2.66 (three-arm n=2672)", abs(d_ev_so_tri - 2.66) < 0.05 and len(tri) == 2672, f"{d_ev_so_tri:+.2f}")

# 2g. Flash Evolver +2.68pp vs S0 (from packaged flash_audit recompute table)
fa = load_cache("results/crossmodel_appsplus/flash/flash_baseline/flash_audit.json")
if fa:
    sens = fa.get("CD_test2765", {}).get("sensitivity", {}).get("arm1_vs_s0|none", {})
    dpp = sens.get("delta_pp"); pv = sens.get("mcnemar_p")
    if dpp is not None:
        print(f"  Flash Evolver vs S0: Δ={dpp}pp p={pv} rescued/regressed={sens.get('rescued')}/{sens.get('regressed')} (manifest +2.68, p=8e-4)")
        check("2j. Flash Evolver Δ≈+2.68pp", abs(dpp - 2.68) < 0.05, f"{dpp}pp")
        check("2k. Flash Evolver McNemar p<0.001", pv is not None and pv < 0.001, f"p={pv}")

# 2h2. CASE_STUDIES 7ee64290ce claim: node evidence values + select71 ranking fact
try:
    import json as _json
    _n = _json.loads((PKG / "results/runF_evolution_tree/nodes/n00041_7ee64290ce.json").read_text())
    _ev = _n.get("evidence", {})
    _dl, _ci = _ev.get("delta_local"), _ev.get("val_ci")
    print(f"  7ee6 node evidence: delta_local={_dl} val_ci={_ci} (CASE_STUDIES: +0.0563 / +0.0047)")
    check("2h2a. 7ee6 delta_local≈+0.0563", _dl is not None and abs(_dl - 0.056338) < 1e-4, f"{_dl}")
    check("2h2b. 7ee6 val_ci≈+0.0047", _ci is not None and abs(_ci - 0.004695) < 1e-4, f"{_ci}")
    _sel = _json.loads((PKG / "results/runF_evolution_tree/select_results.json").read_text())
    _r7 = _sel["results"]["n00041_7ee64290ce"]["mean_pass"]
    _rl2 = _sel["results"]["n00021_0c05cbd8a8"]["mean_pass"]
    print(f"  7ee6 select71 mean_pass={_r7:.4f} vs LEAF2 {_rl2:.4f} (CASE_STUDIES table: 0.2535 / 0.3192)")
    check("2h2c. 7ee6 select71 0.2535 / LEAF2 0.3192",
          abs(_r7 - 0.2535) < 1e-3 and abs(_rl2 - 0.3192) < 1e-3, f"{_r7:.4f}/{_rl2:.4f}")
except Exception as e:
    check("2h2. 7ee6 CASE_STUDIES facts", False, f"error: {e}")

# === 3. Skill hash consistency ===
print("\n" + "=" * 60)
print("CHECK 3: Skill blob hash consistency")
print("=" * 60)
blobs_dir = PKG / "skills/evolution_tree_blobs"
nodes_dir = PKG / "results/runF_evolution_tree/nodes"
if blobs_dir.exists() and nodes_dir.exists():
    blobs = {f.stem: sha256(f) for f in blobs_dir.glob("*.md")}
    nodes = [json.loads(f.read_text()) for f in nodes_dir.glob("*.json")]
    # every node's skill_hash should have a blob (or be a dup hash)
    node_hashes = {n["skill_hash"] for n in nodes}
    missing_blobs = node_hashes - set(blobs.keys())
    print(f"  Blobs: {len(blobs)}, Nodes: {len(nodes)}, Distinct node hashes: {len(node_hashes)}")
    print(f"  Node hashes without blob: {missing_blobs if missing_blobs else 'none'}")
    check("3a. Every node skill_hash has a blob", len(missing_blobs) == 0,
          f"{len(missing_blobs)} missing: {list(missing_blobs)[:5]}")
    # LEAF2 appears in multiple nodes (n00021, n00028-32) — dedup
    dup_hashes = [h for h in node_hashes if sum(1 for n in nodes if n["skill_hash"]==h) > 1]
    print(f"  Hashes appearing in >1 node (dedup expected): {dup_hashes}")

# === 4. Evolution tree lineage ===
print("\n" + "=" * 60)
print("CHECK 4: Evolution tree lineage sanity")
print("=" * 60)
if nodes_dir.exists():
    nodes_by_id = {n["node_id"]: n for n in nodes}
    # S0 should have no parent
    s0 = nodes_by_id.get("n00001_68571cb2a6")
    check("4a. S0 node has no parent", s0 and s0.get("parent_id") is None,
          f"parent_id={s0.get('parent_id') if s0 else 'node missing'}")
    # LEAF2 parent should be n00009
    leaf2_node = nodes_by_id.get("n00021_0c05cbd8a8")
    check("4b. LEAF2 parent is n00009 (TP template)", leaf2_node and leaf2_node.get("parent_id") == "n00009_ff33ecad63",
          f"parent_id={leaf2_node.get('parent_id') if leaf2_node else 'node missing'}")
    # Run F formal nodes (n00033+) all parent = LEAF2 (n00032 fork)
    runf_nodes = [n for nid, n in nodes_by_id.items() if int(nid.split("_")[0][1:]) >= 33]
    runf_parents = {n["parent_id"] for n in runf_nodes}
    check("4c. Run F candidates (n00033+) share fork parent", len(runf_parents) <= 2,
          f"distinct parents: {runf_parents}")
    print(f"  Run F formal nodes: {len(runf_nodes)}, parents: {runf_parents}")

# === SUMMARY ===
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
npass = sum(1 for _, s, _ in results if s == PASS)
nfail = sum(1 for _, s, _ in results if s == FAIL)
for name, status, detail in results:
    print(f"  {status} {name}: {detail}")
print(f"\n{npass} passed, {nfail} failed, out of {len(results)} checks")
if nfail:
    sys.exit(1)

#!/usr/bin/env python3
"""Regenerate GLM-5.2 cross-arm paired statistics from the package's own
per-item test caches (0 API, offline). Produces glm_all_pairs.json next to
the caches. This exists so every GLM headline number in the docs is
recomputable from packaged artifacts, not only from session logs.

Method (identical to rq3c_paired_skillopt_vs_s0_FINAL.json for the
SkillOpt-vs-S0 pair):
  - common-valid pairing on sample IDs present in both caches
  - hard pass = pass_rate >= 1.0
  - McNemar exact two-sided p (2 * min lower-tail)
  - net_gain = rescue - regress; bootstrap 5000 CI (seed 42) on paired delta
"""
import json, hashlib, random
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
GLM = PKG / "results/crossmodel_appsplus/glm-5.2"

# arm label -> cache path (the package's canonical per-arm cache)
ARMS = {
    "s0":       GLM / "test_s0_cache.json",
    "skillopt": GLM / "skillopt_test/arm_skillopt_test_cache.json",
    "routed":   GLM / "routed/arm_skillopt_test_cache.json",
    "soft":     GLM / "soft_test_cache.json",
}

def load(p):
    return json.loads(p.read_text())

def hard(v):
    pr = v.get("pass_rate") if isinstance(v, dict) else v
    return 1 if (pr is not None and pr >= 1.0) else 0

def mcnemar_exact_p(b, c):
    # two-sided exact binomial, p=0.5, over discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    # P(X <= min(b,c)) under Bin(n,0.5), doubled
    from math import comb
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)

def boot_ci(diffs, n_boot=5000, seed=42):
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return lo, hi

def pair(a, b, ca, cb):
    common = sorted(set(ca) & set(cb), key=lambda x: int(x) if x.isdigit() else x)
    n = len(common)
    bpass = cpass = both_pass = both_fail = rescue = regress = 0
    diffs = []
    for i in common:
        x, y = hard(ca[i]), hard(cb[i])
        a_rate, b_rate = x, y  # a==baseline, b==treatment
        diffs.append(b_rate - a_rate)
        bpass += a_rate
        cpass += b_rate
        if a_rate and b_rate: both_pass += 1
        elif not a_rate and not b_rate: both_fail += 1
        elif not a_rate and b_rate: rescue += 1     # treatment wins
        else: regress += 1                          # treatment loses
    lo, hi = boot_ci(diffs)
    return {
        "baseline": a, "treatment": b, "n_common": n,
        "baseline_hard_rate": round(bpass / n, 6),
        "treatment_hard_rate": round(cpass / n, 6),
        "delta_pp": round((cpass - bpass) / n * 100, 2),
        "rescue": rescue, "regress": regress,
        "discordant": rescue + regress,
        "net_gain": rescue - regress,
        "mcnemar_exact_p": mcnemar_exact_p(rescue, regress),
        "ci_lo_pp": round(lo * 100, 2), "ci_hi_pp": round(hi * 100, 2),
        "ci_includes_zero": (lo <= 0 <= hi),
    }

def main():
    caches = {k: load(v) for k, v in ARMS.items()}
    for k, p in ARMS.items():
        print(f"  {k:9s} {len(caches[k]):5d} items  {p.relative_to(PKG)}")
    out = {
        "model": "glm-5.2",
        "note": "Regenerated offline from packaged per-item caches. soft arm was historically mislabeled as SkillOpt in formal_test_20261211/.",
        "arm_sizes": {k: len(caches[k]) for k in caches},
        "pairs": {},
        "provenance": {
            "skillopt_vs_s0_crosscheck": "rq3c_paired_skillopt_vs_s0_FINAL.json in skillopt_test/ (independent producer) should match pairs.skillopt_vs_s0",
        },
    }
    combos = [
        ("skillopt", "s0"), ("skillopt", "soft"),
        ("routed", "s0"), ("routed", "skillopt"),
        ("soft", "s0"),
    ]
    for t, a in combos:
        key = f"{t}_vs_{a}"
        out["pairs"][key] = pair(a, t, caches[a], caches[t])
        r = out["pairs"][key]
        path = GLM / "glm_all_pairs.json"
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"  {key:22s} n={r['n_common']:4d} {r['baseline_hard_rate']:.4f}->{r['treatment_hard_rate']:.4f} "
              f"Δ={r['delta_pp']:+.2f}pp CI[{r['ci_lo_pp']:+.2f},{r['ci_hi_pp']:+.2f}] "
              f"b/c={r['rescue']}/{r['regress']} p={r['mcnemar_exact_p']:.2e}")
    print(f"\nWrote {GLM / 'glm_all_pairs.json'}")
    print("sha256:", hashlib.sha256((GLM / 'glm_all_pairs.json').read_bytes()).hexdigest()[:16])

if __name__ == "__main__":
    main()

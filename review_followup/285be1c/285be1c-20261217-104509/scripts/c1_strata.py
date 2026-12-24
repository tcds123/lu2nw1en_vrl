"""C1: recompute six-arm common set & strata from raw caches + archive test items (no audit.json reliance)."""
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = (HERE / "../../../..").resolve()
A = ROOT / "for_review/results/crossmodel_appsplus"
P = A / "deepseek-v4-pro/formal_test/_recover_20261214"


def load(p):
    return json.load(open(p))


def main():
    caches = {
        "glm_s0": load(A / "glm-5.2/test_s0_cache.json"),
        "glm_skillopt": load(A / "glm-5.2/skillopt_test/arm_skillopt_test_cache.json"),
        "glm_routed": load(A / "glm-5.2/routed/arm_skillopt_test_cache.json"),
        "pro_s0": load(P / "test_s0_cache.json"),
        "pro_skillopt": load(P / "arm_skillopt_test_cache.json"),
        "pro_evolved": load(P / "arm_evolved_test_cache.json"),
    }
    joint = set.intersection(*(set(v) for v in caches.values()))
    items = {str(x["id"]): x for x in load(ROOT / "for_review/archive/20261202/data/appsplus_seed42/test/items.json")}
    strata = {"strings": set(), "other": set()}
    for q in joint:
        s = json.loads(items[q]["test_code"])["stdin"]
        strata["strings" if all(isinstance(z, str) for z in s) else "other"].add(q)

    def hard(c, q):
        return int(c[q]["pass_rate"] >= 1)

    out = {"joint_n": len(joint), "strata_n": {k: len(v) for k, v in strata.items()}}
    for tag, qs in strata.items():
        b = {"n": len(qs)}
        for m in ("glm", "pro"):
            s0 = caches[m + "_s0"]
            sk = caches[m + "_skillopt"]
            alt = caches[m + ("_routed" if m == "glm" else "_evolved")]
            s0fail = sum(1 for q in qs if not hard(s0, q))
            s0pass = sum(1 for q in qs if hard(s0, q))
            def stat(c):
                w = sum(1 for q in qs if hard(c, q) > hard(s0, q))
                l = sum(1 for q in qs if hard(c, q) < hard(s0, q))
                return {"res": w, "reg": l, "net": w - l,
                        "rescue_rate": round(w / s0fail, 4) if s0fail else None,
                        "regress_rate": round(l / s0pass, 4) if s0pass else None}
            b[m] = {"s0_base": s0pass, "skillopt": stat(sk), "alt": stat(alt)}
        out[tag] = b
    # mechanism buckets on string stratum regressions (SkillOpt vs S0)
    def bucket(fr):
        fr = fr or ""
        if "NameError: name 'Solution'" in fr: return "entry_missing_nameerror_Solution"
        if "NameError" in fr: return "nameerror_other"
        if "stdout mismatch" in fr: return "stdout_mismatch"
        if "nonzero returncode" in fr: return "nonzero_returncode"
        if "Timeout" in fr or "timeout" in fr: return "timeout"
        if "RuntimeError" in fr: return "runtime_error_other"
        if "no parseable" in fr: return "no_parseable_output"
        return "other"
    for m in ("glm", "pro"):
        s0, sk = caches[m + "_s0"], caches[m + "_skillopt"]
        regs = [q for q in strata["strings"] if hard(s0, q) and not hard(sk, q)]
        out[f"{m}_string_regressions_vs_s0"] = {"n": len(regs), "buckets": dict(Counter(bucket(sk[q].get("fail_reason")) for q in regs))}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

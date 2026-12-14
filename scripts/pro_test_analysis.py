#!/usr/bin/env python3
"""Pro 正式 Test 三方法配对分析 (2026-12-11, 0 API)。

S₀ vs SkillOpt vs Evolver Iter3, 逐题 test cache 配对:
  - 共同有效集合: S₀/arm 两边 agent_ok=True 且有
  - 各 arm 通过率 (hard=1 & agent_ok)
  - 配对净增益 = mean(arm_hard - s0_hard)
  - 配对 bootstrap 95% CI (1e4 重采样, seed42)
  - McNemar 检验 (rescue b / regress c; exact binomial 双侧) — 用户要求
  - rescue / regress 逐题翻转
  - 连续口径 (pass_rate meanΔ, 若有)
  - 缺失敏感性: arm 覆盖 vs S₀ 覆盖差

S₀ 主基线: test_s0_cache_rebuilt_20261211.json (2728, 从 calls 重建真实评分)
交叉校验: 原 test_s0_cache.json (2694) — 二基线结果一致性。
**不混 val 的 soft_net/routed_delta 口径 (那是 val); test pass rate 单列。**
"""
import json, os, random
from statistics import mean

OUT = "outputs/rq3/deepseek-v4-pro/formal_test_20261211"
S0_MAIN = "outputs/rq3/deepseek-v4-pro/test_s0_cache_rebuilt_20261211.json"
S0_XCHK = f"{OUT}/test_s0_cache.json"  # symlink -> 原 2694
ARMS = {
    "skillopt":     ("4b054c26ba70484b", f"{OUT}/arm_skillopt_test_cache.json"),
    "evolver_iter3":("06ed548f7126c46b", f"{OUT}/arm_evolved_test_cache.json"),
}

def load(p):
    return json.load(open(p, encoding="utf-8"))

def hard(v):
    return 1 if (v.get("hard") == 1 and v.get("agent_ok", True)) else 0

def bootstrap_diff(diffs, n=10000, seed=42):
    rng = random.Random(seed); N = len(diffs); bs = []
    for _ in range(n):
        s = 0
        for _ in range(N):
            s += diffs[rng.randrange(N)]
        bs.append(s / N)
    bs.sort()
    return bs[int(0.025 * n)], bs[int(0.975 * n)]

def mcnemar_exact(b, c):
    # b = arm1 & s0=0 (rescue), c = arm0 & s0=1 (regress)
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # 双侧 exact binomial p = 2*P(X<=k) capped at 1
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)

def analyze(s0_path, tag):
    s0 = load(s0_path)
    s0_by = {str(k): v for k, v in s0.items()}
    if not os.path.exists(s0_path):
        print(f"[{tag}] MISSING S0 {s0_path}"); return
    print(f"\n########## {tag}: S0={s0_path} ({len(s0_by)} items) ##########")
    for arm, (md5, path) in ARMS.items():
        if not os.path.exists(path):
            print(f"\n[{arm}] MISSING {path} (臂未完成?)"); continue
        ca = load(path)
        ca_by = {str(k): v for k, v in ca.items()}
        common = [k for k in s0_by if k in ca_by
                  and s0_by[k].get("agent_ok", True) and ca_by[k].get("agent_ok", True)]
        n = len(common)
        if n == 0:
            print(f"\n[{arm}] common=0"); continue
        ds = [hard(ca_by[k]) - hard(s0_by[k]) for k in common]
        b = sum(1 for k in common if hard(s0_by[k]) == 0 and hard(ca_by[k]) == 1)
        c = sum(1 for k in common if hard(s0_by[k]) == 1 and hard(ca_by[k]) == 0)
        s0r = sum(hard(s0_by[k]) for k in common) / n
        ar = sum(hard(ca_by[k]) for k in common) / n
        lo, hi = bootstrap_diff(ds)
        p = mcnemar_exact(b, c)
        # 缺失敏感性
        arm_only = len([k for k in ca_by if k not in s0_by])
        s0_only = len([k for k in s0_by if k not in ca_by])
        print(f"\n=== {arm} (skill md5 {md5}) ===")
        print(f"  S0_items={len(s0_by)} arm_items={len(ca_by)} common_valid={n}")
        print(f"  missing: S0-only={s0_only} arm-only={arm_only}")
        print(f"  S0 pass={s0r:.4f}  arm pass={ar:.4f}  delta={ar-s0r:+.4f}")
        print(f"  paired net={sum(ds):+d} ({mean(ds):+.4f})  CI95=[{lo:+.4f},{hi:+.4f}] "
              f"{'SIG' if (lo > 0 or hi < 0) else 'n.s.'}")
        print(f"  rescue(b)={b} regress(c)={c}  McNemar exact p={p:.4g} "
              f"{'SIG' if p < 0.05 else 'n.s.'}")
        fr = [k for k in common if isinstance(s0_by[k].get("pass_rate"), (int, float))
              and isinstance(ca_by[k].get("pass_rate"), (int, float))]
        if fr:
            cdiff = [ca_by[k]["pass_rate"] - s0_by[k]["pass_rate"] for k in fr]
            clo, chi = bootstrap_diff(cdiff)
            print(f"  [连续口径] n={len(fr)} meanΔ={mean(cdiff):+.4f} CI95=[{clo:+.4f},{chi:+.4f}]")

if __name__ == "__main__":
    analyze(S0_MAIN, "MAIN(rebuilt 2728)")
    if os.path.exists(S0_XCHK):
        analyze(S0_XCHK, "XCHK(orig 2694)")

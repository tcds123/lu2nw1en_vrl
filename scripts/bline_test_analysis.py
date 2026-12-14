#!/usr/bin/env python3
"""GLM B 线正式 Test 配对分析 (2026-12-11)。

读 S₀ + Soft/Routed committed Skill 的逐题 test cache, 在共同有效集合
(s0 & arm 两边 agent_ok=True) 上算:
  - 各 arm 通过率 (hard=1 比例)
  - 配对净增益 = mean(arm_hard - s0_hard)
  - 配对 bootstrap 95% CI (逐题差分, 1e4 重采样)
  - 真实 rescue / regress (逐题 s0_hard→arm_hard 翻转)
  - 若存在 fractional pass_rate: 另报连续口径的配对均值差 (注明口径)

对 soft_net / routed_delta (val 口径) 与 test pass rate **不混比**, 仅并列陈述。
"""
import json, sys, random
from statistics import mean

OUT = "outputs/rq3/glm-5.2/formal_test_20261211"
S0 = f"{OUT}/test_s0_cache.json"
CACHES = {
    "soft_iter2":  ("b55b174ccb84e3df", f"{OUT}/arm_skillopt_test_cache.json"),  # 先跑的那臂, 默认名
    "routed_iter3": ("21ea76e3fdc69ebb", f"{OUT}/arm_routed_test_cache.json"),
}
# 注: 两臂都用 --arm skillopt 跑会撞同一 cache 名 -> chain 脚本里 routed 需改名或分目录。
# 本脚本支持按实际文件名覆盖:
import os
if os.path.exists(f"{OUT}/arm_skillopt_test_cache.json") and os.path.exists(f"{OUT}/arm_routed_test_cache.json"):
    CACHES["soft_iter2"] = ("b55b174ccb84e3df", f"{OUT}/arm_skillopt_test_cache.json")
elif os.path.exists(f"{OUT}/routed/arm_skillopt_test_cache.json"):
    CACHES["soft_iter2"] = ("b55b174ccb84e3df", f"{OUT}/arm_skillopt_test_cache.json")
    CACHES["routed_iter3"] = ("21ea76e3fdc69ebb", f"{OUT}/routed/arm_skillopt_test_cache.json")

def load(p):
    return json.load(open(p, encoding="utf-8"))

def hard(v):
    # 通过判定: hard==1 且 agent_ok
    return 1 if (v.get("hard") == 1 and v.get("agent_ok", True)) else 0

def bootstrap_diff(diffs, n=10000, seed=42):
    rng = random.Random(seed)
    N = len(diffs)
    bs = []
    for _ in range(n):
        s = 0
        for _ in range(N):
            s += diffs[rng.randrange(N)]
        bs.append(s / N)
    bs.sort()
    lo = bs[int(0.025 * n)]
    hi = bs[int(0.975 * n)]
    return lo, hi

s0 = load(S0)
s0_by = {str(k): v for k, v in s0.items()}

for arm, (md5, path) in CACHES.items():
    if not os.path.exists(path):
        print(f"[{arm}] MISSING {path}"); continue
    ca = load(path)
    ca_by = {str(k): v for k, v in ca.items()}
    # 共同有效集合: 两边 agent_ok=True 且都有
    common = [k for k in s0_by if k in ca_by
              and s0_by[k].get("agent_ok", True) and ca_by[k].get("agent_ok", True)]
    n = len(common)
    ds = [hard(ca_by[k]) - hard(s0_by[k]) for k in common]
    res = sum(1 for k in common if hard(s0_by[k]) == 0 and hard(ca_by[k]) == 1)
    reg = sum(1 for k in common if hard(s0_by[k]) == 1 and hard(ca_by[k]) == 0)
    net = sum(ds)
    s0r = sum(hard(s0_by[k]) for k in common) / n
    ar  = sum(hard(ca_by[k]) for k in common) / n
    lo, hi = bootstrap_diff(ds)
    print(f"\n=== {arm} (skill md5 {md5}) ===")
    print(f"  cache entries={len(ca_by)}  common_valid={n}")
    print(f"  S0 pass={s0r:.4f}  arm pass={ar:.4f}  delta={ar-s0r:+.4f}")
    print(f"  paired net={net:+d} ({net/n:+.4f})  CI95=[{lo:+.4f}, {hi:+.4f}]  {'SIG' if (lo>0 or hi<0) else 'n.s.'}")
    print(f"  rescue(s0=0->1)={res}  regress(s0=1->0)={reg}")
    # fractional 连续口径 (若存在)
    fr = [k for k in common if isinstance(s0_by[k].get("pass_rate"),(int,float)) and isinstance(ca_by[k].get("pass_rate"),(int,float))]
    if fr:
        cdiff = [ca_by[k]["pass_rate"] - s0_by[k]["pass_rate"] for k in fr]
        clo, chi = bootstrap_diff(cdiff)
        print(f"  [连续口径] n={len(fr)} meanΔ={mean(cdiff):+.4f} CI95=[{clo:+.4f},{chi:+.4f}]")

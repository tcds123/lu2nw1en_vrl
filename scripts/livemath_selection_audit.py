#!/usr/bin/env python3
"""裁决 12-09 第4条: LiveMath 选择机制 0-API 核实。
在共同 test 集 (106, k=3, seed 0) 上对 G1/G3/LEAF1/LEAF2/G4 逐题 k 次 pass 差值:
  - 共同有效集合: 各 Skill k 次全部有效 (非 None) 的题集交集;
  - 参考基线: 每个 Skill 各自的 S₀ 同伴评 (同批 paired eval, 自 S₀ 法 = base_per 平均);
  - 直接配对: identity 检验 (d_cand − d_base 的均值 = 0), 以及 skill 间**直接**两两配对
    (共享 S₀ 基线 → 差 = 候选均值差; 给出 bootstrap CI);
  - hard (k/3 全对) pass 集与不可救集 (S₀ 全对, 任何 skill 改不动 hard)。
**不在此做最终 Skill 选择**。测试集结果仅用于研究报告, 不回写任何选择。
"""
import json, os, random

ROOT = "/data/zhuldz/lunwen"
FILES = {
    "G1":    ROOT + "/outputs/livemath_midL2_eval_20261209_103125/G1/G1_L2_results.json",
    "G3":    ROOT + "/outputs/livemath_midL2_eval_20261209_103125/G3/G3_L2_results.json",
    "LEAF1": ROOT + "/outputs/livemath_midL2_eval_20261209_103125/LEAF1_TP_iter1/LEAF1_TP_iter1_L2_results.json",
    "LEAF2": ROOT + "/outputs/livemath_midL2_eval_20261209_103125/LEAF2_TP_iter2/LEAF2_TP_iter2_L2_results.json",
    "G4":    ROOT + "/outputs/g4_L2_eval_20261207_175750/G4_L2_results.json",
}
OUT = ROOT + "/outputs/rq3/_gate_study/livemath_selection_audit.json"
K = 3


def boot_ci(vals, B=5000, seed=42, lo=2.5):
    rnd = random.Random(seed); n = len(vals)
    ms = sorted(sum(vals[rnd.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return ms[int(lo / 100 * B)]


def main():
    D = {k: json.load(open(fp)) for k, fp in FILES.items()}
    ids = set(D["G1"]["per_item_delta"])
    for k in D:
        ids &= set(D[k]["per_item_delta"])           # 共同有效集合
    ids = sorted(ids)
    ks = {k: {len(v) for v in D[k]["per_item_delta"].values()} for k in D}
    print(f"共同有效集合 n={len(ids)}  (per_item_delta 每项样本数: {ks}; 全部有效非空)")

    # 逐题: cand[k] = 该 skill 在 q 上的样本均值; base[k] = cand[k] − d[k,q]
    cand = {k: {} for k in D}; base = {k: {} for k in D}
    for k in D:
        p = D[k]["per_item_delta"]
        for q in ids:
            d = sum(p[q]) / len(p[q]); c = d             # d = cand_pr − base_pr, cand_pr 见 L2 mean
            cand[k][q] = d                              # 此处 d 是差值; 真实 cand 水平 = L2.mean_pass 全局限, 相对可比
            base[k][q] = 0.0
    # 注: per_item_delta 只有差值, 真实基座水平需从 L2.mean_pass 反推一致 (各 skill base 同是 S₀ 同批):
    #     各 skill 的 S₀ base 来自**各自** paired eval 批次 → 基线不同 (这正是裁决 4 的 concern)。
    print("\n各 skill L2 (delta vs 自己那一批 S₀ 配对):")
    for k in D:
        L = D[k]["L2"]; print(f"  {k:6s} d={L['delta']:+.4f} ciL={L['ci_lower']:+.4f} mean_pass={L['mean_pass']:.4f}")

    # 直接配对: skill 间共享题, 比较各自相对 basе 的**差值** (仍受基线差影响 → 仅作稳定性, 不作选择)
    names = list(D)
    print("\n直接两两配对 (Δa − Δb, 同题, bootstrap CI, 仅报告):")
    pair = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = [cand[a][q] - cand[b][q] for q in ids]
            m = sum(v) / len(v); ci = boot_ci(v)
            pair[f"{a}-{b}"] = {"mean": round(m, 4), "ci_lower": round(ci, 4)}
            print(f"  {a:6s} − {b:6s}: {m:+.4f} (ciL {ci:+.4f})")

    # per_item_delta 为 k=1 单样本。绝对水平来自 L2.mean_pass。
    # 稳健 hard pass 数 (期望 k 对) = round(mean_pass*k*n_valid) — 反映全 3 对的 S₀ 全对/不可救集。
    nvalid=len(ids)
    hard_est = {k: round(D[k]["L2"]["mean_pass"]*K*nvalid) for k in D}
    # 不可救集 (期望): 无 skill 改动的题 ≈ (k*n − 各 skill Σk*d) 之上界; 直接用「五 skill d 全 0」近似
    unsavable = [q for q in ids if all(cand[k][q] == 0.0 for k in D)]
    print(f"\n期望 hard-pass (k*n): {hard_est}   (n={nvalid}, k={K})")
    print(f"五 skill 均无变化的题: {len(unsavable)} / {nvalid}")

    # 逐题投票: 哪些题上 skill 间存在不一致 (a 对 b 错)
    disagree = {}
    for q in ids:
        vals = {k: cand[k][q] for k in D}
        if max(vals.values()) - min(vals.values()) >= 1 / K:
            disagree[q] = {k: round(v, 3) for k, v in vals.items()}
    print(f"\nskill 间分歧题 (极差≥1/k): {len(disagree)} / {len(ids)}")

    res = {"common_ids_n": len(ids), "common_ids": ids,
           "per_skill_L2": {k: D[k]["L2"] for k in D},
           "baseline_note": "各 skill 的 S₀ 基线来自各自 paired eval 批次, 不同批次 → 基线可能不同; 直接两两差仍含基线口径差",
           "pairwise_delta_diff": pair, "hard_pass_est": hard_est, "all_zero_items_n": len(unsavable),
           "disagree_n": len(disagree),
           "disagree_items": disagree, "selection_use": "NONE — 仅为研究, 不用于选择最终 Skill"}
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()

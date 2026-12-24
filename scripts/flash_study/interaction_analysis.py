#!/usr/bin/env python3
"""Thinking ON/OFF × 三臂 交互效应分析.
读 Phase B (ON) + Phase B2 (OFF) 产物, 量化:
  1. Thinking 对 S₀/SkillOpt/Evolver 各臂的增益 (ON - OFF)
  2. 两种优化方法相对 S₀ 的收益变化 (ON vs OFF 下 SkillOpt-S₀ / Evolver-S₀)
  3. Meta/Non-Meta 分解 (收益来源是否随 Thinking 变化)
Usage: python3 scripts/flash_study/interaction_analysis.py
"""
from __future__ import annotations
import json, os, sys, random
from collections import defaultdict

sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

ARMS = ["S0", "SkillOpt", "Evolver"]
META_TEXT = "one of the remaining options is correct, but a stronger result can be proven"


def load_rows(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def bootstrap_ci_lower(deltas, n_boot=10000, seed=42):
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0, 0
    mean = sum(deltas) / n
    if n == 1:
        return mean, mean, n
    rng = random.Random(seed)
    lowers = []
    for _ in range(n_boot):
        lowers.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
    lowers.sort()
    return mean, lowers[int(0.025 * n_boot)], n


def paired_delta(base_rows, cand_rows, exclude_infra=True, meta_set=None):
    base_map = {r["id"]: r for r in base_rows}
    cand_map = {r["id"]: r for r in cand_rows}
    deltas, meta_d, nonmeta_d = [], [], []
    n_excl = 0
    for qid in sorted(set(base_map) & set(cand_map)):
        b, c = base_map[qid], cand_map[qid]
        if exclude_infra and (b.get("infra_fail") or c.get("infra_fail")):
            n_excl += 1
            continue
        d = c["pass_rate"] - b["pass_rate"]
        deltas.append(d)
        if meta_set is not None:
            (meta_d if qid in meta_set else nonmeta_d).append(d)
    return deltas, n_excl, len(deltas), meta_d, nonmeta_d


def load_meta_set():
    try:
        import tf_global_v2_math as m
        split = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
        items = m.load_split(split, "test", shuffle_seed=0)
        return m.meta_qid_set(items)
    except Exception as e:
        print(f"[warn] 无法加载 meta_set: {e}", file=sys.stderr)
        return set()


def stats(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    pr = [r["pass_rate"] for r in rows]
    return {"n": n, "mean_pr": sum(pr) / n,
            "full_pass": sum(1 for v in pr if v == 1.0),
            "truncated": sum(1 for r in rows if r.get("truncated")),
            "infra_fail": sum(1 for r in rows if r.get("infra_fail"))}


def main():
    on_base = "outputs/flash_thinking_study_20261216/unified_eval"
    off_base = "outputs/flash_thinking_study_20261216/unified_eval_off"
    meta_set = load_meta_set()
    out = "outputs/flash_thinking_study_20261216/audit/interaction_report.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # ── 加载 ON (32K) + OFF (32K) ──
    on, off = {}, {}
    for arm in ARMS:
        on[arm] = load_rows(f"{on_base}/{arm}_32768.jsonl")
        off[arm] = load_rows(f"{off_base}/{arm}_32768.jsonl")

    report = {"meta_set_size": len(meta_set), "budget": 32768, "k": 3}

    # ── §1 基线表: ON vs OFF 各臂 ──
    print("=" * 80)
    print("§1 基线表: Thinking ON vs OFF @32K (test106, k=3)")
    print("=" * 80)
    print(f"{'臂':<10} {'模式':<5} {'n':>4} {'mean_pr':>8} {'full%':>6} {'trunc%':>7} {'infra':>6}")
    sec1 = []
    for arm in ARMS:
        for mode, rows in [("ON", on[arm]), ("OFF", off[arm])]:
            s = stats(rows)
            if s["n"]:
                print(f"{arm:<10} {mode:<5} {s['n']:>4} {s['mean_pr']:>8.4f} "
                      f"{s['full_pass']/s['n']*100:>6.1f} {s['truncated']/s['n']*100:>7.1f} {s['infra_fail']:>6}")
            sec1.append({"arm": arm, "mode": mode, **s})
    report["s1_baseline"] = sec1

    # ── §2 Thinking 增益: ON - OFF per arm ──
    print("\n" + "=" * 80)
    print("§2 Thinking 对各臂的增益 (ON - OFF, 配对 bootstrap CI)")
    print("=" * 80)
    sec2 = []
    for arm in ARMS:
        deltas, n_excl, n_pair, _, _ = paired_delta(off[arm], on[arm], meta_set=meta_set)
        mean, ci, _ = bootstrap_ci_lower(deltas)
        sig = "✓" if ci > 0 else ("✗" if ci < 0 else "~")
        print(f"{arm:<10}: Δ(ON-OFF)={mean:+.4f} CI={ci:+.4f} n={n_pair} excl={n_excl} {sig}")
        sec2.append({"arm": arm, "thinking_gain": round(mean, 4), "ci_lower": round(ci, 4),
                     "n_pair": n_pair, "n_excl": n_excl, "significant": ci > 0})
    report["s2_thinking_gain"] = sec2

    # ── §3 优化方法 vs S₀ 收益: ON vs OFF ──
    print("\n" + "=" * 80)
    print("§3 优化方法相对 S₀ 的收益 (SkillOpt-S₀ / Evolver-S₀), ON vs OFF")
    print("=" * 80)
    sec3 = []
    for mode_label, data in [("ON", on), ("OFF", off)]:
        for cand in ["SkillOpt", "Evolver"]:
            deltas, n_excl, n_pair, meta_d, nonmeta_d = paired_delta(data["S0"], data[cand], meta_set=meta_set)
            mean, ci, _ = bootstrap_ci_lower(deltas)
            m_mean, m_ci, m_n = bootstrap_ci_lower(meta_d)
            nm_mean, nm_ci, nm_n = bootstrap_ci_lower(nonmeta_d)
            sig = "✓" if ci > 0 else ("✗" if ci < 0 else "~")
            label = f"{cand}-S0@{mode_label}"
            print(f"{label:<20}: Δ={mean:+.4f} CI={ci:+.4f} n={n_pair} {sig} | "
                  f"Meta Δ={m_mean:+.4f} CI={m_ci:+.4f} n={m_n} | NonMeta Δ={nm_mean:+.4f} CI={nm_ci:+.4f} n={nm_n}")
            sec3.append({"pair": label, "mode": mode_label, "delta": round(mean, 4), "ci_lower": round(ci, 4),
                         "n_pair": n_pair, "meta_delta": round(m_mean, 4), "meta_ci": round(m_ci, 4), "meta_n": m_n,
                         "nonmeta_delta": round(nm_mean, 4), "nonmeta_ci": round(nm_ci, 4), "nonmeta_n": nm_n,
                         "significant": ci > 0})
    report["s3_opt_vs_s0"] = sec3

    # ── §4 交互效应: 收益变化 (ON 收益 - OFF 收益) ──
    print("\n" + "=" * 80)
    print("§4 交互效应: 优化收益是否随 Thinking 变化 (Δ_ON - Δ_OFF)")
    print("=" * 80)
    sec4 = []
    for cand in ["SkillOpt", "Evolver"]:
        on_d, _, _, _, _ = paired_delta(on["S0"], on[cand], meta_set=meta_set)
        off_d, _, _, _, _ = paired_delta(off["S0"], off[cand], meta_set=meta_set)
        on_mean = sum(on_d) / len(on_d) if on_d else 0
        off_mean = sum(off_d) / len(off_d) if off_d else 0
        diff = on_mean - off_mean
        print(f"{cand}: 收益 ON={on_mean:+.4f}  OFF={off_mean:+.4f}  交互(ON-OFF)={diff:+.4f}")
        interaction = ("增强" if diff > 0.01 else ("干扰" if diff < -0.01 else "独立"))
        print(f"  → 优化与 Thinking 关系: {interaction} (正=Thinking增强优化, 负=Thinking干扰优化)")
        sec4.append({"arm": cand, "gain_on": round(on_mean, 4), "gain_off": round(off_mean, 4),
                     "interaction": round(diff, 4), "relation": interaction})
    report["s4_interaction"] = sec4

    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[interaction] 报告 → {out}")


if __name__ == "__main__":
    main()

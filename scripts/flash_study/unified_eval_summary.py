#!/usr/bin/env python3
"""Flash Thinking study — 三臂统一评估汇总 (Phase B/C).

汇总 9 配置 (3 臂 × 3 预算) 的 summary.json, 生成:
  1. 准确率/截断率/Token 消耗 对比表
  2. 配对增益 (SkillOpt vs S₀, Evolver vs S₀) + bootstrap CI
  3. Accuracy-Compute / Completion-Compute 曲线数据
  4. 关键问题回答: Evolver@32K vs S₀@64K? Evolver vs SkillOpt 同预算?

用法: python scripts/flash_study/unified_eval_summary.py --base outputs/.../unified_eval
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import defaultdict

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
from tf_global_v2_math import bootstrap_ci_lower


def load_config(base, arm, budget):
    p = os.path.join(base, f"{arm}_{budget}.jsonl")
    s = os.path.join(base, f"{arm}_{budget}.jsonl.summary.json")
    if not os.path.exists(p):
        return None
    rows = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    summ = json.load(open(s)) if os.path.exists(s) else {}
    return {"rows": rows, "summary": summ}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    a = ap.parse_args()

    arms = ["S0", "SkillOpt", "Evolver"]
    budgets = [16384, 32768, 65536]

    data = {}
    for arm in arms:
        for b in budgets:
            d = load_config(a.base, arm, b)
            if d:
                data[(arm, b)] = d

    print("=" * 80)
    print("三臂统一评估汇总 (test106, k=3)")
    print("=" * 80)

    # ── 1. 主表 ──
    print("\n【1. 准确率 / 截断率 / Token 消耗】")
    print(f"  {'臂':<10} {'预算':>6} {'n':>4} {'infra':>6} {'准确率':>8} {'any-pass':>9} {'截断率':>8} {'mean_ct':>8} {'total_ct':>10}")
    print("  " + "-" * 80)
    for arm in arms:
        for b in budgets:
            d = data.get((arm, b))
            if not d:
                print(f"  {arm:<10} {b:>6}  (未评估)")
                continue
            s = d["summary"]
            n_infra = sum(1 for r in d["rows"] if r.get("infra_fail"))
            print(f"  {arm:<10} {b:>6} {s.get('n',0):>4} {n_infra:>6} {s.get('mean_pass',0):>8.4f} "
                  f"{s.get('any_pass',0):>9} {s.get('trunc_rate',0):>7.1%} "
                  f"{s.get('mean_completion_tokens',0):>8.0f} {s.get('total_completion_tokens',0):>10}")

    # ── 2. 配对增益 ──
    # 关键口径 (用户硬性要求): 基础设施弃题 (infra_fail=True) 不是数学答错,
    # 不得计入 delta — 否则单向拉低该题污染配对比较. 只在两侧都非 infra_fail 的题上算 delta.
    print("\n【2. 配对增益 (vs S₀, 同预算) — 排除基础设施弃题】")
    print(f"  {'对比':<25} {'预算':>6} {'n_pair':>6} {'n_excl':>6} {'Δ':>8} {'CI_lower':>9} {'显著?':>6}")
    print("  " + "-" * 72)
    for b in budgets:
        s0 = data.get(("S0", b))
        if not s0:
            continue
        s0_by_q = {r["id"]: r for r in s0["rows"]}
        for arm in ["SkillOpt", "Evolver"]:
            d = data.get((arm, b))
            if not d:
                continue
            per_item = {}
            n_excl = 0
            for r in d["rows"]:
                q = r["id"]
                if q not in s0_by_q:
                    continue
                s0r = s0_by_q[q]
                # 排除任一侧 infra_fail 的题 (不进 delta 分母)
                if r.get("infra_fail") or s0r.get("infra_fail"):
                    n_excl += 1
                    continue
                per_item[q] = [r["pass_rate"] - s0r["pass_rate"]]
            if not per_item:
                if n_excl:
                    print(f"  {arm+' vs S₀':<25} {b:>6} {0:>6} {n_excl:>6}  (全部 excluded)")
                continue
            deltas = [v[0] for v in per_item.values()]
            mean_delta = sum(deltas) / len(deltas)
            ci = bootstrap_ci_lower(per_item)
            sig = "✅" if ci > 0 else "❌"
            print(f"  {arm+' vs S₀':<25} {b:>6} {len(per_item):>6} {n_excl:>6} {mean_delta:>+8.4f} {ci:>+9.4f} {sig:>6}")

    # ── 3. 关键问题 ──
    print("\n【3. 关键问题】")
    # Evolver@32K vs S₀@64K
    ev32 = data.get(("Evolver", 32768))
    s064 = data.get(("S0", 65536))
    if ev32 and s064:
        ev32_acc = ev32["summary"].get("mean_pass", 0)
        s064_acc = s064["summary"].get("mean_pass", 0)
        print(f"  Evolver@32K vs S₀@64K: {ev32_acc:.4f} vs {s064_acc:.4f} "
              f"({'Evolver 更优' if ev32_acc > s064_acc else 'S₀@64K 更优'}, "
              f"Δ={ev32_acc - s064_acc:+.4f})")
    # Evolver vs SkillOpt 同预算
    for b in budgets:
        ev = data.get(("Evolver", b))
        sk = data.get(("SkillOpt", b))
        if ev and sk:
            ev_acc = ev["summary"].get("mean_pass", 0)
            sk_acc = sk["summary"].get("mean_pass", 0)
            print(f"  Evolver vs SkillOpt @{b}: {ev_acc:.4f} vs {sk_acc:.4f} "
                  f"(Δ={ev_acc - sk_acc:+.4f}, "
                  f"{'Evolver' if ev_acc > sk_acc else 'SkillOpt'} 更优)")

    # ── 4. Accuracy-Compute 前沿 ──
    print("\n【4. Accuracy-Compute 前沿 (mean_ct → acc)】")
    for arm in arms:
        pts = []
        for b in budgets:
            d = data.get((arm, b))
            if d:
                s = d["summary"]
                pts.append(f"{b//1024}K:{s.get('mean_completion_tokens',0):.0f}ct→{s.get('mean_pass',0):.3f}")
        if pts:
            print(f"  {arm:<10} {' | '.join(pts)}")

    print("\n" + "=" * 80)
    # 保存汇总 json
    out = os.path.join(a.base, "unified_summary.json")
    all_summ = {}
    for (arm, b), d in data.items():
        all_summ[f"{arm}_{b}"] = d["summary"]
    json.dump(all_summ, open(out, "w"), ensure_ascii=False, indent=2)
    print(f"汇总已保存: {out}")


if __name__ == "__main__":
    main()

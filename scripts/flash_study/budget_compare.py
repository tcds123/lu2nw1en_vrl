#!/usr/bin/env python3
"""Flash Thinking study — cross-budget comparison (RQ2 Accuracy-Compute / Completion-Compute).

汇总 budget_sweep 下各预算的 samples_profile.json + samples.jsonl, 产 Accuracy-Compute / Completion-Compute 曲线数据:
  - 每预算: mean_em (题目级) / completion_rate (stop) / trunc_rate / 实际消耗 ct mean+P95 / wall
  - 配对同题对比: 同一题在不同预算下的 em/finish/ct 变化 (尤其 32K 未完成题在 64K 是否答对)

用法:
  python scripts/flash_study/budget_compare.py --base outputs/flash_thinking_study_20261216/budget_sweep [--out curve.json]
"""
from __future__ import annotations
import argparse, glob, json, os, sys
from collections import defaultdict
from statistics import mean, median


def load_samples(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def budget_summary(samples):
    n = len(samples)
    if not n:
        return None
    by_q = defaultdict(list)
    for r in samples:
        by_q[r["id"]].append(r)
    nq = len(by_q)
    cts = [int(r.get("completion_tokens") or 0) for r in samples if r.get("completion_tokens") is not None]
    n_stop = sum(1 for r in samples if r.get("finish_reason") == "stop")
    n_len = sum(1 for r in samples if r.get("finish_reason") == "length")
    q_em = [mean(float(x.get("em") or 0) for x in s) for s in by_q.values()]
    any_pass = sum(1 for s in by_q.values() if any(float(x.get("em") or 0) > 0 for x in s))
    return {
        "n_samples": n, "n_questions": nq,
        "accuracy": mean(q_em),  # 题目级 mean_em
        "any_pass_rate": any_pass / nq if nq else 0,
        "completion_rate": n_stop / n,  # 样本级 stop 比率
        "truncation_rate": n_len / n,
        "mean_completion_tokens": mean(cts) if cts else 0,
        "median_completion_tokens": median(cts) if cts else 0,
        "max_completion_tokens": max(cts) if cts else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="budget_sweep 根目录")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    runs = []
    for d in sorted(glob.glob(os.path.join(a.base, "mt*_k*_*"))):
        samp = os.path.join(d, "samples.jsonl")
        if not os.path.exists(samp):
            continue
        samples = load_samples(samp)
        s = budget_summary(samples)
        if s is None:
            continue
        bn = os.path.basename(d)
        # 解析 mtXXXX
        mt = None
        for tok in bn.split("_"):
            if tok.startswith("mt"):
                try:
                    mt = int(tok[2:])
                except ValueError:
                    pass
        s["budget"] = mt
        s["dir"] = d
        runs.append(s)

    runs.sort(key=lambda r: r["budget"] or 0)
    if not runs:
        print(f"[budget_compare] no runs in {a.base}", file=sys.stderr); sys.exit(1)

    print(f"{'budget':>8} {'k?':>4} {'n_q':>5} {'acc':>7} {'compl%':>7} {'trunc%':>7} {'mean_ct':>8} {'max_ct':>8}")
    print("-" * 64)
    for r in runs:
        print(f"{r['budget']:>8} {'':>4} {r['n_questions']:>5} {r['accuracy']:>7.3f} "
              f"{r['completion_rate']*100:>6.1f}% {r['truncation_rate']*100:>6.1f}% "
              f"{r['mean_completion_tokens']:>8.0f} {r['max_completion_tokens']:>8.0f}")

    # 配对同题 (要求 ≥2 预算都覆盖该题)
    if len(runs) >= 2:
        per_budget = {}
        for r in runs:
            samples = load_samples(os.path.join(r["dir"], "samples.jsonl"))
            by_q = defaultdict(list)
            for s in samples:
                by_q[s["id"]].append(s)
            per_budget[r["budget"]] = by_q
        budgets = sorted(per_budget.keys())
        common = set(per_budget[budgets[0]].keys())
        for b in budgets[1:]:
            common &= set(per_budget[b].keys())
        print(f"\n[同题配对] common questions across budgets {budgets}: {len(common)}")
        # 哪些题在低预算截断、高预算答对?
        if len(budgets) >= 2:
            lo, hi = budgets[0], budgets[-1]
            rescued = []
            for q in common:
                lo_s = per_budget[lo][q]
                hi_s = per_budget[hi][q]
                lo_em = mean(float(x.get("em") or 0) for x in lo_s)
                hi_em = mean(float(x.get("em") or 0) for x in hi_s)
                lo_len = any(x.get("finish_reason") == "length" for x in lo_s)
                hi_len = any(x.get("finish_reason") == "length" for x in hi_s)
                if lo_em < hi_em:  # 高预算改善
                    rescued.append((q, lo_em, hi_em, lo_len, hi_len))
            print(f"  题目在 {lo}→{hi} 准确率提升: {len(rescued)}/{len(common)}")
            for q, le, he, ll, hl in rescued[:10]:
                tag = " (lo截断→hi答对!)" if (ll and he > 0) else ""
                print(f"    {q}: em {le:.2f}→{he:.2f}  lo_len={ll} hi_len={hl}{tag}")

    if a.out:
        json.dump({"runs": runs}, open(a.out, "w"), ensure_ascii=False, indent=2)
        print(f"\n[budget_compare] curve → {a.out}", flush=True)


if __name__ == "__main__":
    main()

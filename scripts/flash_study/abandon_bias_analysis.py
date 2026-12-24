#!/usr/bin/env python3
"""Flash Thinking study — supplementary analysis (priority #5).

分析 deadline 弃题与题目难度/推理长度/S₀正确率之间的关系,
判断计算瓶颈是否造成系统性的候选评价偏差.

数据源:
  1. S₀ cache (per-question pass_rate) → 题目难度
  2. S₀ samples.jsonl (per-sample reasoning_chars/completion_tokens/truncated/em) → 推理长度 & S₀表现
  3. Evolver gate_trace.jsonl (per_item_delta, n_items) → 哪些题在 paired eval 中被 drop (abandon)
  4. Evolver per-call trace (evolver_facet_paired_*.jsonl) → 每题 completion_tokens / finish_reason

方法:
  - "被弃题" = 在某次 eval_paired 中被 drop 的题 (per_item_delta 缺该 qid, 但它在 select71 中)
  - 对每个候选评估记录, 把 71 题分为 "evaluated" vs "dropped"
  - 比较 dropped vs evaluated 在 S₀ 上的: pass_rate, mean completion_tokens, truncation rate, reasoning_chars
  - 判断: dropped 题是否系统性更难 (更低 S₀ pass) / 更长推理 / 更高截断率 → 若是, 则计算瓶颈造成评价偏差
"""
from __future__ import annotations
import json, os, sys
from collections import defaultdict
from statistics import mean, median

LUNWEN = "/data/zhuldz/lunwen"
S0_CACHE = f"{LUNWEN}/outputs/flash_thinking_study_20261216/s0/s0_cache_k3.json"
S0_SAMPLES = f"{LUNWEN}/outputs/flash_thinking_study_20261216/s0/s0_formal_k3_k3_mt32768_20261216_161857/samples.jsonl"
GATE_TRACE = f"{LUNWEN}/outputs/flash_thinking_study_20261216/stage1_evolver/flash_stage1_evolver_20261216_192116/run_20261216_192118/gate_trace.jsonl"
OUT = f"{LUNWEN}/outputs/flash_thinking_study_20261216/stage1_evolver/flash_stage1_evolver_20261216_192116/abandon_bias_analysis.json"


def load_s0():
    cache = json.load(open(S0_CACHE))
    prs = {k: v["pass_rate"] for k, v in cache.items() if isinstance(v, dict) and "pass_rate" in v}
    by_q = defaultdict(list)
    for line in open(S0_SAMPLES):
        line = line.strip()
        if not line: continue
        r = json.loads(line)
        by_q[r["id"]].append(r)
    # per-question S0 stats
    q_stats = {}
    for qid, samps in by_q.items():
        cts = [s.get("completion_tokens", 0) for s in samps]
        rcs = [s.get("reasoning_chars", 0) for s in samps]
        ems = [s.get("em", 0.0) for s in samps]
        trunc = [s.get("truncated", False) for s in samps]
        q_stats[qid] = {
            "s0_pass": prs.get(qid, 0.0),
            "s0_mean_ct": mean(cts),
            "s0_max_ct": max(cts),
            "s0_mean_rc": mean(rcs),
            "s0_trunc_rate": sum(trunc) / len(trunc),
            "s0_any_trunc": any(trunc),
        }
    return prs, q_stats


def load_gate():
    """返回每个 eval 记录的 evaluated_qids 和 dropped_qids."""
    records = []
    all_qids = set()
    for line in open(GATE_TRACE):
        line = line.strip()
        if not line: continue
        r = json.loads(line)
        pid = r.get("per_item_delta", {})
        evaluated = set(pid.keys())
        extra = r.get("extra", {})
        n_items = r.get("n_items", len(evaluated))
        records.append({
            "cand_hash": r.get("cand_hash"),
            "operator": r.get("operator"),
            "facet": r.get("facet"),
            "n_items": n_items,
            "n_evaluated": len(evaluated),
            "evaluated_qids": evaluated,
            "val_delta": r.get("val_delta"),
            "val_ci": r.get("val_ci"),
        })
        all_qids.update(evaluated)
    return records, all_qids


def main():
    prs, q_stats = load_s0()
    records, all_qids = load_gate()
    select71 = set(prs.keys())
    print(f"[abandon] select71={len(select71)}  gate records={len(records)}  unique qids in gate={len(all_qids)}")

    # 对每个 eval 记录, dropped = select71 - evaluated
    drop_counts = defaultdict(int)  # qid → 被drop次数
    eval_counts = defaultdict(int)  # qid → 被eval次数
    for rec in records:
        dropped = select71 - rec["evaluated_qids"]
        for q in dropped: drop_counts[q] += 1
        for q in rec["evaluated_qids"]: eval_counts[q] += 1

    # 分组: 题目被 drop 的频率
    never_dropped = [q for q in select71 if drop_counts[q] == 0]
    sometimes_dropped = [q for q in select71 if 0 < drop_counts[q] < len(records)]
    always_dropped = [q for q in select71 if drop_counts[q] == len(records)]

    print(f"\n[题目被弃频率] (共 {len(records)} 次评估)")
    print(f"  从未被弃 (always evaluated): {len(never_dropped)}")
    print(f"  有时被弃: {len(sometimes_dropped)}")
    print(f"  总是被弃 (never evaluated): {len(always_dropped)}")

    # 核心: dropped 题 vs evaluated 题的 S₀ 特征对比
    def grp_stats(qids):
        if not qids: return None
        passes = [q_stats[q]["s0_pass"] for q in qids]
        cts = [q_stats[q]["s0_mean_ct"] for q in qids]
        rcs = [q_stats[q]["s0_mean_rc"] for q in qids]
        trunc = [q_stats[q]["s0_trunc_rate"] for q in qids]
        any_trunc = sum(1 for q in qids if q_stats[q]["s0_any_trunc"])
        return {
            "n": len(qids),
            "s0_pass_mean": mean(passes),
            "s0_mean_ct": mean(cts),
            "s0_mean_rc": mean(rcs),
            "s0_trunc_rate_mean": mean(trunc),
            "s0_any_trunc_count": any_trunc,
            "s0_any_trunc_pct": any_trunc / len(qids),
        }

    nd = grp_stats(never_dropped)
    sd = grp_stats(sometimes_dropped)
    ad = grp_stats(always_dropped)

    print(f"\n[核心对比: 被弃频率 vs S₀ 题目特征]")
    print(f"{'group':<22} {'n':>4} {'S₀pass':>8} {'S₀ct':>8} {'S₀rc':>8} {'trunc%':>8}")
    print("-" * 62)
    for name, s in [("never_dropped", nd), ("sometimes_dropped", sd), ("always_dropped", ad)]:
        if s:
            print(f"{name:<22} {s['n']:>4} {s['s0_pass_mean']:>8.3f} {s['s0_mean_ct']:>8.0f} "
                  f"{s['s0_mean_rc']:>8.0f} {s['s0_any_trunc_pct']*100:>7.1f}%")

    # 系统性偏差判断
    print(f"\n[系统性偏差判断]")
    if nd and ad:
        d_pass = nd["s0_pass_mean"] - ad["s0_pass_mean"]
        d_ct = nd["s0_mean_ct"] - ad["s0_mean_ct"]
        d_trunc = nd["s0_any_trunc_pct"] - ad["s0_any_trunc_pct"]
        print(f"  never_dropped S₀pass - always_dropped S₀pass = {d_pass:+.3f}")
        print(f"  never_dropped S₀ct   - always_dropped S₀ct   = {d_ct:+.0f}")
        print(f"  never_dropped trunc% - always_dropped trunc% = {d_trunc*100:+.1f}pp")
        if d_pass > 0.05 and d_trunc < -0.1:
            print(f"  → 被弃题系统性更难 (更低 S₀ pass) + 更长推理 (更高 trunc) → 计算瓶颈造成评价偏差")
        elif d_pass > 0.05:
            print(f"  → 被弃题系统性更难, 但截断率差异不明显")
        else:
            print(f"  → 被弃题难度差异不显著, 弃题可能非难度驱动")

    # 哪些 always_dropped 题是 S₀ 上能答对的 (潜在有效信号被丢失)
    if ad:
        lost_correct = [q for q in always_dropped if q_stats[q]["s0_pass"] > 0]
        print(f"\n  always_dropped 中 S₀ 能答对的题 (潜在有效信号被丢失): {len(lost_correct)}/{len(always_dropped)}")
        for q in lost_correct:
            print(f"    {q}: S₀pass={q_stats[q]['s0_pass']:.2f} ct={q_stats[q]['s0_mean_ct']:.0f} "
                  f"trunc={q_stats[q]['s0_any_trunc']}")

    # 保存
    report = {
        "n_gate_records": len(records),
        "n_select71": len(select71),
        "never_dropped": nd, "sometimes_dropped": sd, "always_dropped": ad,
        "drop_counts": {q: drop_counts[q] for q in sorted(select71, key=lambda x: drop_counts[x], reverse=True)[:15]},
    }
    json.dump(report, open(OUT, "w"), ensure_ascii=False, indent=2)
    print(f"\n[abandon] report → {OUT}")


if __name__ == "__main__":
    main()

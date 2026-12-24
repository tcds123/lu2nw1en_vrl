#!/usr/bin/env python3
"""Flash Thinking study — per-sample ledger analyzer (RQ1/RQ2).

读 <out>.samples.jsonl (s0_ledger 的 capture_cb 产出), 按问题聚合逐样本台账:
  - 每题: k 个样本的 completion_tokens/reasoning_chars/finish_reason/em 分布
  - 全局: 实际消耗 completion_tokens 的 mean/median/P90/P95/P99 (非配置上限)
  - 截断率: finish_reason=="length" 的样本占比
  - 完成率: 至少 1 个样本 stop 的题目占比 / 全部 stop 的占比
  - 正确率: em 均值 (题目级) + any_pass
  - 推理/正文 token 比 (reasoning_chars 作为推理规模代理)

区分 "配置预算" vs "实际消耗 token" — RQ2 Accuracy-Compute 曲线用实际消耗.

用法:
  python scripts/flash_study/samples_profiler.py --samples outputs/.../samples.jsonl [--out report.json]
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from statistics import median, mean


def pct(sv, p):
    if not sv:
        return 0
    k = max(0, min(len(sv) - 1, int(round(p / 100.0 * (len(sv) - 1)))))
    return sv[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="samples.jsonl 路径")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = []
    with open(a.samples, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not rows:
        print(f"[samples] no rows in {a.samples}", file=sys.stderr); sys.exit(1)

    # 全样本级 token 分布
    cts = [int(r.get("completion_tokens") or 0) for r in rows if r.get("completion_tokens") is not None]
    rcs = [int(r.get("reasoning_chars") or 0) for r in rows]
    frs = [r.get("finish_reason") for r in rows]
    ems = [float(r.get("em") or 0) for r in rows]
    n = len(rows)
    n_len = sum(1 for f in frs if f == "length")
    n_stop = sum(1 for f in frs if f == "stop")

    cts_sorted = sorted(cts)
    print(f"[samples] total samples: {n}  (completion_tokens recorded: {len(cts)})")
    print(f"  finish: stop={n_stop} ({n_stop/n:.1%})  length={n_len} ({n_len/n:.1%})  other={n-n_len-n_stop}")
    if cts:
        print(f"  completion_tokens: mean={mean(cts):.0f} median={median(cts):.0f} "
              f"P90={pct(cts_sorted,90)} P95={pct(cts_sorted,95)} P99={pct(cts_sorted,99)} max={max(cts)}")
    print(f"  reasoning_chars: mean={mean(rcs):.0f} median={median(rcs):.0f} max={max(rcs)}")

    # 题目级
    by_q = defaultdict(list)
    for r in rows:
        by_q[r["id"]].append(r)
    n_q = len(by_q)
    any_pass = sum(1 for q, s in by_q.items() if any(float(x.get("em") or 0) > 0 for x in s))
    any_len = sum(1 for q, s in by_q.items() if any(x.get("finish_reason") == "length" for x in s))
    all_stop = sum(1 for q, s in by_q.items() if all(x.get("finish_reason") == "stop" for x in s))
    q_mean_em = [mean(float(x.get("em") or 0) for x in s) for s in by_q.values()]
    print(f"\n[题目级] n_questions={n_q}")
    print(f"  any_pass (≥1 样本答对): {any_pass}/{n_q} ({any_pass/n_q:.1%})")
    print(f"  mean_em (题目级平均): {mean(q_mean_em):.4f}")
    print(f"  any_trunc (≥1 样本截断): {any_len}/{n_q} ({any_len/n_q:.1%})")
    print(f"  all_complete (全部 stop): {all_stop}/{n_q} ({all_stop/n_q:.1%})")

    # 每题实际消耗 (k 样本 completion_tokens 之和) 分布
    q_ct_sum = [sum(int(x.get("completion_tokens") or 0) for x in s) for s in by_q.values()]
    qcs = sorted(q_ct_sum)
    print(f"\n[每题实际消耗 completion_tokens (k样本和)]")
    print(f"  mean={mean(q_ct_sum):.0f} median={median(q_ct_sum):.0f} "
          f"P90={pct(qcs,90)} P95={pct(qcs,95)} P99={pct(qcs,99)} max={max(q_ct_sum)}")

    # 截断题 vs 非截断题 的正确率
    trunc_em = [mean(float(x.get("em") or 0) for x in s) for q, s in by_q.items()
                if any(x.get("finish_reason") == "length" for x in s)]
    clean_em = [mean(float(x.get("em") or 0) for x in s) for q, s in by_q.items()
                if not any(x.get("finish_reason") == "length" for x in s)]
    print(f"\n[截断 vs 非截断 正确率]")
    _trunc_em = mean(trunc_em) if trunc_em else None
    _clean_em = mean(clean_em) if clean_em else None
    print(f"  截断题 mean_em: {_trunc_em:.4f}  (n={len(trunc_em)})" if _trunc_em is not None
          else f"  截断题 mean_em: n/a  (n={len(trunc_em)})")
    print(f"  非截断题 mean_em: {_clean_em:.4f}  (n={len(clean_em)})" if _clean_em is not None
          else f"  非截断题 mean_em: n/a  (n={len(clean_em)})")

    report = {"n_samples": n, "n_questions": n_q,
              "finish": {"stop": n_stop, "length": n_len, "stop_rate": n_stop / n, "length_rate": n_len / n},
              "completion_tokens": {"mean": mean(cts) if cts else 0, "median": median(cts) if cts else 0,
                                    "p90": pct(cts_sorted, 90), "p95": pct(cts_sorted, 95),
                                    "p99": pct(cts_sorted, 99), "max": max(cts) if cts else 0},
              "per_question": {"any_pass": any_pass, "mean_em": mean(q_mean_em),
                               "any_trunc": any_len, "all_complete": all_stop,
                               "q_completion_sum": {"mean": mean(q_ct_sum), "p95": pct(qcs, 95),
                                                    "p99": pct(qcs, 99), "max": max(q_ct_sum)}},
              "trunc_vs_clean_em": {"trunc": mean(trunc_em) if trunc_em else None,
                                    "clean": mean(clean_em) if clean_em else None}}
    if a.out:
        json.dump(report, open(a.out, "w"), ensure_ascii=False, indent=2)
        print(f"\n[samples] report → {a.out}", flush=True)


if __name__ == "__main__":
    main()

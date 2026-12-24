#!/usr/bin/env python3
"""Flash Thinking study — stage-level compute profiler (RQ1 core analyzer).

读 TRACE_DIR/<stage>.jsonl (qwen_backend 逐调用 trace), 按 stage 聚合:
  1. Token 消耗: completion_tokens / prompt_tokens 的 mean/median/P90/P95/P99
  2. 截断率: finish_reason=="length" 占比 (单次最易超长阶段)
  3. 推理占比: reasoning_content 非空率 + reasoning_chars vs content_chars
  4. 耗时 dt 分布
  5. 累计: 各 stage 总 completion_tokens 占全流程比例 (累计消耗最多阶段)
  6. 调用数 / 角色分布

区分 "单次最易超长" (per-call length 比率高) vs "累计消耗最多" (总 token 占比高).

用法:
  python scripts/flash_study/stage_profiler.py --trace-dir outputs/.../trace \
      [--out report.json] [--group-prefix] [--min-n 3]
  --group-prefix: 把 evolver_facet / evolver_facet_p0..pN / evolver_facet_val 等同前缀归为一组
  --min-n: 样本数 < min-n 的 stage 合并到 _small (避免单次调用误判分布)
"""
from __future__ import annotations
import argparse, json, os, sys, re, glob
from collections import defaultdict, Counter
from statistics import median, mean


def pct(sorted_vals, p):
    if not sorted_vals:
        return 0
    k = max(0, min(len(sorted_vals) - 1, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def load_trace(trace_dir):
    """返回 {stage: [record, ...]}。每条 record 来自 _trace_write (含 usage/finish_reason/reasoning_content)。"""
    by_stage = defaultdict(list)
    for path in glob.glob(os.path.join(trace_dir, "*.jsonl")):
        stage = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    by_stage[stage].append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return by_stage


def rec_stats(recs):
    dts = [r.get("dt") for r in recs if isinstance(r.get("dt"), (int, float))]
    frs = [r.get("finish_reason") for r in recs]
    n = len(recs)
    n_len = sum(1 for f in frs if f == "length")
    n_stop = sum(1 for f in frs if f == "stop")
    n_reason = sum(1 for r in recs if r.get("reasoning_content"))
    # usage 可能缺失 (网关未回 usage)
    ct = [int((r.get("usage") or {}).get("completion_tokens") or 0) for r in recs]
    pt = [int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in recs]
    rt = [int((r.get("usage") or {}).get("reasoning_tokens") or 0) for r in recs]
    rchars = [len(r.get("reasoning_content") or "") for r in recs]
    cchars = [len(r.get("response") or "") for r in recs]
    ct_sorted = sorted(ct)
    return {
        "n": n,
        "completion_tokens": {"mean": round(mean(ct), 1) if ct else 0, "median": round(median(ct), 0) if ct else 0,
                              "p90": pct(ct_sorted, 90), "p95": pct(ct_sorted, 95), "p99": pct(ct_sorted, 99),
                              "sum": sum(ct), "max": max(ct) if ct else 0},
        "prompt_tokens": {"mean": round(mean(pt), 0) if pt else 0, "sum": sum(pt)},
        "reasoning_tokens": {"sum": sum(rt), "mean": round(mean(rt), 1) if rt else 0},
        "dt_s": {"mean": round(mean(dts), 2) if dts else 0, "median": round(median(dts), 2) if dts else 0,
                 "p90": round(pct(sorted(dts), 90), 2) if dts else 0, "sum": round(sum(dts), 1) if dts else 0},
        "length_rate": round(n_len / n, 4) if n else 0,
        "stop_rate": round(n_stop / n, 4) if n else 0,
        "has_reasoning_rate": round(n_reason / n, 4) if n else 0,
        "reasoning_chars": {"mean": round(mean(rchars), 0) if rchars else 0, "sum": sum(rchars), "max": max(rchars) if rchars else 0},
        "content_chars": {"mean": round(mean(cchars), 0) if cchars else 0, "sum": sum(cchars)},
        "roles": dict(sorted(Counter([r.get("role") for r in recs]).items())),
    }


def group_stages(by_stage, use_prefix, min_n):
    groups = defaultdict(list)
    for stage, recs in by_stage.items():
        key = stage
        if use_prefix:
            # 归并: evolver_facet / evolver_facet_p0 / evolver_facet_val → evolver_facet*
            base = stage.split("_val")[0].split("_paired")[0]
            base = re.sub(r"_p\d+$", "*", base)
            if base != stage:
                base = base + "*" if not base.endswith("*") else base
            key = base
        groups[key].extend(recs)
    # 小样本合并
    merged = {}
    small = []
    for key, recs in groups.items():
        if len(recs) < min_n:
            small.extend(recs)
        else:
            merged[key] = recs
    if small:
        merged["_small (<min_n)"] = small
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", default=None, help="JSON 报告输出路径")
    ap.add_argument("--group-prefix", action="store_true", help="同前缀 stage 归并")
    ap.add_argument("--min-n", type=int, default=3, help="样本数 < min-n 的 stage 合并到 _small")
    a = ap.parse_args()

    by_stage = load_trace(a.trace_dir)
    if not by_stage:
        print(f"[profiler] no trace files in {a.trace_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"[profiler] loaded stages: {sorted(by_stage)} (total recs={sum(len(v) for v in by_stage.values())})", flush=True)

    groups = group_stages(by_stage, a.group_prefix, a.min_n)

    stats = {k: rec_stats(recs) for k, recs in groups.items()}
    total_completion = sum(s["completion_tokens"]["sum"] for s in stats.values())
    total_calls = sum(s["n"] for s in stats.values())
    for k, s in stats.items():
        s["completion_share"] = round(s["completion_tokens"]["sum"] / total_completion, 4) if total_completion else 0
        s["call_share"] = round(s["n"] / total_calls, 4) if total_calls else 0

    # 排序: 累计 token 占比降序
    ranked = sorted(stats.items(), key=lambda kv: kv[1]["completion_tokens"]["sum"], reverse=True)

    print(f"\n{'STAGE':<32} {'n':>5} {'ct_mean':>8} {'ct_p95':>7} {'ct_p99':>7} {'len%':>6} {'sum_ct':>10} {'share':>7} {'dt_p95':>7}")
    print("-" * 100)
    for k, s in ranked:
        c = s["completion_tokens"]
        print(f"{k:<32} {s['n']:>5} {c['mean']:>8.0f} {c['p95']:>7} {c['p99']:>7} "
              f"{s['length_rate']*100:>5.1f}% {c['sum']:>10} {s['completion_share']*100:>6.1f}% {s['dt_s']['p90']:>6.1f}s")

    print(f"\n总调用数: {total_calls}  总 completion_tokens: {total_completion}")

    # 单次最易超长 vs 累计最耗 (核心 RQ1 区分)
    by_len = sorted(stats.items(), key=lambda kv: kv[1]["length_rate"], reverse=True)
    print("\n[单次最易超长] (per-call length 比率最高):")
    for k, s in by_len[:5]:
        if s["n"] >= a.min_n:
            print(f"  {k:<32} len%={s['length_rate']*100:.1f}%  n={s['n']}  ct_p99={s['completion_tokens']['p99']}")
    print("\n[累计消耗最多] (总 completion_tokens 占比最高):")
    for k, s in ranked[:5]:
        print(f"  {k:<32} share={s['completion_share']*100:.1f}%  sum_ct={s['completion_tokens']['sum']}  n={s['n']}")

    report = {"trace_dir": a.trace_dir, "total_calls": total_calls,
              "total_completion_tokens": total_completion,
              "group_prefix": a.group_prefix, "min_n": a.min_n,
              "stages": {k: v for k, v in ranked}}
    if a.out:
        json.dump(report, open(a.out, "w"), ensure_ascii=False, indent=2)
        print(f"\n[profiler] report → {a.out}", flush=True)


if __name__ == "__main__":
    main()

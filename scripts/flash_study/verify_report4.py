#!/usr/bin/env python3
"""Flash Thinking study — 候选核实四维报告 (用户 2026-12-17 要求).

验证完成后一次性产出:
1. 绝对性能: Base(S₀) 和 Candidate 各自准确率
2. 实际增益: 配对 Δ、95% CI、是否满足晋升标准
3. 收益稳定性: 初评(evolver gate_trace) vs 重测(verify) 的增益差异 + 采样波动
4. 收益结构: Meta/Non-Meta 分层 + 逐题改善/退化

读 verify_candidate.py 产出的 per_item_delta.json + verify_report.json,
结合 S₀ cache + evolver gate_trace + meta 分类.

用法: python scripts/flash_study/verify_report4.py
"""
from __future__ import annotations
import json, os, sys
from collections import defaultdict
from statistics import mean, stdev

LUNWEN = "/data/zhuldz/lunwen"
VERIFY_DIR = f"{LUNWEN}/outputs/flash_thinking_study_20261216/candidate_verify/verify_a650639fd7_v2"
S0_CACHE = f"{LUNWEN}/outputs/flash_thinking_study_20261216/s0/s0_cache_k3.json"
S0_SAMPLES = f"{LUNWEN}/outputs/flash_thinking_study_20261216/s0/s0_formal_k3_k3_mt32768_20261216_161857/samples.jsonl"
GATE_TRACE = f"{LUNWEN}/outputs/flash_thinking_study_20261216/stage1_evolver/flash_stage1_evolver_20261216_192116/run_20261216_192118/gate_trace.jsonl"
SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"

sys.path.insert(0, f"{LUNWEN}/rl/train/verl1/skill_evolution/runf_lib")
from tf_global_v2_math import is_meta_item, load_split, bootstrap_ci_lower


def main():
    # ── 加载验证结果 ──
    pid_path = os.path.join(VERIFY_DIR, "per_item_delta.json")
    if not os.path.exists(pid_path):
        print(f"❌ 验证结果不存在: {pid_path}"); sys.exit(1)
    pid_data = json.load(open(pid_path))
    per_item_delta = pid_data["per_item_delta"]  # {qid: delta}
    base_per_item = pid_data["base_per_item"]     # {qid: base_pass}
    cand_per_item = pid_data["cand_per_item"]     # {qid: cand_pass}
    vreport = json.load(open(os.path.join(VERIFY_DIR, "verify_report.json")))

    # ── 加载 items (for meta 分类) ──
    items = load_split(SPLIT, "train", shuffle_seed=0) + load_split(SPLIT, "val", shuffle_seed=0)
    meta_set = {str(it["id"]) for it in items if is_meta_item(it)}
    all_qids = set(str(it["id"]) for it in items)

    # ── S₀ cache ──
    s0_cache = json.load(open(S0_CACHE))
    s0_pass = {k: v["pass_rate"] for k, v in s0_cache.items() if isinstance(v, dict) and "pass_rate" in v}

    # ── 初评 (evolver gate_trace) ──
    init_eval = None
    for line in open(GATE_TRACE):
        line = line.strip()
        if not line: continue
        r = json.loads(line)
        if r.get("cand_hash") == "a650639fd7":
            init_eval = r
            break

    # ── S₀ samples (采样波动) ──
    s0_by_q = defaultdict(list)
    for line in open(S0_SAMPLES):
        line = line.strip()
        if not line: continue
        r = json.loads(line)
        s0_by_q[r["id"]].append(r)

    print("=" * 72)
    print("候选 a650639fd7 核实四维报告 (cand vs S₀, 无 deadline, 全 71, k=3, 32K)")
    print("=" * 72)

    # ═══════════════════════════════════════════
    # 1. 绝对性能
    # ═══════════════════════════════════════════
    print("\n【1. 绝对性能】")
    base_passes = [base_per_item[q] for q in per_item_delta]
    cand_passes = [cand_per_item[q] for q in per_item_delta]
    base_acc = mean(base_passes)
    cand_acc = mean(cand_passes)
    print(f"  Base (S₀) 准确率 (重测): {base_acc:.4f}  (n={len(base_passes)} 题)")
    print(f"  Candidate 准确率 (重测): {cand_acc:.4f}  (n={len(cand_passes)} 题)")
    print(f"  S₀ cache 准确率 (初评):  {mean(s0_pass.values()):.4f}  (n={len(s0_pass)} 题)")
    # any_pass
    base_any = sum(1 for q in per_item_delta if base_per_item[q] > 0)
    cand_any = sum(1 for q in per_item_delta if cand_per_item[q] > 0)
    print(f"  any-pass: Base={base_any}/{len(per_item_delta)}  Cand={cand_any}/{len(per_item_delta)}")

    # ═══════════════════════════════════════════
    # 2. 实际增益
    # ═══════════════════════════════════════════
    print("\n【2. 实际增益】")
    deltas = [per_item_delta[q] for q in per_item_delta]
    mean_delta = mean(deltas)
    # bootstrap CI (与 evolver 同口径)
    ci_input = {q: [per_item_delta[q]] for q in per_item_delta}
    ci_lower = bootstrap_ci_lower(ci_input)
    print(f"  配对 Δ (cand - base): {mean_delta:+.4f}")
    print(f"  95% CI 下界 (bootstrap, n_boot=1000): {ci_lower:+.4f}")
    print(f"  CI > 0 (晋升标准): {'✅ 通过' if ci_lower > 0 else '❌ 跨零/未通过'}")
    pos = sum(1 for d in deltas if d > 0)
    neg = sum(1 for d in deltas if d < 0)
    zero = sum(1 for d in deltas if d == 0)
    print(f"  逐题: +{pos} 改善 / -{neg} 退化 / {zero} 持平 (共 {len(deltas)} 题)")

    # ═══════════════════════════════════════════
    # 3. 收益稳定性 (初评 vs 重测)
    # ═══════════════════════════════════════════
    print("\n【3. 收益稳定性 (初评 vs 重测)】")
    if init_eval:
        init_delta = init_eval["val_delta"]
        init_ci = init_eval["val_ci"]
        init_n = init_eval["n_items"]
        init_base_pass = init_eval["extra"]["base_pass"]
        print(f"  初评 (evolver, n_items={init_n}):  Δ={init_delta:+.4f}  CI={init_ci:+.4f}  base_pass={init_base_pass:.4f}")
        print(f"  重测 (verify, n={len(deltas)}):     Δ={mean_delta:+.4f}  CI={ci_lower:+.4f}  base_acc={base_acc:.4f}")
        print(f"  Δ 差异 (重测 - 初评): {mean_delta - init_delta:+.4f}")
        print(f"  CI 差异 (重测 - 初评): {ci_lower - init_ci:+.4f}")
        # 采样波动: S₀ cache pass vs 重测 base pass 的逐题差异
        diff_s0_base = []
        for q in per_item_delta:
            if q in s0_pass:
                diff_s0_base.append(s0_pass[q] - base_per_item[q])
        if diff_s0_base:
            print(f"  S₀ cache vs 重测 base 逐题差异: mean={mean(diff_s0_base):+.4f} "
                  f"stdev={stdev(diff_s0_base) if len(diff_s0_base) > 1 else 0:.4f} (n={len(diff_s0_base)})")
    else:
        print("  ⚠ 未找到初评 gate_trace 记录")

    # ═══════════════════════════════════════════
    # 4. 收益结构 (Meta/Non-Meta + 逐题)
    # ═══════════════════════════════════════════
    print("\n【4. 收益结构】")
    print(f"  Meta 题数: {len(meta_set)} / {len(all_qids)} (select71)")

    meta_deltas = [per_item_delta[q] for q in per_item_delta if q in meta_set]
    other_deltas = [per_item_delta[q] for q in per_item_delta if q not in meta_set]
    meta_base = [base_per_item[q] for q in per_item_delta if q in meta_set]
    meta_cand = [cand_per_item[q] for q in per_item_delta if q in meta_set]
    other_base = [base_per_item[q] for q in per_item_delta if q not in meta_set]
    other_cand = [cand_per_item[q] for q in per_item_delta if q not in meta_set]

    print(f"\n  {'分层':<12} {'n':>4} {'Base_acc':>9} {'Cand_acc':>9} {'Δ':>8} {'+':>4} {'-':>4}")
    print("  " + "-" * 52)
    for name, ds, bs, cs in [
        ("Meta", meta_deltas, meta_base, meta_cand),
        ("Non-Meta", other_deltas, other_base, other_cand),
        ("All", deltas, base_passes, cand_passes),
    ]:
        if not ds:
            print(f"  {name:<12} {'0':>4}  (无数据)"); continue
        p = sum(1 for d in ds if d > 0)
        n = sum(1 for d in ds if d < 0)
        print(f"  {name:<12} {len(ds):>4} {mean(bs):>9.4f} {mean(cs):>9.4f} {mean(ds):>+8.4f} {p:>4} {n:>4}")

    # 逐题改善/退化 (top 10 each)
    print(f"\n  逐题改善 Top 10:")
    sorted_up = sorted(per_item_delta.items(), key=lambda kv: kv[1], reverse=True)[:10]
    for q, d in sorted_up:
        if d <= 0: break
        tag = " [Meta]" if q in meta_set else ""
        print(f"    {q}: Δ={d:+.3f}  base={base_per_item[q]:.2f}→cand={cand_per_item[q]:.2f}{tag}")
    print(f"\n  逐题退化 Top 10:")
    sorted_dn = sorted(per_item_delta.items(), key=lambda kv: kv[1])[:10]
    for q, d in sorted_dn:
        if d >= 0: break
        tag = " [Meta]" if q in meta_set else ""
        print(f"    {q}: Δ={d:+.3f}  base={base_per_item[q]:.2f}→cand={cand_per_item[q]:.2f}{tag}")

    print("\n" + "=" * 72)
    print(f"  CI 定义: bootstrap_ci_lower (n_boot=1000, seed=42) 第 2.5 百分位 = 双侧 95% CI 下界")
    print(f"  晋升标准: ci_lower > 0  (evolver dual_gate)")
    print(f"  口径: eval_paired (cand vs base 同 EVAL_TEMP=0.3, 同 items, 无 deadline, 不丢题)")
    print("=" * 72)


if __name__ == "__main__":
    main()

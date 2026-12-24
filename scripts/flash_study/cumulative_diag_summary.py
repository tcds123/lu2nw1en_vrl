#!/usr/bin/env python3
"""Flash Thinking study — 累积进化诊断汇总 (Phase D, 2026-12-21).

独立诊断: 在固定 32K 预算下, 直接配对评估 iter1 skill vs iter2 skill (test106, k=3),
回答用户最看重的研究问题: **局部晋升信号 (leaf-eval vsL delta) 与全局泛化收益 (test106 配对 delta) 的偏离**.

这不是三臂主实验的一部分, 不改变主实验结论. 仅用于:
  1. iter1 → iter2 是否产生真实的 test106 级累积增益 (vs leaf-eval 高估)
  2. 偏离的结构: 哪些题 iter2 比 iter1 好/差, 是否集中在 Meta 题
  3. 为下一版 Evolver 算法创新提供证据 (局部选择可靠性问题)

用法: python scripts/flash_study/cumulative_diag_summary.py --base outputs/.../cumulative_diag
"""
from __future__ import annotations
import argparse, json, os, sys

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, f"{ROOT}/rl/train/verl1/skill_evolution/runf_lib")
from tf_global_v2_math import bootstrap_ci_lower, is_meta_item, load_split

SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
META_TEXT = "one of the remaining options is correct, but a stronger result can be proven"


def load_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="cumulative_diag 目录")
    a = ap.parse_args()

    r1 = {r["id"]: r for r in load_rows(os.path.join(a.base, "iter1_32K.jsonl"))}
    r2 = {r["id"]: r for r in load_rows(os.path.join(a.base, "iter2_32K.jsonl"))}

    common = sorted(set(r1) & set(r2))
    # 排除 infra_fail 题 (基础设施弃题 ≠ 数学错误)
    excl = [q for q in common if r1[q].get("infra_fail") or r2[q].get("infra_fail")]
    common_clean = [q for q in common if q not in set(excl)]

    print("=" * 80)
    print("累积进化诊断: iter1 vs iter2 @32K (test106, k=3, 独立诊断)")
    print("=" * 80)
    print(f"  iter1 题数: {len(r1)}, iter2 题数: {len(r2)}, 共同: {len(common)}, 排除 infra_fail: {len(excl)}")
    print(f"  进入配对比较: {len(common_clean)} 题")

    if not common_clean:
        print("  ⚠ 无共同题可比较.")
        return

    # ── 1. 总体配对增益 ──
    pr1 = sum(r1[q]["pass_rate"] for q in common_clean) / len(common_clean)
    pr2 = sum(r2[q]["pass_rate"] for q in common_clean) / len(common_clean)
    per_item = {q: [r2[q]["pass_rate"] - r1[q]["pass_rate"]] for q in common_clean}
    deltas = [v[0] for v in per_item.values()]
    mean_delta = sum(deltas) / len(deltas)
    ci = bootstrap_ci_lower(per_item)

    print(f"\n【1. 总体】")
    print(f"  iter1 mean_pass = {pr1:.4f}")
    print(f"  iter2 mean_pass = {pr2:.4f}")
    print(f"  Δ(iter2 - iter1) = {mean_delta:+.4f}  CI_lower = {ci:+.4f}  显著? {'✅' if ci > 0 else '❌'}")

    # ── 2. 增益结构: Meta vs Non-Meta ──
    print(f"\n【2. 增益结构 (Meta vs Non-Meta)】")
    items = load_split(SPLIT, "test", shuffle_seed=0)
    item_by_id = {str(it["id"]): it for it in items}
    meta_qs = [q for q in common_clean if is_meta_item(item_by_id.get(q, {}))]
    nonmeta_qs = [q for q in common_clean if q not in set(meta_qs)]

    for label, qs in [("Meta", meta_qs), ("Non-Meta", nonmeta_qs)]:
        if not qs:
            print(f"  {label}: 0 题")
            continue
        pi = {q: [r2[q]["pass_rate"] - r1[q]["pass_rate"]] for q in qs}
        ds = [v[0] for v in pi.values()]
        md = sum(ds) / len(ds)
        ci_m = bootstrap_ci_lower(pi) if len(qs) > 1 else ds[0]
        n_better = sum(1 for d in ds if d > 0)
        n_worse = sum(1 for d in ds if d < 0)
        n_same = sum(1 for d in ds if d == 0)
        print(f"  {label}: n={len(qs)} Δ={md:+.4f} CI={ci_m:+.4f} "
              f"(better={n_better} worse={n_worse} same={n_same})")

    # ── 3. 逐题 delta (变化最大的题) ──
    print(f"\n【3. 变化最大的题 (|Δ| >= 0.3)】")
    big = sorted(per_item.items(), key=lambda kv: abs(kv[1][0]), reverse=True)
    for q, d in big[:15]:
        if abs(d[0]) < 0.3:
            break
        meta_flag = "Meta" if q in set(meta_qs) else "    "
        print(f"  {q} [{meta_flag}] iter1={r1[q]['pass_rate']:.2f} → iter2={r2[q]['pass_rate']:.2f} "
              f"Δ={d[0]:+.2f} trunc1={r1[q].get('truncated')} trunc2={r2[q].get('truncated')}")

    # ── 4. 局部—全局偏离分析 (核心研究问题) ──
    # ★ 口径修正 (用户反馈): 必须比较同一候选相对于同一父本的收益.
    #   不能直接将单个候选的 leaf delta 与最终融合 Skill 的全局收益相减 —
    #   leaf delta 的候选是某 facet 候选, 而 iter2 是 crossover/overlay 合并后的最终 skill, 两者不是同一个东西.
    #
    # 本诊断能严谨回答的是【口径B: 迭代级选择偏差】:
    #   iter1 skill vs iter2 skill, 在 leaf-eval 诊断子集 vs test106 全集上的 delta 差异.
    #   这衡量"诊断子集 vs 全集"的选择偏差, 而非"单候选 vs 融合"的混淆.
    #
    # 【口径A: 候选级偏离】需要单候选在 test106 全局评估, 本诊断不直接做 (需额外评估, 留作后续).
    print(f"\n【4. 局部—全局偏离分析 (核心研究问题)】")
    print(f"  ★ 口径说明: 本节比较的是【迭代级】偏离 (iter1→iter2 在不同子集上的 delta 差异),")
    print(f"    不是【候选级】偏离 (单候选 leaf vs 全局). 后者需对单候选单独跑 test106, 留作后续.")

    # 4a. 迭代级: iter2 vs iter1 在 test106 全集上的 delta (已在 §1 算出)
    print(f"\n  【4a. test106 全集 (本诊断, n={len(common_clean)})】")
    print(f"    Δ(iter2 - iter1) @32K = {mean_delta:+.4f}  CI = {ci:+.4f}  显著? {'✅' if ci > 0 else '❌'}")

    # 4b. 迭代级: iter2 vs iter1 在 Meta 子集上的 delta (已在 §2 算出)
    if meta_qs:
        meta_delta = sum(r2[q]["pass_rate"] - r1[q]["pass_rate"] for q in meta_qs) / len(meta_qs)
        print(f"\n  【4b. Meta 子集 (n={len(meta_qs)})】")
        print(f"    Δ(iter2 - iter1) @32K = {meta_delta:+.4f}")

    # 4c. 迭代级: iter2 vs iter1 在 Non-Meta 子集上的 delta
    if nonmeta_qs:
        nonmeta_delta = sum(r2[q]["pass_rate"] - r1[q]["pass_rate"] for q in nonmeta_qs) / len(nonmeta_qs)
        print(f"\n  【4c. Non-Meta 子集 (n={len(nonmeta_qs)})】")
        print(f"    Δ(iter2 - iter1) @32K = {nonmeta_delta:+.4f}")

    # 4d. Evolver 内部 leaf-eval 声明 (仅作参考, 不直接与上面的 delta 相减)
    orch_dir = os.path.join(os.path.dirname(a.base), "orchestrator")
    launch_log = os.path.join(orch_dir, "evolver_launch_log_final.txt")
    promote_deltas = {}
    if os.path.exists(launch_log):
        import re
        for line in open(launch_log, encoding="utf-8", errors="ignore"):
            m = re.search(r"facet\[([^\]]+)\] N=2 cand: vsL\(delta=([+-]?[\d.]+) ci=([+-]?[\d.]+)\) \| PROMOTE", line)
            if m:
                promote_deltas[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    print(f"\n  【4d. Evolver 内部 leaf-eval 声明 (参考, 非同口径, 不可直接相减)】")
    if promote_deltas:
        for fc, (d, c) in promote_deltas.items():
            print(f"    {fc}: leaf vsL delta={d:+.3f} ci={c:+.3f} (单候选 vs 父本, 诊断子集)")
        print(f"    ⚠ 这些是【单候选 vs 父本】在诊断子集上的 delta,")
        print(f"    而 4a/4b/4c 是【iter2 融合 skill vs iter1】在 test106 上的 delta —")
        print(f"    候选对象不同 (facet候选 vs 融合skill), 评估集不同 (诊断子集 vs test106),")
        print(f"    故不可直接相减. 候选级偏离需对单候选单独跑 test106 (留作后续).")
    else:
        print(f"    ⚠ 未从 launch.log 提取到 PROMOTE 记录")

    # 4e. 选择偏差量化: Meta vs Non-Meta delta 差异 (迭代级, 可比)
    if meta_qs and nonmeta_qs:
        sel_bias = meta_delta - nonmeta_delta
        print(f"\n  【4e. 选择偏差 (迭代级, 可比)】")
        print(f"    Meta Δ - Non-Meta Δ = {meta_delta:+.4f} - {nonmeta_delta:+.4f} = {sel_bias:+.4f}")
        print(f"    → 若 > 0: iter2 的增益集中在 Meta 题, Non-Meta 无收益甚至有害")
        print(f"    → 这量化了 skill 策略的作用域: 局部有效 (Meta) vs 全局泛化 (Non-Meta)")

    # 保存
    out = os.path.join(a.base, "cumulative_diag_summary.json")
    result = {
        "n_iter1": len(r1), "n_iter2": len(r2), "n_common": len(common),
        "n_excl_infra": len(excl), "n_compared": len(common_clean),
        "iter1_mean_pass": pr1, "iter2_mean_pass": pr2,
        "delta_test106": mean_delta, "ci_lower": ci, "significant": ci > 0,
        "meta_n": len(meta_qs),
        "meta_delta": sum(r2[q]["pass_rate"] - r1[q]["pass_rate"] for q in meta_qs) / len(meta_qs) if meta_qs else None,
        "nonmeta_n": len(nonmeta_qs),
        "nonmeta_delta": sum(r2[q]["pass_rate"] - r1[q]["pass_rate"] for q in nonmeta_qs) / len(nonmeta_qs) if nonmeta_qs else None,
        "leaf_eval_promoted_reference": {k: {"delta": d, "ci": c} for k, (d, c) in promote_deltas.items()} if promote_deltas else None,
        "leaf_eval_caveat": "单候选vs父本(诊断子集) vs iter2融合skill vs iter1(test106) — 候选对象/评估集均不同, 不可直接相减",
        "selection_bias_meta_vs_nonmeta": (meta_delta - nonmeta_delta) if (meta_qs and nonmeta_qs) else None,
    }
    json.dump(result, open(out, "w"), ensure_ascii=False, indent=2)
    print(f"\n诊断结果已保存: {out}")


if __name__ == "__main__":
    main()

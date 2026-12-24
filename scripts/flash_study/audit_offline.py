#!/usr/bin/env python3
"""离线审计: 三臂九配置统一评估完整性 + 逐题配对 bootstrap CI + 收益来源分解.
不修改算法, 不干预运行中的评估, 纯读 outputs/flash_thinking_study_20261216/unified_eval/.
Usage: python3 scripts/flash_study/audit_offline.py [--base DIR] [--out FILE]
"""
from __future__ import annotations
import argparse, json, os, sys, random, math
from collections import defaultdict

# ── Meta 判定 (与 runf_lib/tf_global_v2_math.py is_meta_item 同口径) ──
META_TEXT = "one of the remaining options is correct, but a stronger result can be proven"

ARMS = ["S0", "SkillOpt", "Evolver"]
BUDGETS = [16384, 32768, 65536]
BUDGET_LABEL = {16384: "16K", 32768: "32K", 65536: "64K"}


def load_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def load_samples(path):
    return load_rows(path) if os.path.exists(path) else []


def bootstrap_ci_lower(deltas, n_boot=10000, seed=42):
    """per-item mean deltas 的 bootstrap 95% CI lower bound (双侧).
    deltas: list of per-item delta (cand - base). 返回 (mean, ci_lower, n)."""
    n = len(deltas)
    if n == 0:
        return 0.0, 0.0, 0
    mean = sum(deltas) / n
    if n == 1:
        return mean, mean, n
    rng = random.Random(seed)
    lowers = []
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        lowers.append(sum(sample) / n)
    lowers.sort()
    # 2.5th percentile = 双侧 95% CI lower
    idx = int(0.025 * n_boot)
    return mean, lowers[idx], n


def paired_delta(base_rows, cand_rows, exclude_infra=True):
    """逐题配对: cand_pass_rate - base_pass_rate. 按 id 对齐.
    exclude_infra: 任一侧 infra_fail 的题排除出 delta (用户要求: 不把基础设施弃题计入数学错误).
    返回 (deltas_list, n_excl, n_pair, meta_deltas, nonmeta_deltas, ids)."""
    base_map = {r["id"]: r for r in base_rows}
    cand_map = {r["id"]: r for r in cand_rows}
    common = sorted(set(base_map) & set(cand_map))
    deltas, meta_d, nonmeta_d = [], [], []
    n_excl = 0
    ids = []
    for qid in common:
        b, c = base_map[qid], cand_map[qid]
        if exclude_infra and (b.get("infra_fail") or c.get("infra_fail")):
            n_excl += 1
            continue
        d = c["pass_rate"] - b["pass_rate"]
        deltas.append(d)
        ids.append(qid)
        # Meta 分解需 samples 或 item 的 choices — 这里用 gold/pred 粗判不了, 需外部传入 meta_set
    return deltas, n_excl, len(deltas), ids


def compute_pass_rate_stats(rows):
    """题级: mean pass_rate, full_pass(pr=1), truncated 题数, infra_fail 题数."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    pr = [r["pass_rate"] for r in rows]
    nf = sum(1 for v in pr if v == 1.0)
    nt = sum(1 for r in rows if r.get("truncated"))
    ni = sum(1 for r in rows if r.get("infra_fail"))
    return {
        "n": n, "mean_pr": sum(pr) / n, "full_pass": nf, "full_pass_pct": nf / n * 100,
        "truncated": nt, "truncated_pct": nt / n * 100, "infra_fail": ni,
    }


def load_meta_set(base_dir):
    """从 SPLIT 加载 test 题, 判定 meta. 依赖 runf_lib.tf_global_v2_math.is_meta_item."""
    sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
    sys.path.insert(0, "/data/zhuldz/skillopt")
    try:
        import tf_global_v2_math as m
        split = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
        items = m.load_split(split, "test", shuffle_seed=0)
        meta_set = m.meta_qid_set(items)
        all_ids = {str(it["id"]) for it in items}
        return meta_set, all_ids
    except Exception as e:
        print(f"[audit] ⚠ 无法加载 meta_set: {e}", file=sys.stderr)
        return set(), set()


def flip_analysis(base_rows, cand_rows, exclude_infra=True):
    """错转对 / 对转错: 同题 base pass_rate vs cand pass_rate 的样本级翻转.
    需 samples.jsonl 逐样本 em. 返回 (c2w_base_to_cand, w2c_base_to_cand) 题级计数."""
    base_samp = defaultdict(list)
    cand_samp = defaultdict(list)
    # samples 路径在外部构造
    return base_samp, cand_samp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="outputs/flash_thinking_study_20261216/unified_eval")
    ap.add_argument("--out", default="outputs/flash_thinking_study_20261216/audit/audit_report.json")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    # ── 1. 加载 meta_set ──
    meta_set, all_test_ids = load_meta_set(a.base)
    print(f"[audit] test 题 {len(all_test_ids)} 个, meta 题 {len(meta_set)} 个 ({len(meta_set)/max(1,len(all_test_ids))*100:.1f}%)")

    # ── 2. 加载九配置 ──
    data = {}  # data[arm][budget] = rows
    samples = {}  # samples[arm][budget] = sample_rows
    for arm in ARMS:
        data[arm] = {}
        samples[arm] = {}
        for bud in BUDGETS:
            fp = os.path.join(a.base, f"{arm}_{bud}.jsonl")
            sp = fp + ".samples.jsonl"
            data[arm][bud] = load_rows(fp)
            samples[arm][bud] = load_samples(sp)

    report = {"section": {}, "config": {}}

    # ── 3. §1 完整性核验 ──
    print("\n" + "=" * 70)
    print("§1 九配置完整性核验")
    print("=" * 70)
    sec1 = []
    print(f"{'配置':<20} {'n题':>5} {'n样本':>7} {'mean_pr':>8} {'full%':>6} {'trunc%':>7} {'infra':>6} {'采样/题':>7}")
    for arm in ARMS:
        for bud in BUDGETS:
            rows = data[arm][bud]
            samp = samples[arm][bud]
            st = compute_pass_rate_stats(rows)
            samp_per_q = len(samp) / max(1, len(rows)) if rows else 0
            label = f"{arm}@{BUDGET_LABEL[bud]}"
            print(f"{label:<20} {st.get('n',0):>5} {len(samp):>7} {st.get('mean_pr',0):>8.4f} "
                  f"{st.get('full_pass_pct',0):>6.1f} {st.get('truncated_pct',0):>7.1f} {st.get('infra_fail',0):>6} {samp_per_q:>7.2f}")
            sec1.append({"config": label, **st, "n_samples": len(samp), "samples_per_q": round(samp_per_q, 2)})
            report["config"][label] = st
    report["section"]["s1_completeness"] = sec1

    # ── 4. §2 题号覆盖一致性 ──
    print("\n" + "=" * 70)
    print("§2 题号覆盖一致性 (九配置是否同一批题)")
    print("=" * 70)
    id_sets = {}
    for arm in ARMS:
        for bud in BUDGETS:
            id_sets[f"{arm}_{bud}"] = {r["id"] for r in data[arm][bud]}
    ref_key = "S0_16384"
    ref_ids = id_sets.get(ref_key, set())
    print(f"参照 {ref_key}: {len(ref_ids)} 题")
    sec2 = []
    all_same = True
    for k, ids in id_sets.items():
        missing = ref_ids - ids
        extra = ids - ref_ids
        same = (len(missing) == 0 and len(extra) == 0)
        if not same:
            all_same = False
        sec2.append({"config": k, "n": len(ids), "same_as_ref": same, "missing": len(missing), "extra": len(extra)})
        if not same:
            print(f"  {k}: {len(ids)} 题, ⚠ 与参照不同 (缺 {len(missing)}, 多 {len(extra)})")
    if all_same:
        # 找已完成的 (满106) 看是否完全一致
        done_keys = [k for k, ids in id_sets.items() if len(ids) == len(ref_ids)]
        print(f"  已完成配置 {len(done_keys)} 个, 题号集与参照一致: {all_same}")
        # 检查是否覆盖 test 全集
        if ref_ids and all_test_ids:
            cov = len(ref_ids & all_test_ids)
            print(f"  覆盖 test 全集: {cov}/{len(all_test_ids)} ({cov/max(1,len(all_test_ids))*100:.1f}%)")
    report["section"]["s2_coverage"] = sec2

    # ── 5. §3 逐题配对 bootstrap CI ──
    print("\n" + "=" * 70)
    print("§3 逐题配对 bootstrap CI (排除 infra_fail, n_boot=10000)")
    print("=" * 70)
    sec3 = []
    # 5a. 同臂跨预算 (vs S0@16K 锚点) + 同预算跨臂 (vs S0)
    pairs = []
    # 同预算跨臂: SkillOpt vs S0, Evolver vs S0 (每预算)
    for bud in BUDGETS:
        pairs.append((f"S0@{BUDGET_LABEL[bud]}", f"SkillOpt@{BUDGET_LABEL[bud]}", "SkillOpt-S0"))
        pairs.append((f"S0@{BUDGET_LABEL[bud]}", f"Evolver@{BUDGET_LABEL[bud]}", "Evolver-S0"))
        pairs.append((f"SkillOpt@{BUDGET_LABEL[bud]}", f"Evolver@{BUDGET_LABEL[bud]}", "SkillOpt-Evolver"))
    # 跨预算 frontier: SkillOpt@16K vs S0@32K, SkillOpt@32K vs S0@64K 等
    pairs.append(("S0@32K", "SkillOpt@16K", "frontier:SkillOpt@16K vs S0@32K"))
    pairs.append(("S0@64K", "SkillOpt@32K", "frontier:SkillOpt@32K vs S0@64K"))
    pairs.append(("S0@64K", "SkillOpt@64K", "frontier:SkillOpt@64K vs S0@64K"))

    print(f"{'对比':<42} {'Δmean':>8} {'CI_low':>8} {'n_pair':>7} {'n_excl':>7} {'显著?':>6}")
    for base_lbl, cand_lbl, name in pairs:
        ba, bb = base_lbl.split("@"); ca, cb = cand_lbl.split("@")
        bmap = {"16K": 16384, "32K": 32768, "64K": 65536}
        base_rows = data.get(ba, {}).get(bmap[bb], [])
        cand_rows = data.get(ca, {}).get(bmap[cb], [])
        deltas, n_excl, n_pair, ids = paired_delta(base_rows, cand_rows, exclude_infra=True)
        mean, ci_low, _ = bootstrap_ci_lower(deltas)
        sig = "✓" if ci_low > 0 else ("✗" if ci_low < 0 else "~")
        print(f"{name:<42} {mean:>+8.4f} {ci_low:>+8.4f} {n_pair:>7} {n_excl:>7} {sig:>6}")
        sec3.append({"pair": name, "base": base_lbl, "cand": cand_lbl,
                     "delta_mean": round(mean, 4), "ci_lower": round(ci_low, 4),
                     "n_pair": n_pair, "n_excl": n_excl, "significant": ci_low > 0})
    report["section"]["s3_paired_ci"] = sec3

    # ── 6. §4 Meta / Non-Meta 分解 ──
    print("\n" + "=" * 70)
    print("§4 Meta / Non-Meta 分解 (同预算 SkillOpt vs S0, Evolver vs S0)")
    print("=" * 70)
    sec4 = []
    if meta_set:
        print(f"meta 集: {len(meta_set)} 题")
        for bud in BUDGETS:
            for cand_arm in ["SkillOpt", "Evolver"]:
                base_rows = data["S0"][bud]
                cand_rows = data[cand_arm][bud]
                base_map = {r["id"]: r for r in base_rows}
                cand_map = {r["id"]: r for r in cand_rows}
                common = sorted(set(base_map) & set(cand_map))
                meta_d, nonmeta_d = [], []
                n_excl = 0
                for qid in common:
                    b, c = base_map[qid], cand_map[qid]
                    if b.get("infra_fail") or c.get("infra_fail"):
                        n_excl += 1; continue
                    d = c["pass_rate"] - b["pass_rate"]
                    (meta_d if qid in meta_set else nonmeta_d).append(d)
                m_mean, m_ci, m_n = bootstrap_ci_lower(meta_d)
                nm_mean, nm_ci, nm_n = bootstrap_ci_lower(nonmeta_d)
                label = f"{cand_arm}-S0@{BUDGET_LABEL[bud]}"
                print(f"{label:<28} Meta: Δ={m_mean:+.4f} CI={m_ci:+.4f} n={m_n} | NonMeta: Δ={nm_mean:+.4f} CI={nm_ci:+.4f} n={nm_n}")
                sec4.append({"pair": label, "budget": bud,
                             "meta_delta": round(m_mean, 4), "meta_ci": round(m_ci, 4), "meta_n": m_n,
                             "nonmeta_delta": round(nm_mean, 4), "nonmeta_ci": round(nm_ci, 4), "nonmeta_n": nm_n})
    else:
        print("  ⚠ 无 meta_set, 跳过")
    report["section"]["s4_meta_decomp"] = sec4

    # ── 7. §5 截断 / 答案格式 / 错转对分解 (样本级) ──
    print("\n" + "=" * 70)
    print("§5 样本级分解: 截断/解析/错转对 (SkillOpt vs S0, Evolver vs S0 @32K)")
    print("=" * 70)
    sec5 = []
    bud = 32768  # 聚焦 32K (增益最大档)
    for cand_arm in ["SkillOpt", "Evolver"]:
        base_s = {(s["id"], s["sample_idx"]): s for s in samples["S0"][bud]}
        cand_s = {(s["id"], s["sample_idx"]): s for s in samples[cand_arm][bud]}
        common_keys = sorted(set(base_s) & set(cand_s))
        # 样本级翻转 (同题同样本序号)
        c2w = w2c = cc = ww = 0  # base对→cand错, base错→cand对, 都对, 都错
        b_trunc = c_trunc = 0
        b_parse_fail = c_parse_fail = 0
        for k in common_keys:
            b, c = base_s[k], cand_s[k]
            be, ce = b.get("em", 0), c.get("em", 0)
            if be and not ce: c2w += 1
            elif not be and ce: w2c += 1
            elif be and ce: cc += 1
            else: ww += 1
            if b.get("truncated"): b_trunc += 1
            if c.get("truncated"): c_trunc += 1
            if b.get("parse_status") not in ("parsed", "ok"): b_parse_fail += 1
            if c.get("parse_status") not in ("parsed", "ok"): c_parse_fail += 1
        n = len(common_keys)
        label = f"{cand_arm}-S0@32K"
        print(f"{label}: n_samples={n}")
        print(f"  翻转: base对→cand错={c2w}  base错→cand对={w2c}  都对={cc}  都错={ww}")
        print(f"  净改善={w2c-c2w}  截断 base={b_trunc} cand={c_trunc}  解析失败 base={b_parse_fail} cand={c_parse_fail}")
        sec5.append({"pair": label, "n_samples": n, "base_correct_cand_wrong": c2w,
                     "base_wrong_cand_correct": w2c, "both_correct": cc, "both_wrong": ww,
                     "net_gain": w2c - c2w, "base_truncated": b_trunc, "cand_truncated": c_trunc,
                     "base_parse_fail": b_parse_fail, "cand_parse_fail": c_parse_fail})
    report["section"]["s5_sample_flip"] = sec5

    # ── 8. §6 排名汇总 (暂记为待验证假设) ──
    print("\n" + "=" * 70)
    print("§6 排名汇总 (★ 暂记为待验证假设, 审计完成后冻结)")
    print("=" * 70)
    ranking = []
    for bud in BUDGETS:
        order = sorted(ARMS, key=lambda a: compute_pass_rate_stats(data[a][bud]).get("mean_pr", 0), reverse=True)
        vals = {a: compute_pass_rate_stats(data[a][bud]).get("mean_pr", 0) for a in ARMS}
        line = f"@{BUDGET_LABEL[bud]}: " + " > ".join(f"{a}({vals[a]:.4f})" for a in order)
        print(line)
        ranking.append({"budget": bud, "order": order, "values": vals})
    report["section"]["s6_ranking"] = ranking
    report["meta_set_size"] = len(meta_set)
    report["test_set_size"] = len(all_test_ids)
    report["note"] = "排名与机制解释暂记为待验证假设. 审计完成后冻结跨模型正式实验协议."

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[audit] 报告 → {a.out}")


if __name__ == "__main__":
    main()

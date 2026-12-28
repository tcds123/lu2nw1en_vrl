#!/usr/bin/env python3
"""
Evolver-AR 阶段 D: Val53×3 配对评价 + 晋升判定
比较候选 (AR1/AR2) vs 父本在 Val53 上的配对表现.

复用:
  - meta_set_full177.json (85 Meta qids: train12+val27+test46)
  - unified_eval 的 jsonl 输出格式 (id, pass_rate, n_pass, n_samples, ...)
  - bootstrap_ci_lower (tf_global_v2_math)

晋升依据 (2026-12-25 恢复原定协议): 总体 mean_pass 严格 > 父本 (点估计);
题级配对 95% CI 仅记录, 不作为硬门控.  (原版误加 "AND ci_lower>0", 已移除)
分层: Meta27 / Normal26 (Val53 的 Meta 子集)
"""
import sys, os, json, hashlib, datetime, math, random
sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

def bootstrap_ci(deltas, n_boot=10000, seed=42):
    """bootstrap 95% 双侧 CI, 返回 (mean, ci_lower, ci_upper). deltas: list of floats."""
    if len(deltas) < 2:
        m = deltas[0] if deltas else 0.0
        return m, m, m
    rng = random.Random(seed)
    boot = []
    n = len(deltas)
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boot.append(sum(sample) / n)
    boot.sort()
    lo = boot[int(0.025 * n_boot)]
    hi = boot[int(0.975 * n_boot)]
    return sum(deltas) / n, lo, hi

PROJ = "/data/zhuldz/lunwen"
EVOLVE_V2 = f"{PROJ}/outputs/flash_thinking_study_20261216/evolve_v2"
META_FILE = f"{PROJ}/outputs/flash_thinking_study_20261216/meta_set_full177.json"

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def load_jsonl(p):
    rows = {}
    for line in open(p):
        line = line.strip()
        if line:
            r = json.loads(line)
            rows[str(r["id"])] = r
    return rows

def load_val_meta():
    """Val53 中的 Meta qids (27 个)."""
    meta_all = set(json.load(open(META_FILE)))  # 85 qids
    # 从 val items 取交集
    sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
    from tf_global_v2_math import load_split, meta_qid_set
    SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
    val_items = load_split(SPLIT, "val", shuffle_seed=0)
    val_meta = meta_qid_set(val_items)
    return val_meta, {str(it["id"]) for it in val_items}

def stratify(rows_by_id, val_ids, val_meta):
    """按 Meta/Normal 分层统计."""
    meta_pr, normal_pr = [], []
    for qid in val_ids:
        if qid not in rows_by_id:
            continue
        pr = rows_by_id[qid]["pass_rate"]
        if qid in val_meta:
            meta_pr.append(pr)
        else:
            normal_pr.append(pr)
    all_pr = [rows_by_id[qid]["pass_rate"] for qid in val_ids if qid in rows_by_id]
    return {
        "overall": {"n": len(all_pr), "mean": sum(all_pr)/len(all_pr) if all_pr else 0,
                     "any_pass": sum(1 for p in all_pr if p > 0)},
        "meta": {"n": len(meta_pr), "mean": sum(meta_pr)/len(meta_pr) if meta_pr else 0,
                 "any_pass": sum(1 for p in meta_pr if p > 0)},
        "normal": {"n": len(normal_pr), "mean": sum(normal_pr)/len(normal_pr) if normal_pr else 0,
                   "any_pass": sum(1 for p in normal_pr if p > 0)},
    }

def paired_compare(cand_rows, parent_rows, val_ids, val_meta, n_boot=10000):
    """配对比较: 同题 pass_rate 差值 + bootstrap CI + 翻转统计."""
    deltas = []
    rescued, regressed, unchanged_correct, unchanged_wrong = [], [], [], []
    n_pass_cand, n_pass_parent = 0, 0
    for qid in val_ids:
        if qid not in cand_rows or qid not in parent_rows:
            continue
        cp = cand_rows[qid]["pass_rate"]
        pp = parent_rows[qid]["pass_rate"]
        deltas.append(cp - pp)
        # any_pass 翻转 (k 次至少 1 次对)
        ca = cand_rows[qid]["n_pass"]
        pa = parent_rows[qid]["n_pass"]
        if ca > 0 and pa == 0:
            rescued.append(qid)
        elif ca == 0 and pa > 0:
            regressed.append(qid)
        elif ca > 0 and pa > 0:
            unchanged_correct.append(qid)
        else:
            unchanged_wrong.append(qid)
        n_pass_cand += ca
        n_pass_parent += pa

    mean_delta, ci_lo, ci_hi = bootstrap_ci(deltas, n_boot=n_boot, seed=42) if deltas else (0, 0, 0)
    # 分层 delta
    meta_d = [cand_rows[q]["pass_rate"] - parent_rows[q]["pass_rate"]
              for q in val_ids if q in cand_rows and q in parent_rows and q in val_meta]
    norm_d = [cand_rows[q]["pass_rate"] - parent_rows[q]["pass_rate"]
              for q in val_ids if q in cand_rows and q in parent_rows and q not in val_meta]
    _, meta_lo, _ = bootstrap_ci(meta_d, n_boot=n_boot, seed=42) if meta_d else (0, 0, 0)
    _, norm_lo, _ = bootstrap_ci(norm_d, n_boot=n_boot, seed=42) if norm_d else (0, 0, 0)
    return {
        "n_paired": len(deltas),
        "mean_delta": mean_delta,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "n_pass_cand": n_pass_cand,
        "n_pass_parent": n_pass_parent,
        "net_pass": n_pass_cand - n_pass_parent,
        "rescued": rescued, "regressed": regressed,
        "n_rescued": len(rescued), "n_regressed": len(regressed),
        "meta_mean_delta": sum(meta_d)/len(meta_d) if meta_d else 0,
        "meta_ci_lower": meta_lo,
        "normal_mean_delta": sum(norm_d)/len(norm_d) if norm_d else 0,
        "normal_ci_lower": norm_lo,
        "meta_n": len(meta_d), "normal_n": len(norm_d),
    }

def truncation_stats(rows_by_id, val_ids):
    trunc = [qid for qid in val_ids if qid in rows_by_id and rows_by_id[qid].get("truncated")]
    total_ct = sum(rows_by_id[qid].get("n_completion_tokens", 0) or 0 for qid in val_ids if qid in rows_by_id)
    return {"n_trunc": len(trunc), "trunc_rate": len(trunc)/len(val_ids) if val_ids else 0,
            "trunc_ids": trunc, "total_completion_tokens": total_ct}

def evaluate_candidate(cand_jsonl, parent_jsonl, label):
    """评价单个候选 vs 父本."""
    val_meta, val_ids = load_val_meta()
    cand_rows = load_jsonl(cand_jsonl)
    parent_rows = load_jsonl(parent_jsonl)
    cand_strat = stratify(cand_rows, val_ids, val_meta)
    parent_strat = stratify(parent_rows, val_ids, val_meta)
    paired = paired_compare(cand_rows, parent_rows, val_ids, val_meta)
    cand_trunc = truncation_stats(cand_rows, val_ids)
    parent_trunc = truncation_stats(parent_rows, val_ids)

    # 晋升判定 (2026-12-25 协议恢复原定规则):
    #   Val53×3 总体准确率 (mean pass_rate) 严格 > 父本 (点估计), 题级配对 95% CI 仅记录, 不做硬门控.
    #   此前版本多加了 "AND ci_lower>0" (未授权的额外硬门控), 已移除.
    promoted = cand_strat["overall"]["mean"] > parent_strat["overall"]["mean"]

    result = {
        "label": label,
        "cand_overall_mean": cand_strat["overall"]["mean"],
        "parent_overall_mean": parent_strat["overall"]["mean"],
        "cand_strat": cand_strat,
        "parent_strat": parent_strat,
        "paired": paired,
        "cand_truncation": cand_trunc,
        "parent_truncation": parent_trunc,
        "promoted": promoted,
        "promotion_basis": "overall_mean_strict_gt_parent (paired 95% CI recorded, not a gate)",
    }
    return result

def main():
    print(f"[{now()}] === Evolver-AR 阶段D: Val53 配对评价 ===")
    parent_jsonl = f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl"

    # 找所有候选 Val53 jsonl
    results = {}
    for label, cand_jsonl in [("AR1", f"{EVOLVE_V2}/AR1_val53_32768.jsonl"),
                              ("AR2", f"{EVOLVE_V2}/AR2_val53_32768.jsonl")]:
        if not os.path.exists(cand_jsonl):
            print(f"[{now()}] {label}: 未找到 {cand_jsonl}, 跳过")
            continue
        if not os.path.exists(parent_jsonl):
            print(f"[{now()}] ⚠ 父本基线 {parent_jsonl} 不存在, 中止")
            return
        print(f"[{now()}] 评价 {label} vs 父本 ...")
        results[label] = evaluate_candidate(cand_jsonl, parent_jsonl, label)
        r = results[label]
        print(f"[{now()}] {label}: overall {r['cand_overall_mean']:.4f} vs parent {r['parent_overall_mean']:.4f} "
              f"Δ={r['paired']['mean_delta']:+.4f} CI[{r['paired']['ci_lower']:+.4f},{r['paired']['ci_upper']:+.4f}] "
              f"MetaΔ={r['paired']['meta_mean_delta']:+.4f} NormΔ={r['paired']['normal_mean_delta']:+.4f} "
              f"rescued={r['paired']['n_rescued']} regressed={r['paired']['n_regressed']} "
              f"trunc {r['cand_truncation']['n_trunc']}/{53} promoted={r['promoted']}")

    # 选晋升候选
    promoted = [l for l, r in results.items() if r["promoted"]]
    winner = None
    if promoted:
        # 多个晋升取 overall 最高
        winner = max(promoted, key=lambda l: results[l]["cand_overall_mean"])
        print(f"\n[{now()}] ✓ 晋升候选: {winner} (overall={results[winner]['cand_overall_mean']:.4f}, "
              f"CI[{results[winner]['paired']['ci_lower']:+.4f},{results[winner]['paired']['ci_upper']:+.4f}] 仅记录)")
    else:
        print(f"\n[{now()}] ✗ 无候选点估计严格超过父本, 保留父本, 报告失败")

    report = {"ts": now(), "parent_jsonl": parent_jsonl, "results": results,
              "promoted_labels": promoted, "winner": winner,
              "parent_path": f"{PROJ}/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md"}
    report_path = f"{EVOLVE_V2}/evolver_ar_stageD_report.json"
    json.dump(report, open(report_path, "w"), ensure_ascii=False, indent=2)
    print(f"\n[{now()}] 报告已存: {report_path}")

    # 打印汇总表
    print(f"\n{'='*70}")
    print(f"{'候选':6} {'Overall':>8} {'Δ':>8} {'CI_low':>8} {'MetaΔ':>8} {'NormΔ':>8} {'救回':>5} {'回退':>5} {'截断':>5} {'晋升':>5}")
    print(f"{'-'*70}")
    print(f"{'父本':6} {results.get('AR1',results.get('AR2',{})).get('parent_overall_mean',0):>8.4f} {'(base)':>8} {'':>8} {'':>8} {'':>8} {'':>5} {'':>5} {results.get('AR1',results.get('AR2',{})).get('parent_truncation',{}).get('n_trunc',0):>5} {'':>5}")
    for label, r in results.items():
        print(f"{label:6} {r['cand_overall_mean']:>8.4f} {r['paired']['mean_delta']:>+8.4f} {r['paired']['ci_lower']:>+8.4f} {r['paired']['meta_mean_delta']:>+8.4f} {r['paired']['normal_mean_delta']:>+8.4f} {r['paired']['n_rescued']:>5} {r['paired']['n_regressed']:>5} {r['cand_truncation']['n_trunc']:>5} {'✓' if r['promoted'] else '✗':>5}")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()

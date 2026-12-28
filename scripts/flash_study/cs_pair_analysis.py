#!/usr/bin/env python3
"""
CS 阶段一: E vs AR2 逐题配对变化分析 (0 API)
- Normal26/Meta27 分层统计
- 每题 0-3 次正确作答转移矩阵
- 改善/持平/回退题数
- 0/3→3/3 稳定救回
- 收益集中度 (Gini)
- 分层题级配对 bootstrap 95% CI
- 分层修订效应差异
- Token 和截断情况
"""
import sys, os, json, random, math, csv
sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

PROJ = "/data/zhuldz/lunwen"
EVOLVE_V2 = f"{PROJ}/outputs/flash_thinking_study_20261216/evolve_v2"
CS_DIR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/cs"
META_FILE = f"{PROJ}/outputs/flash_thinking_study_20261216/meta_set_full177.json"

os.makedirs(f"{CS_DIR}/reports", exist_ok=True)

def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def load_samples(p):
    sp = p + ".samples.jsonl"
    return [json.loads(l) for l in open(sp) if l.strip()] if os.path.exists(sp) else []

def get_val_meta():
    from tf_global_v2_math import load_split, meta_qid_set
    SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
    val_items = load_split(SPLIT, "val", shuffle_seed=0)
    return meta_qid_set(val_items), {str(it["id"]) for it in val_items}

def bootstrap_ci(deltas, n_boot=10000, seed=42):
    if not deltas: return 0.0, 0.0, 0.0
    n = len(deltas); rng = random.Random(seed)
    boots = sorted(sum(deltas[rng.randrange(n)] for _ in range(n))/n for _ in range(n_boot))
    return sum(deltas)/n, boots[int(0.025*n_boot)], boots[int(0.975*n_boot)]

def gini(values):
    """收益集中度: 0=均匀, 1=集中于一题"""
    if not values or sum(values)==0: return 0.0
    v = sorted(abs(x) for x in values)
    n = len(v); cum = 0; total = sum(v)
    for i, x in enumerate(v, 1): cum += i * x
    return (2*cum)/(n*total) - (n+1)/n

def main():
    print("=== CS 阶段一: E vs AR2 逐题配对分析 ===", flush=True)
    val_meta, val_ids = get_val_meta()
    print(f"Val53: {len(val_ids)}题, Meta={len(val_meta)}, Normal={len(val_ids-val_meta)}", flush=True)

    e_rows = {str(r["id"]): r for r in load_jsonl(f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl")}
    ar2_rows = {str(r["id"]): r for r in load_jsonl(f"{EVOLVE_V2}/AR2_val53_32768.jsonl")}
    e_samples = load_samples(f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl")
    ar2_samples = load_samples(f"{EVOLVE_V2}/AR2_val53_32768.jsonl")

    common = sorted(set(e_rows) & set(ar2_rows) & val_ids)
    print(f"共同题数: {len(common)}", flush=True)

    # ── 转移矩阵: E_n_pass -> AR2_n_pass ──
    meta_qids = val_meta
    normal_qids = val_ids - val_meta

    results = {"overall": {}, "meta": {}, "normal": {}}
    for label, qids in [("overall", set(common)), ("meta", set(common)&meta_qids), ("normal", set(common)&normal_qids)]:
        qlist = sorted(qids)
        if not qlist: continue
        # 转移矩阵 4x4 (0-3)
        trans = [[0]*4 for _ in range(4)]
        improved, same, regressed = [], [], []
        stable_rescue = []  # 0/3 -> 3/3
        deltas = []
        for q in qlist:
            e_np = e_rows[q].get("n_pass", 0)
            ar2_np = ar2_rows[q].get("n_pass", 0)
            trans[e_np][ar2_np] += 1
            d = ar2_np - e_np
            deltas.append(d)
            if d > 0: improved.append((q, e_np, ar2_np))
            elif d < 0: regressed.append((q, e_np, ar2_np))
            else: same.append((q, e_np))
            if e_np == 0 and ar2_np == 3: stable_rescue.append(q)

        mean, lo, hi = bootstrap_ci(deltas)
        e_total = sum(e_rows[q]["n_pass"] for q in qlist)
        ar2_total = sum(ar2_rows[q]["n_pass"] for q in qlist)
        e_mean = e_total / len(qlist) / 3
        ar2_mean = ar2_total / len(qlist) / 3

        results[label] = {
            "n": len(qlist), "e_n_pass": e_total, "ar2_n_pass": ar2_total,
            "e_mean": round(e_mean, 4), "ar2_mean": round(ar2_mean, 4),
            "delta_mean": round(mean, 4), "ci_lower": round(lo, 4), "ci_upper": round(hi, 4),
            "net_pass": ar2_total - e_total,
            "improved": len(improved), "same": len(same), "regressed": len(regressed),
            "stable_rescue_0to3": len(stable_rescue),
            "gini": round(gini(deltas), 4),
            "trans_matrix": trans,
        }
        print(f"\n[{label}] n={len(qlist)} E={e_total}/{len(qlist)*3} AR2={ar2_total}/{len(qlist)*3} "
              f"Δ={mean:+.4f} CI[{lo:+.4f},{hi:+.4f}] net={ar2_total-e_total:+d}", flush=True)
        print(f"  改善{len(improved)} 持平{len(same)} 回退{len(regressed)} 稳定救回(0→3){len(stable_rescue)} Gini={gini(deltas):.3f}", flush=True)
        print(f"  转移矩阵(E行→AR2列):", flush=True)
        for i in range(4):
            print(f"    E={i}: {trans[i]}", flush=True)
        if improved:
            print(f"  改善题: {[(q,e,a) for q,e,a in improved]}", flush=True)
        if regressed:
            print(f"  回退题: {[(q,e,a) for q,e,a in regressed]}", flush=True)

    # ── Token 和截断 ──
    e_trunc = sum(1 for s in e_samples if s.get("finish_reason")=="length")
    ar2_trunc = sum(1 for s in ar2_samples if s.get("finish_reason")=="length")
    e_tok = sum(s.get("completion_tokens", s.get("n_completion_tokens",0)) for s in e_samples)/len(e_samples) if e_samples else 0
    ar2_tok = sum(s.get("completion_tokens", s.get("n_completion_tokens",0)) for s in ar2_samples)/len(ar2_samples) if ar2_samples else 0
    results["tokens"] = {"e_trunc": e_trunc, "ar2_trunc": ar2_trunc,
                         "e_trunc_rate": round(e_trunc/len(e_samples),4) if e_samples else 0,
                         "ar2_trunc_rate": round(ar2_trunc/len(ar2_samples),4) if ar2_samples else 0,
                         "e_mean_tok": round(e_tok), "ar2_mean_tok": round(ar2_tok)}
    print(f"\n截断: E={e_trunc}/159 AR2={ar2_trunc}/159 | Token: E={e_tok:.0f} AR2={ar2_tok:.0f}", flush=True)

    # ── 分层修订效应差异 ──
    meta_delta = results.get("meta",{}).get("delta_mean",0)
    normal_delta = results.get("normal",{}).get("delta_mean",0)
    results["strata_diff"] = {"meta_delta": meta_delta, "normal_delta": normal_delta,
                              "diff": round(normal_delta - meta_delta, 4)}
    print(f"\n分层差异: Meta Δ={meta_delta:+.4f} Normal Δ={normal_delta:+.4f} 差={normal_delta-meta_delta:+.4f}", flush=True)

    # 保存
    json.dump(results, open(f"{CS_DIR}/reports/pair_analysis_E_vs_AR2.json","w"), ensure_ascii=False, indent=2)
    print(f"\n✓ 报告已存: {CS_DIR}/reports/pair_analysis_E_vs_AR2.json", flush=True)

if __name__ == "__main__":
    main()

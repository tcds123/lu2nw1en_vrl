#!/usr/bin/env python3
"""
CS 阶段四: 五组方法完整配对评价
1. E: 始终父本
2. AR2: 始终候选
3. Random: 固定种子10000次离线模拟
4. CS-Human: 人工输入条件
5. CS-Auto: 自主学习条件

使用完整配对回执(阶段二的Normal26新回执 + 阶段四的Meta27新回执).
报告: Overall/Meta/Normal, 净增, 题级CI, 调用比例, 正向/负向调用, Token/截断.
"""
import sys, os, json, random, csv
sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

PROJ = "/data/zhuldz/lunwen"
EVOLVE_V2 = f"{PROJ}/outputs/flash_thinking_study_20261216/evolve_v2"
CS_DIR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/cs"
META_FILE = f"{PROJ}/outputs/flash_thinking_study_20261216/meta_set_full177.json"

sys.path.insert(0, f"{PROJ}/scripts/flash_study")
from cs_router import cs_human_route, cs_auto_route

def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []

def get_val_meta():
    from tf_global_v2_math import load_split, meta_qid_set
    SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
    val_items = load_split(SPLIT, "val", shuffle_seed=0)
    return meta_qid_set(val_items), {str(it["id"]) for it in val_items}, val_items

def bootstrap_ci(deltas, n_boot=10000, seed=42):
    if not deltas: return 0,0,0
    n=len(deltas); rng=random.Random(seed)
    boots=sorted(sum(deltas[rng.randrange(n)] for _ in range(n))/n for _ in range(n_boot))
    return sum(deltas)/n, boots[int(0.025*n_boot)], boots[int(0.975*n_boot)]

def load_new_receipts():
    """加载新回执: 阶段二Normal26 + 阶段四Meta27 (如有)"""
    # 优先用新回执, 缺失则用原始回执
    e_new = load_jsonl(f"{CS_DIR}/E_normal26_recheck.jsonl")
    ar2_new = load_jsonl(f"{CS_DIR}/AR2_normal26_recheck.jsonl")
    e_meta_new = load_jsonl(f"{CS_DIR}/E_meta27_recheck.jsonl")
    ar2_meta_new = load_jsonl(f"{CS_DIR}/AR2_meta27_recheck.jsonl")

    # 原始回执
    e_orig = {str(r["id"]): r for r in load_jsonl(f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl")}
    ar2_orig = {str(r["id"]): r for r in load_jsonl(f"{EVOLVE_V2}/AR2_val53_32768.jsonl")}

    # 新回执转dict
    e_new_dict = {str(r["id"]): r for r in e_new}
    ar2_new_dict = {str(r["id"]): r for r in ar2_new}
    e_meta_dict = {str(r["id"]): r for r in e_meta_new}
    ar2_meta_dict = {str(r["id"]): r for r in ar2_meta_new}

    # 合并: 新回执优先, 缺失用原始
    e_rows = {}; ar2_rows = {}
    for qid in list(e_orig.keys()):
        if qid in e_new_dict:
            e_rows[qid] = e_new_dict[qid]
        elif qid in e_meta_dict:
            e_rows[qid] = e_meta_dict[qid]
        else:
            e_rows[qid] = e_orig[qid]
        if qid in ar2_new_dict:
            ar2_rows[qid] = ar2_new_dict[qid]
        elif qid in ar2_meta_dict:
            ar2_rows[qid] = ar2_meta_dict[qid]
        else:
            ar2_rows[qid] = ar2_orig[qid]
    return e_rows, ar2_rows

def evaluate_method(name, routing, e_rows, ar2_rows, val_ids, val_meta):
    """评价一组路由方法"""
    cs_pass = 0; e_calls = 0; ar2_calls = 0
    pos_calls = 0; neg_calls = 0  # 正向/负向调用
    deltas = []
    detail = []
    for qid in sorted(val_ids):
        arm = routing.get(qid, "E")
        row = e_rows[qid] if arm == "E" else ar2_rows[qid]
        np = row.get("n_pass", 0)
        e_np = e_rows[qid].get("n_pass", 0)
        ar2_np = ar2_rows[qid].get("n_pass", 0)
        cs_pass += np
        if arm == "E": e_calls += 1
        else: ar2_calls += 1
        # 正向调用: 用AR2且AR2>E; 负向: 用AR2且AR2<E
        if arm == "AR2":
            if ar2_np > e_np: pos_calls += 1
            elif ar2_np < e_np: neg_calls += 1
        d = np - e_np
        deltas.append(d)
        detail.append({"qid": qid, "arm": arm, "n_pass": np, "e_n_pass": e_np, "delta": d})

    e_total = sum(e_rows[q].get("n_pass",0) for q in val_ids)
    mean, lo, hi = bootstrap_ci(deltas)

    # 分层
    meta_deltas = [deltas[i] for i,q in enumerate(sorted(val_ids)) if q in val_meta]
    normal_deltas = [deltas[i] for i,q in enumerate(sorted(val_ids)) if q not in val_meta]
    meta_mean, meta_lo, meta_hi = bootstrap_ci(meta_deltas)
    norm_mean, norm_lo, norm_hi = bootstrap_ci(normal_deltas)

    return {
        "method": name, "cs_pass": cs_pass, "cs_rate": round(cs_pass/159, 4),
        "e_calls": e_calls, "ar2_calls": ar2_calls,
        "cs_vs_e": cs_pass - e_total, "delta_mean": round(mean,4),
        "ci_lower": round(lo,4), "ci_upper": round(hi,4),
        "meta_delta": round(meta_mean,4), "meta_ci": [round(meta_lo,4), round(meta_hi,4)],
        "normal_delta": round(norm_mean,4), "normal_ci": [round(norm_lo,4), round(norm_hi,4)],
        "pos_calls": pos_calls, "neg_calls": neg_calls,
        "meta_pass": sum(e_rows[q]["n_pass"] if routing.get(q,"E")=="E" else ar2_rows[q]["n_pass"] for q in val_ids if q in val_meta),
        "normal_pass": sum(e_rows[q]["n_pass"] if routing.get(q,"E")=="E" else ar2_rows[q]["n_pass"] for q in val_ids if q not in val_meta),
    }

def main():
    print("=== CS 阶段四: 五组方法完整对照 ===", flush=True)
    val_meta, val_ids, val_items = get_val_meta()
    e_rows, ar2_rows = load_new_receipts()
    print(f"Val53: {len(val_ids)}题, E回执{len(e_rows)} AR2回执{len(ar2_rows)}", flush=True)

    item_map = {str(it["id"]): it for it in val_items}
    results = []

    # 1. E (始终父本)
    routing_e = {q: "E" for q in val_ids}
    results.append(evaluate_method("E", routing_e, e_rows, ar2_rows, val_ids, val_meta))

    # 2. AR2 (始终候选)
    routing_ar2 = {q: "AR2" for q in val_ids}
    results.append(evaluate_method("AR2", routing_ar2, e_rows, ar2_rows, val_ids, val_meta))

    # 3. Random (10000次模拟)
    e_total = sum(e_rows[q].get("n_pass",0) for q in val_ids)
    random_results = []
    for trial in range(10000):
        rng = random.Random(trial)
        r_pass = 0
        for q in sorted(val_ids):
            arm = "E" if rng.random() < 0.5 else "AR2"
            r_pass += (e_rows[q] if arm=="E" else ar2_rows[q]).get("n_pass",0)
        random_results.append(r_pass)
    random_results.sort()
    random_mean = sum(random_results)/len(random_results)
    results.append({
        "method": "Random", "cs_pass": round(random_mean), "cs_rate": round(random_mean/159,4),
        "cs_vs_e": round(random_mean) - e_total,
        "ci_lower": round(random_results[int(0.025*10000)],4), "ci_upper": round(random_results[int(0.975*10000)],4),
        "e_calls": "N/A(模拟)", "ar2_calls": "N/A(模拟)", "pos_calls":"N/A","neg_calls":"N/A",
        "note": "10000次固定种子模拟, 报告均值和95%经验分位数",
    })

    # 4. CS-Human
    routing_human = {q: cs_human_route(item_map[q]) for q in val_ids}
    results.append(evaluate_method("CS-Human", routing_human, e_rows, ar2_rows, val_ids, val_meta))

    # 5. CS-Auto
    routing_auto = {q: cs_auto_route(item_map[q]) for q in val_ids}
    results.append(evaluate_method("CS-Auto", routing_auto, e_rows, ar2_rows, val_ids, val_meta))

    # 打印对照表
    print(f"\n{'方法':<12} {'n_pass':>8} {'rate':>8} {'vs_E':>6} {'CI_low':>8} {'CI_high':>8} {'E调用':>6} {'AR2调用':>8} {'正向':>6} {'负向':>6}")
    print("-"*90)
    for r in results:
        print(f"{r['method']:<12} {r['cs_pass']:>8} {r['cs_rate']:>8.4f} {r['cs_vs_e']:>+6} {r['ci_lower']:>8.4f} {r['ci_upper']:>8.4f} {str(r['e_calls']):>6} {str(r['ar2_calls']):>8} {str(r.get('pos_calls','')):>6} {str(r.get('neg_calls','')):>6}")

    # 保存
    json.dump(results, open(f"{CS_DIR}/reports/stage4_five_method_comparison.json","w"), ensure_ascii=False, indent=2)

    # CSV
    with open(f"{CS_DIR}/reports/five_method_comparison.csv","w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["method","n_pass","rate","vs_E","ci_lower","ci_upper","e_calls","ar2_calls","pos_calls","neg_calls","meta_pass","normal_pass"])
        for r in results:
            w.writerow([r["method"],r["cs_pass"],r["cs_rate"],r["cs_vs_e"],r["ci_lower"],r["ci_upper"],
                       r.get("e_calls",""),r.get("ar2_calls",""),r.get("pos_calls",""),r.get("neg_calls",""),
                       r.get("meta_pass",""),r.get("normal_pass","")])
    print(f"\n✓ 报告已存: {CS_DIR}/reports/stage4_five_method_comparison.json + .csv", flush=True)
    print(f"\n⚠ 本轮为开发评价(普通题新复验参与阶段选择), 不可描述为独立测试成绩", flush=True)

if __name__ == "__main__":
    main()

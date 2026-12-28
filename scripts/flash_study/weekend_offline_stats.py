#!/usr/bin/env python3
"""
周末离线统计与论文表格生成 (任务书 §7)
从 per-sample receipts 重建所有统计: 配对比较、bootstrap CI、分层、截断、预算.

输出到 W/reports/:
  main_table.csv     — 主表 (各臂 Val/Test 准确率)
  val_decisions.csv  — Val53 决策表 (n_pass/晋升判定)
  ablation.csv       — 消融对比 (Append vs promoted)
  paired.csv         — 配对差异 + bootstrap CI
  strata.csv         — Meta/Normal 分层
  truncation.csv     — 截断率 (从samples finish_reason=length)
  budget.csv         — 预算/token消耗
  provenance.md      — 资产溯源 (技能SHA/路径/哈希)
"""
import os, sys, json, csv, hashlib, datetime
sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

PROJ = "/data/zhuldz/lunwen"
W = f"{PROJ}/outputs/weekend_20261226/livemath"
EVOLVE_V2 = f"{PROJ}/outputs/flash_thinking_study_20261216/evolve_v2"
EVOLVER_AR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar"
STAGE1 = f"{PROJ}/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs"
PARENT_SKILL = f"{STAGE1}/a650639fd7.md"
META_FILE = f"{PROJ}/outputs/flash_thinking_study_20261216/meta_set_full177.json"

os.makedirs(f"{W}/reports", exist_ok=True)

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def sha8(path):
    if not os.path.exists(path): return "N/A"
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:8]

def load_jsonl(path):
    if not os.path.exists(path): return []
    return [json.loads(l) for l in open(path) if l.strip()]

def load_samples(path):
    sp = path + ".samples.jsonl"
    if not os.path.exists(sp): return []
    return [json.loads(l) for l in open(sp) if l.strip()]

def bootstrap_ci(deltas, n_boot=10000, seed=42):
    """bootstrap CI (任务书: seed42, 10000)"""
    import random
    if not deltas:
        return 0.0, 0.0, 0.0
    n = len(deltas)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    mean = sum(deltas) / n
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean, lo, hi

def get_val_meta():
    """Val53 的 Meta 题号集合"""
    from tf_global_v2_math import load_split, meta_qid_set
    SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
    val_items = load_split(SPLIT, "val", shuffle_seed=0)
    return meta_qid_set(val_items), {str(it["id"]) for it in val_items}

def get_test_meta():
    """Test106 的 Meta 题号集合"""
    from tf_global_v2_math import load_split, meta_qid_set
    SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
    test_items = load_split(SPLIT, "test", shuffle_seed=0)
    return meta_qid_set(test_items), {str(it["id"]) for it in test_items}

def truncation_rate(samples):
    """从 samples 的 finish_reason=length 计算截断率"""
    if not samples: return 0.0, 0, 0
    truncated = sum(1 for s in samples if s.get("finish_reason") == "length")
    return truncated / len(samples), truncated, len(samples)

def mean_token(samples):
    """平均 completion tokens"""
    if not samples: return 0
    return sum(s.get("completion_tokens", s.get("n_completion_tokens", 0)) for s in samples) / len(samples)

def build_arm_summary(arm_name, jsonl_path, skill_path):
    """构建单臂汇总"""
    rows = load_jsonl(jsonl_path)
    samples = load_samples(jsonl_path)
    if not rows:
        return None
    n_questions = len(rows)
    n_pass = sum(r.get("n_pass", 0) for r in rows)
    mean_pass = sum(r["pass_rate"] for r in rows) / n_questions if n_questions else 0
    trunc_rate, n_trunc, n_total = truncation_rate(samples)
    return {
        "arm": arm_name, "skill_path": skill_path, "skill_sha": sha8(skill_path),
        "n_questions": n_questions, "n_pass": n_pass, "mean_pass": round(mean_pass, 4),
        "truncation_rate": round(trunc_rate, 4), "n_truncated": n_trunc, "n_samples": n_total,
        "mean_completion_tokens": round(mean_token(samples), 0),
        "n_infra_fail": sum(1 for r in rows if r.get("infra_fail")),
    }

def main():
    print(f"[{now()}] === 离线统计与论文表格 ===", flush=True)

    # 定义所有臂
    arms = []
    arm_defs = [
        ("EvolverParent_val", f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl", PARENT_SKILL),
        ("AR1_val", f"{EVOLVE_V2}/AR1_val53_32768.jsonl", f"{EVOLVER_AR}/candidate_AR1.md"),
        ("AR2_val", f"{EVOLVE_V2}/AR2_val53_32768.jsonl", f"{EVOLVER_AR}/candidate_AR2.md"),
        ("Append_val", f"{EVOLVE_V2}/Append_val53_32768.jsonl", f"{EVOLVER_AR}/candidate_Append.md"),
        ("EvolverParent_test", f"{EVOLVE_V2}/Evolver_32768.jsonl", PARENT_SKILL),
        ("AR1_test", f"{EVOLVE_V2}/AR1_test106_32768.jsonl", f"{EVOLVER_AR}/candidate_AR1.md"),
        ("AR2_test", f"{EVOLVE_V2}/AR2_test106_32768.jsonl", f"{EVOLVER_AR}/candidate_AR2.md"),
        ("Append_test", f"{EVOLVE_V2}/Append_test106_32768.jsonl", f"{EVOLVER_AR}/candidate_Append.md"),
    ]

    summaries = []
    for name, jpath, spath in arm_defs:
        s = build_arm_summary(name, jpath, spath)
        if s:
            s["split"] = "val" if "val" in name else "test"
            summaries.append(s)
            print(f"  {name}: {s['n_questions']}题 n_pass={s['n_pass']} mean={s['mean_pass']} trunc={s['truncation_rate']}", flush=True)

    # ── main_table.csv ──
    with open(f"{W}/reports/main_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "split", "skill_sha", "n_questions", "n_pass", "mean_pass", "truncation_rate", "n_truncated", "mean_completion_tokens", "n_infra_fail"])
        for s in summaries:
            w.writerow([s["arm"], s["split"], s["skill_sha"], s["n_questions"], s["n_pass"], s["mean_pass"], s["truncation_rate"], s["n_truncated"], s["mean_completion_tokens"], s["n_infra_fail"]])
    print(f"  ✓ main_table.csv ({len(summaries)} arms)", flush=True)

    # ── val_decisions.csv ──
    val_arms = [s for s in summaries if s["split"] == "val"]
    parent_val = next((s for s in val_arms if "Parent" in s["arm"]), None)
    parent_np = parent_val["n_pass"] if parent_val else 75
    with open(f"{W}/reports/val_decisions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "n_pass", "parent_n_pass", "promoted", "decision"])
        for s in val_arms:
            promoted = s["n_pass"] > parent_np
            decision = "晋升→Test106" if promoted else ("父本基线" if "Parent" in s["arm"] else "未晋升→保留父本")
            w.writerow([s["arm"], s["n_pass"], parent_np, promoted, decision])
    print(f"  ✓ val_decisions.csv", flush=True)

    # ── paired.csv (配对差异 + bootstrap CI) ──
    val_meta, val_ids = get_val_meta() if val_arms else (set(), set())
    test_meta, test_ids = get_test_meta() if any(s["split"] == "test" for s in summaries) else (set(), set())

    with open(f"{W}/reports/paired.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cand_arm", "parent_arm", "split", "n_paired", "cand_mean", "parent_mean", "delta_mean", "ci_lower", "ci_upper", "n_rescued", "n_regressed"])
        for cand in val_arms + [s for s in summaries if s["split"] == "test"]:
            if "Parent" in cand["arm"]:
                continue
            # 找对应父本
            parent = parent_val if cand["split"] == "val" else next((s for s in summaries if s["split"] == "test" and "Parent" in s["arm"]), None)
            if not parent:
                continue
            cand_rows = {str(r["id"]): r for r in load_jsonl(cand.get("_jsonl", ""))} if "_jsonl" in cand else {}
            # 重新加载
            cand_jpath = next(j for n, j, sp in arm_defs if n == cand["arm"])
            parent_jpath = next(j for n, j, sp in arm_defs if n == parent["arm"])
            cr = {str(r["id"]): r for r in load_jsonl(cand_jpath)}
            pr = {str(r["id"]): r for r in load_jsonl(parent_jpath)}
            common = sorted(set(cr) & set(pr))
            if not common:
                continue
            deltas = [cr[q]["pass_rate"] - pr[q]["pass_rate"] for q in common]
            mean, lo, hi = bootstrap_ci(deltas)
            rescued = sum(1 for q in common if cr[q]["pass_rate"] > 0 and pr[q]["pass_rate"] == 0)
            regressed = sum(1 for q in common if cr[q]["pass_rate"] == 0 and pr[q]["pass_rate"] > 0)
            w.writerow([cand["arm"], parent["arm"], cand["split"], len(common), cand["mean_pass"], parent["mean_pass"], round(mean, 4), round(lo, 4), round(hi, 4), rescued, regressed])
    print(f"  ✓ paired.csv", flush=True)

    # ── strata.csv (Meta/Normal 分层) ──
    with open(f"{W}/reports/strata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "split", "stratum", "n", "mean_pass", "n_pass", "any_pass"])
        for s in summaries:
            jpath = next(j for n, j, sp in arm_defs if n == s["arm"])
            rows = load_jsonl(jpath)
            meta_set = val_meta if s["split"] == "val" else test_meta
            meta_rows = [r for r in rows if str(r["id"]) in meta_set]
            normal_rows = [r for r in rows if str(r["id"]) not in meta_set]
            for label, sub in [("Meta", meta_rows), ("Normal", normal_rows)]:
                if sub:
                    mp = sum(r["pass_rate"] for r in sub) / len(sub)
                    np = sum(r.get("n_pass", 0) for r in sub)
                    ap = sum(1 for r in sub if r["pass_rate"] > 0)
                    w.writerow([s["arm"], s["split"], label, len(sub), round(mp, 4), np, ap])
    print(f"  ✓ strata.csv", flush=True)

    # ── truncation.csv ──
    with open(f"{W}/reports/truncation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "split", "n_samples", "n_truncated", "truncation_rate", "mean_completion_tokens"])
        for s in summaries:
            jpath = next(j for n, j, sp in arm_defs if n == s["arm"])
            samples = load_samples(jpath)
            tr, nt, ns = truncation_rate(samples)
            w.writerow([s["arm"], s["split"], ns, nt, round(tr, 4), round(mean_token(samples), 0)])
    print(f"  ✓ truncation.csv", flush=True)

    # ── budget.csv ──
    with open(f"{W}/reports/budget.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "split", "n_api_requests", "n_samples", "total_completion_tokens", "wall_time_hint"])
        for s in summaries:
            jpath = next(j for n, j, sp in arm_defs if n == s["arm"])
            samples = load_samples(jpath)
            total_tok = sum(sm.get("completion_tokens", sm.get("n_completion_tokens", 0)) for sm in samples)
            w.writerow([s["arm"], s["split"], len(samples), len(samples), total_tok, "see_trace_log"])
    print(f"  ✓ budget.csv", flush=True)

    # ── ablation.csv (Append vs promoted) ──
    append_val = next((s for s in summaries if s["arm"] == "Append_val"), None)
    ar1_val = next((s for s in summaries if s["arm"] == "AR1_val"), None)
    ar2_val = next((s for s in summaries if s["arm"] == "AR2_val"), None)
    promoted_val = ar1_val if ar1_val and ar1_val["n_pass"] > parent_np else ar2_val
    with open(f"{W}/reports/ablation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ablation_type", "arm", "n_pass", "mean_pass", "vs_promoted_delta"])
        if promoted_val and append_val:
            w.writerow(["Append", "Append_val", append_val["n_pass"], append_val["mean_pass"], round(append_val["mean_pass"] - promoted_val["mean_pass"], 4)])
            w.writerow(["Promoted", promoted_val["arm"], promoted_val["n_pass"], promoted_val["mean_pass"], 0.0])
        elif append_val:
            w.writerow(["Append", "Append_val", append_val["n_pass"], append_val["mean_pass"], "N/A_no_promoted"])
    print(f"  ✓ ablation.csv", flush=True)

    # ── provenance.md ──
    with open(f"{W}/reports/provenance.md", "w") as f:
        f.write(f"# 资产溯源 (provenance)\n\n生成: {now()}\n\n")
        f.write(f"## 技能谱系\n\n")
        f.write(f"| 臂 | 技能路径 | SHA-8 | 大小 |\n|---|---|---|---|\n")
        for name, jpath, spath in arm_defs:
            if os.path.exists(spath):
                size = os.path.getsize(spath)
                f.write(f"| {name} | `{spath}` | {sha8(spath)} | {size}B |\n")
        f.write(f"\n## 评测协议\n\n")
        f.write(f"- 统一口径: unified_eval_3arm.py\n")
        f.write(f"- split: val53 (shuffle_seed=0), test106 (shuffle_seed=0)\n")
        f.write(f"- k=3, budget=32768, thinking=on, route=flash\n")
        f.write(f"- 晋升规则: n_pass > parent (strict integer, /159)\n")
        f.write(f"- bootstrap: seed=42, n_boot=10000\n")
        f.write(f"- 截断: 从 samples.jsonl finish_reason==length 重建\n")
        f.write(f"\n## 数据文件\n\n")
        for name, jpath, spath in arm_defs:
            if os.path.exists(jpath):
                rows = load_jsonl(jpath)
                f.write(f"- {name}: {jpath} ({len(rows)}行)\n")
    print(f"  ✓ provenance.md", flush=True)

    print(f"[{now()}] === 离线统计完成, 报告在 {W}/reports/ ===", flush=True)

if __name__ == "__main__":
    main()

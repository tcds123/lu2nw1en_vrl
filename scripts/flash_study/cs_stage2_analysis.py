#!/usr/bin/env python3
"""
CS 阶段二完成分析: Normal26 两轮评价收益稳定性
- 原始回执 vs 新复验回执的逐题对比
- 改善/回退题重合度
- 净增判定 (预锁: ≥4继续, 1-3弱正向, ≤0停止)
"""
import sys, os, json
sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")

PROJ = "/data/zhuldz/lunwen"
EVOLVE_V2 = f"{PROJ}/outputs/flash_thinking_study_20261216/evolve_v2"
CS_DIR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/cs"

def load_jsonl(p):
    return {str(r["id"]): r for r in (json.loads(l) for l in open(p) if l.strip())} if os.path.exists(p) else {}

def main():
    from tf_global_v2_math import load_split, meta_qid_set
    SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
    val_items = load_split(SPLIT, "val", shuffle_seed=0)
    val_meta = meta_qid_set(val_items)
    normal_ids = {str(it["id"]) for it in val_items if str(it["id"]) not in val_meta}

    # 原始回执
    e_orig = load_jsonl(f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl")
    ar2_orig = load_jsonl(f"{EVOLVE_V2}/AR2_val53_32768.jsonl")
    # 新复验回执
    e_new = load_jsonl(f"{CS_DIR}/E_normal26_recheck.jsonl")
    ar2_new = load_jsonl(f"{CS_DIR}/AR2_normal26_recheck.jsonl")

    if not e_new or not ar2_new:
        print("⚠ 新复验回执不完整, 无法分析")
        return

    print("=== 阶段二: Normal26 两轮评价收益稳定性 ===\n")

    # 原始 Normal26
    e_orig_np = sum(e_orig[q].get("n_pass",0) for q in normal_ids if q in e_orig)
    ar2_orig_np = sum(ar2_orig[q].get("n_pass",0) for q in normal_ids if q in ar2_orig)
    print(f"原始回执 Normal26: E={e_orig_np}/78 AR2={ar2_orig_np}/78 净增={ar2_orig_np-e_orig_np:+d}")

    # 新复验 Normal26
    e_new_np = sum(e_new[q].get("n_pass",0) for q in normal_ids if q in e_new)
    ar2_new_np = sum(ar2_new[q].get("n_pass",0) for q in normal_ids if q in ar2_new)
    print(f"新复验 Normal26: E={e_new_np}/78 AR2={ar2_new_np}/78 净增={ar2_new_np-e_new_np:+d}")

    # 逐题对比
    orig_improved = set(); orig_regressed = set()
    new_improved = set(); new_regressed = set()
    for q in sorted(normal_ids):
        if q in e_orig and q in ar2_orig:
            d = ar2_orig[q].get("n_pass",0) - e_orig[q].get("n_pass",0)
            if d > 0: orig_improved.add(q)
            elif d < 0: orig_regressed.add(q)
        if q in e_new and q in ar2_new:
            d = ar2_new[q].get("n_pass",0) - e_new[q].get("n_pass",0)
            if d > 0: new_improved.add(q)
            elif d < 0: new_regressed.add(q)

    # 重合度
    improved_overlap = orig_improved & new_improved
    regressed_overlap = orig_regressed & new_regressed
    print(f"\n原始改善题: {sorted(orig_improved)}")
    print(f"新复验改善题: {sorted(new_improved)}")
    print(f"改善重合: {sorted(improved_overlap)} ({len(improved_overlap)}题)")
    print(f"原始回退题: {sorted(orig_regressed)}")
    print(f"新复验回退题: {sorted(new_regressed)}")
    print(f"回退重合: {sorted(regressed_overlap)} ({len(regressed_overlap)}题)")

    # 预锁决策
    net_new = ar2_new_np - e_new_np
    print(f"\n=== 预锁决策 (新复验净增={net_new:+d}) ===")
    if net_new >= 4:
        decision = "CONTINUE"
        print(f"✓ 净增≥4, 进入阶段三(自主学习适用条件)")
    elif net_new >= 1:
        decision = "WEAK_POSITIVE_STOP"
        print(f"△ 净增1-3, 保留弱正向信号, 完成离线分析后停止")
    else:
        decision = "STOP"
        print(f"✗ 持平或下降, 停止CS候选开发, 保留父本")

    # 保存
    json.dump({
        "orig": {"e": e_orig_np, "ar2": ar2_orig_np, "net": ar2_orig_np-e_orig_np},
        "recheck": {"e": e_new_np, "ar2": ar2_new_np, "net": net_new},
        "orig_improved": sorted(orig_improved), "new_improved": sorted(new_improved),
        "improved_overlap": sorted(improved_overlap),
        "orig_regressed": sorted(orig_regressed), "new_regressed": sorted(new_regressed),
        "regressed_overlap": sorted(regressed_overlap),
        "decision": decision,
        "warning": "开发评价, 不可描述为独立测试成绩",
    }, open(f"{CS_DIR}/reports/stage2_stability.json","w"), ensure_ascii=False, indent=2)
    print(f"\n✓ 已存 stage2_stability.json")

if __name__ == "__main__":
    main()

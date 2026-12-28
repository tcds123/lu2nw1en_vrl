#!/usr/bin/env python3
"""
S0 Normal26 分析: 区分 AR2 的能力获得 vs 能力恢复
- S0(原始) vs E(父本) vs AR2(候选) 在 Normal26 上的对比
- 若 S0≈E<AR2: AR2 获得了新能力(能力获得)
- 若 S0≈AR2>E: AR2 恢复了E丢失的S0已有能力(能力恢复)
- 若 S0<E<AR2: AR2 既有恢复又有获得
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
    normal_ids = sorted(str(it["id"]) for it in val_items if str(it["id"]) not in val_meta)

    e_rows = load_jsonl(f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl")
    ar2_rows = load_jsonl(f"{EVOLVE_V2}/AR2_val53_32768.jsonl")
    s0_new = load_jsonl(f"{CS_DIR}/S0_normal26_recheck.jsonl")
    e_new = load_jsonl(f"{CS_DIR}/E_normal26_recheck.jsonl")
    ar2_new = load_jsonl(f"{CS_DIR}/AR2_normal26_recheck.jsonl")

    if not s0_new:
        print("⚠ S0 Normal26 回执不存在, 无法分析")
        return

    print("=== S0 vs E vs AR2 在 Normal26 上的对比 ===\n")

    # 用新回执(如有), 否则用原始
    e_src = e_new if e_new else e_rows
    ar2_src = ar2_new if ar2_new else ar2_rows

    s0_np = sum(s0_new[q].get("n_pass",0) for q in normal_ids if q in s0_new)
    e_np = sum(e_src[q].get("n_pass",0) for q in normal_ids if q in e_src)
    ar2_np = sum(ar2_src[q].get("n_pass",0) for q in normal_ids if q in ar2_src)

    print(f"  S0(原始):  {s0_np}/78 = {s0_np/78:.4f}")
    print(f"  E(父本):   {e_np}/78 = {e_np/78:.4f}")
    print(f"  AR2(候选): {ar2_np}/78 = {ar2_np/78:.4f}")
    print(f"  AR2-S0: {ar2_np-s0_np:+d}  AR2-E: {ar2_np-e_np:+d}  E-S0: {e_np-s0_np:+d}")

    # 逐题对比
    print(f"\n  逐题 (题号, S0/E/AR2 n_pass):")
    for q in normal_ids:
        s = s0_new.get(q,{}).get("n_pass","?")
        e = e_src.get(q,{}).get("n_pass","?")
        a = ar2_src.get(q,{}).get("n_pass","?")
        print(f"    {q:<12} S0={s} E={e} AR2={a}")

    # 判断
    print(f"\n  === 能力获得 vs 能力恢复判断 ===")
    if s0_np >= ar2_np - 2 and s0_np > e_np + 2:
        print(f"  → 能力恢复: S0({s0_np})≈AR2({ar2_np})>E({e_np}), AR2恢复了E丢失的S0能力")
    elif ar2_np > s0_np + 2 and ar2_np > e_np + 2:
        print(f"  → 能力获得: AR2({ar2_np})>S0({s0_np})且>E({e_np}), AR2获得了新能力")
    elif ar2_np > e_np and s0_np <= e_np:
        print(f"  → 能力获得: AR2({ar2_np})>E({e_np})≥S0({s0_np}), S0不擅长, AR2新获能力")
    else:
        print(f"  → 混合/不确定: 需逐题分析")

    json.dump({
        "s0_np": s0_np, "e_np": e_np, "ar2_np": ar2_np,
        "ar2_vs_s0": ar2_np-s0_np, "ar2_vs_e": ar2_np-e_np, "e_vs_s0": e_np-s0_np,
        "normal_ids": normal_ids,
    }, open(f"{CS_DIR}/reports/s0_capability_analysis.json","w"), ensure_ascii=False, indent=2)
    print(f"\n✓ 已存 s0_capability_analysis.json")

if __name__ == "__main__":
    main()

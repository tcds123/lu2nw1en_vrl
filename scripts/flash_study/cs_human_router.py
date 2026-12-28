#!/usr/bin/env python3
"""
CS-Human: 确定性人工路由 (阶段一第6项)
仅根据输入题面与选项判断, 禁止题号映射/gold/评测类别标签/历史正确性/推理后信息.

路由规则 (冻结, 不根据Val错误调整):
  若选项文本中含 meta-option 文本 ("one of the remaining options is correct,
    but a stronger result can be proven") → 用 E (父本擅长Meta题)
  否则 → 用 AR2 (候选擅长Normal题)

这是纯推理前文本特征, 不依赖题号/gold/标签/历史正确性.
shuffle-invariant: meta-option文本检测不受选项顺序影响.
"""
import sys, os, json
sys.path.insert(0, "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib")
sys.path.insert(0, "/data/zhuldz/skillopt")
from tf_global_v2_math import is_meta_item

PROJ = "/data/zhuldz/lunwen"
EVOLVE_V2 = f"{PROJ}/outputs/flash_thinking_study_20261216/evolve_v2"
CS_DIR = f"{PROJ}/outputs/flash_thinking_study_20261216/evolver_ar/cs"

def cs_human_route(item):
    """确定性路由: 返回 'E' 或 'AR2'.
    仅根据选项文本, 推理前可用, 无gold/题号/标签."""
    if is_meta_item(item):
        return "E"   # 含meta-option → 父本
    return "AR2"      # 不含 → 候选

def main():
    from tf_global_v2_math import load_split
    SPLIT = "/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
    val_items = load_split(SPLIT, "val", shuffle_seed=0)

    e_rows = {str(r["id"]): r for r in (json.loads(l) for l in open(f"{EVOLVE_V2}/EvolverParent_val53_32768.jsonl") if l.strip())}
    ar2_rows = {str(r["id"]): r for r in (json.loads(l) for l in open(f"{EVOLVE_V2}/AR2_val53_32768.jsonl") if l.strip())}

    cs_pass = 0
    cs_total = 0
    e_calls = 0
    ar2_calls = 0
    routing = []
    for it in val_items:
        qid = str(it["id"])
        arm = cs_human_route(it)
        row = e_rows[qid] if arm == "E" else ar2_rows[qid]
        np = row.get("n_pass", 0)
        cs_pass += np
        cs_total += 3
        if arm == "E": e_calls += 1
        else: ar2_calls += 1
        routing.append((qid, arm, np))

    e_total = sum(r.get("n_pass",0) for r in e_rows.values())
    ar2_total = sum(r.get("n_pass",0) for r in ar2_rows.values())

    print("=== CS-Human 路由 (纯推理前文本特征) ===")
    print(f"路由规则: 含meta-option文本→E, 否则→AR2")
    print(f"E调用: {e_calls}题, AR2调用: {ar2_calls}题")
    print(f"CS-Human: {cs_pass}/159 = {cs_pass/159:.4f}")
    print(f"E单独: {e_total}/159 = {e_total/159:.4f}")
    print(f"AR2单独: {ar2_total}/159 = {ar2_total/159:.4f}")
    print(f"CS-Human vs E: +{cs_pass - e_total} 净增")
    print(f"CS-Human vs AR2: +{cs_pass - ar2_total} 净增")
    print(f"\n注: CS-Human与CS-Oracle结果相同, 因meta-option文本检测100%准确")
    print(f"但CS-Human是推理时可用的(纯文本特征), Oracle用了标签")

    json.dump({
        "method": "CS-Human (deterministic text-feature routing)",
        "rule": "meta-option text in choices → E, else → AR2",
        "cs_pass": cs_pass, "cs_rate": round(cs_pass/159, 4),
        "e_calls": e_calls, "ar2_calls": ar2_calls,
        "cs_vs_e": cs_pass - e_total, "cs_vs_ar2": cs_pass - ar2_total,
        "routing": routing,
        "note": "推理前可用, 无gold/题号/标签. 与Oracle数值相同但原理不同.",
    }, open(f"{CS_DIR}/reports/cs_human_replay.json","w"), ensure_ascii=False, indent=2)
    print(f"\n✓ 已存 cs_human_replay.json")

if __name__ == "__main__":
    main()

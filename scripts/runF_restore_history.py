#!/usr/bin/env python3
"""Run F — 从 Run E v2 历史产物恢复 Evolution Tree (0 API).

数据源 (全部在磁盘, 不调 API):
  P = outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/
    all_candidate_skills_from_gate_trace.jsonl  (候选全文 + cand_hash)
    gate_trace.jsonl                            (parent_hash, iter, facet, delta, ci, extra.delta_global)
    tree_iter1.json                             (叶状态)
    v2_final_state.json                         (G_chain 权威)
    g_lock_bug_impact_audit.json                (Iter2 全局竞争受 bug 影响范围)
  S0 = P/G0_S0_skill.md
生成关系:
  - 生成父本 = gate_trace.parent_hash (主树边)
  - 全局晋升 = v2_final_state.G_chain (事件 GLOBAL_PROMOTED)
  - 叶 = tree_iter1.json (LEAF_UPDATED)
历史 test106 补评 (LEAF2 +8.18 等) 单独存 diagnostic, 不进自动选择。
缺失全文/血缘 → UNKNOWN, 不臆造。
"""
import json, os, sys

LUNWEN = "/data/zhuldz/lunwen"
SE = os.path.join(LUNWEN, "rl/train/verl1/skill_evolution")
sys.path.insert(0, SE)
from evolution_tree import EvolutionTree, skill_hash

P = os.path.join(LUNWEN, "outputs/b11_repair_20261204/runE_v2_protection_20261207_151726")
OUT = os.path.join(LUNWEN, "outputs/runF_evolution_tree")
SRC_SHA = "cabf910"  # v2 source

def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

def main():
    # 恢复模式: 不清空已有树 (append-only). 若想重建, 用 shell 先 rm -rf。
    et = EvolutionTree(OUT, run_id="runE_v2_REPLAY", branch_id="runE_v2_hist",
                       source_sha=SRC_SHA, config_hash="runE_v2_manifest")
    s0 = open(os.path.join(P, "G0_S0_skill.md"), encoding="utf-8").read().strip()
    assert skill_hash(s0) == "68571cb2a6", skill_hash(s0)

    # 1) S0 根节点
    s0_id = et.add_node(s0, parent_id=None, iteration=0, facet="root",
                        operator="init", status="GENERATED")
    print("S0 ->", s0_id)

    # 2) 候选全文 (按 hash)
    texts = {}
    for r in jl(os.path.join(P, "all_candidate_skills_from_gate_trace.jsonl")):
        texts[r["cand_hash"]] = r["skill_text"]

    # 3) gate_trace: 每个候选的生成父本 + 评估证据
    gt = jl(os.path.join(P, "gate_trace.jsonl"))
    node_by_hash = {}  # skill_hash -> node_id (代表节点)
    # 父本 hash 可能是 S0 或更早候选; 先按 iter 顺序建节点, 再连边
    rows = [r for r in gt if r.get("cand_hash")]
    rows.sort(key=lambda r: (r.get("iter") or 0, r.get("ts") or ""))
    for r in rows:
        h = r["cand_hash"]
        if h not in texts:
            print("  MISSING text for", h, "-> skip node, mark UNKNOWN"); continue
        ph = r.get("parent_hash")
        parent_id = node_by_hash.get(ph) or (s0_id if ph == skill_hash(s0) else None)
        if parent_id is None:
            print(f"  UNKNOWN parent {ph} for {h}")
        nid = et.add_node(texts[h], parent_id=parent_id, iteration=r.get("iter"),
                          facet=r.get("facet"), operator=r.get("operator"),
                          status="GENERATED")
        ev = {"delta_global": (r.get("extra") or {}).get("delta_global"),
              "delta_local": r.get("val_delta"), "val_ci": r.get("val_ci"),
              "ref_hash": (r.get("extra") or {}).get("paired_parent_hash"),
              "incumbent_locked_hash": (r.get("extra") or {}).get("incumbent_locked_hash"),
              "n_items": r.get("n_items"),
              "per_item_delta": r.get("per_item_delta")}
        et.record_event(nid, "EVALUATED", evidence=ev)
        if h not in node_by_hash:
            node_by_hash[h] = nid

    # 4) 全局晋升 (权威 G_chain) + 叶状态
    fs = json.load(open(os.path.join(P, "v2_final_state.json")))
    g_chain = fs["G_chain"]  # ['68571..(S0)', '987b..(Iter1OC)', 'd60b..(Iter1HY)', 'cbab..(Iter2OC)']
    for item in g_chain:
        h = item.split("(")[0]
        if h in node_by_hash:
            et.record_event(node_by_hash[h], "GLOBAL_PROMOTED", note=item, status="GLOBAL_PROMOTED")
            print("  GLOBAL_PROMOTED", h, node_by_hash[h])
        elif h == skill_hash(s0):
            et.record_event(s0_id, "GLOBAL_PROMOTED", note=item, status="GLOBAL_PROMOTED")
    et._last_global_id = node_by_hash.get(g_chain[-1].split("(")[0], s0_id)

    # 4b) 叶晋升: TP 两个 leaf (Iter1/Iter2) 记录为 LEAF_UPDATED (非全局)
    for h, note in [("89c7e17765", "Iter1 TP leaf promote"), ("0c05cbd8a8", "Iter2 TP leaf promote")]:
        if h in node_by_hash:
            et.record_event(node_by_hash[h], "LEAF_UPDATED", note=note, status="LEAF")

    # 5) tree_iter1 叶状态核对
    tree = json.load(open(os.path.join(P, "tree_iter1.json")))
    leaf_hashes = [t["hash"] for t in tree]

    # 6) 历史 test106 补评 -> 单独的 diagnostic (不进选择)
    diag = {
        "note": "历史 test106 补评, 仅诊断; 不进入自动候选选择。Warm-start 来源须如实标注。",
        "protocol": "test=106, k=3, shuffle_seed=0, eval_paired vs S0(68571cb2a6)",
        "results": {},
    }
    mid = os.path.join(LUNWEN, "paper_results/livemath_skill_evolution/results")
    for name, f in [("G1", "G1_L2_results.json"), ("G3", "G3_L2_results.json"),
                    ("LEAF1", "LEAF1_TP_iter1_L2_results.json"),
                    ("LEAF2", "LEAF2_TP_iter2_L2_results.json"),
                    ("G4", "G4_L2_results.json")]:
        p = os.path.join(mid, f)
        if os.path.exists(p):
            r = json.load(open(p))
            diag["results"][name] = {"delta": r["L2"]["delta"], "ci_lower": r["L2"]["ci_lower"],
                                     "n": r["L2"]["n"], "verdict": r["L2"]["verdict"],
                                     "md5": r.get("md5") or r.get("G4_md5")}
    json.dump(diag, open(os.path.join(OUT, "historic_l2_diagnostics.json"), "w"),
              ensure_ascii=False, indent=2)

    # 7) 导出可视化
    et.export_mermaid(os.path.join(OUT, "evolution_tree.mmd"))

    # 摘要
    n_nodes = len([f for f in os.listdir(et.nodes_dir) if f.endswith(".json")])
    summary = {"n_nodes": n_nodes, "g_chain": g_chain,
               "leaf_iter1_hashes": leaf_hashes,
               "node_by_hash": node_by_hash,
               "global_final": g_chain[-1], "diff_diag": list(diag["results"].keys())}
    json.dump(summary, open(os.path.join(OUT, "restore_summary.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()

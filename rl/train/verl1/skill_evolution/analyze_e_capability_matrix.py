#!/usr/bin/env python3
"""E 能力矩阵提取 — 从真实 run 的 gate_trace 提取各能力触发证据 (spec §11.3).

区分 5 种状态 (§11.3): 未实现 / Mock通过 / 真实已观察 / 真实效果未确认 / 真实可靠收益.
Mock 通过 = 工程路径正确 (acceptance_test_e.py); 本脚本从真实 API run 提取"真实已观察"证据.

运行: python3 analyze_e_capability_matrix.py <E_RUN_DIR>
"""
import json, os, sys
from collections import defaultdict

def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else None
    if not run_dir or not os.path.isdir(run_dir):
        print("Usage: python3 analyze_e_capability_matrix.py <E_RUN_DIR>")
        sys.exit(1)

    trace_path = os.path.join(run_dir, "gate_trace.jsonl")
    if not os.path.exists(trace_path):
        print(f"❌ gate_trace.jsonl not found in {run_dir}")
        sys.exit(1)

    records = []
    with open(trace_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"E 能力矩阵 — {run_dir}")
    print(f"gate_trace 总记录: {len(records)}\n")
    print(f"{'ID':<6} {'能力':<22} {'状态':<18} {'证据'}")
    print("=" * 90)

    # T01 自主发现: expand target 是否含 meta (E 解除 meta-skip 后)
    expand_recs = [r for r in records if r.get("operator") == "expand"]
    if expand_recs:
        meta_targets = [r for r in expand_recs if "meta" in str(r.get("facet", "")).lower()
                        or "stronger" in str(r.get("facet", "")).lower()]
        if meta_targets:
            print(f"T01    自主发现(meta)       真实已观察       expand 攻 meta target: {len(meta_targets)} 次")
        else:
            non_meta = [r["facet"] for r in expand_recs]
            print(f"T01    自主发现(meta)       真实效果未确认   expand 攻非meta: {non_meta[:2]} (meta未被选?)")
    else:
        print(f"T01    自主发现(meta)       真实效果未确认   expand 未触发或无记录")

    # T02 候选生成: expand 是否产生新段 (section 数 > 4)
    sec_counts = set()
    for r in records:
        txt = r.get("cand_skill_text", "")
        if txt:
            sec_counts.add(txt.count("\n## "))
    if max(sec_counts, default=0) > 4:
        print(f"T02    候选生成(新段)       真实已观察       候选含 5+ 段: section_counts={sorted(sec_counts)}")
    else:
        print(f"T02    候选生成(新段)       真实效果未确认   候选最大段数={max(sec_counts, default=0)} (无新段)")

    # T03 多策略竞争: 每 facet 每轮候选数 > 1
    by_facet_iter = defaultdict(list)
    for r in records:
        if r.get("operator") == "facet_edit":
            by_facet_iter[(r.get("iter"), r["facet"])].append(r["val_delta"])
    multi = sum(1 for k, v in by_facet_iter.items() if len(v) > 1)
    if multi > 0:
        spreads = [max(v) - min(v) for v in by_facet_iter.values() if len(v) > 1]
        print(f"T03    多策略竞争           真实已观察       {multi} 批多候选, avg_spread={sum(spreads)/len(spreads):.3f}")
    else:
        print(f"T03    多策略竞争           真实效果未确认   无多候选批次")

    # T04 正确晋升: CI>0 且 delta>0 的候选
    promos = [r for r in records if r.get("val_ci", 0) > 0 and r.get("val_delta", 0) > 0]
    if promos:
        print(f"T04    正确晋升             真实已观察       {len(promos)} 个 CI>0+delta>0 候选")
    else:
        print(f"T04    正确晋升             真实效果未确认   无 CI>0+delta>0 候选 (不强迫晋升)")

    # T05 动态注册: best_node 是否含 >4 段 (新段晋升)
    big_best = [r for r in records if r.get("cand_skill_text", "").count("\n## ") > 4
                and r.get("val_ci", 0) > 0]
    if big_best:
        print(f"T05    动态注册             真实已观察       {len(big_best)} 个 5+段候选 CI>0 (新段进 registry)")
    else:
        print(f"T05    动态注册             真实效果未确认   无 5+段候选过 CI>0")

    # T06 跨轴继承: dynamic_registry 继承日志
    # (从日志而非 gate_trace, 这里标未确认)
    print(f"T06    跨轴继承             真实效果未确认   需查 evolver 日志 'DYN-REGISTRY' 标记")

    # T07 组合: overlay 是否 carry-forward 新段
    overlay_recs = [r for r in records if r.get("operator") == "overlay"]
    if overlay_recs:
        cf = [r for r in overlay_recs if r.get("extra", {}).get("n_sections", 4) > 4]
        print(f"T07    组合(carry-fwd)      {'真实已观察' if cf else '真实效果未确认'}   overlay {len(overlay_recs)}次, carry-fwd新段={len(cf)}次")
    else:
        print(f"T07    组合(carry-fwd)      真实效果未确认   overlay 未触发")

    # T08 merge_prune: 是否触发
    prune_recs = [r for r in records if r.get("operator") == "merge_prune"]
    if prune_recs:
        prune_best = [r for r in prune_recs if r.get("val_ci", 0) > 0]
        print(f"T08    合并淘汰             {'真实已观察' if prune_recs else '真实效果未确认'}   prune {len(prune_recs)}次, CI>0={len(prune_best)}")
    else:
        print(f"T08    合并淘汰             真实效果未确认   merge_prune 未触发 (gen<3 或段<5)")

    # facet emergence
    emerge_recs = [r for r in records if r.get("operator") == "facet_emergence"]
    if emerge_recs:
        print(f"O03    facet涌现            真实已观察       {len(emerge_recs)} 次涌现触发")
    else:
        print(f"O03    facet涌现            真实效果未确认   facet_adaptive 未触发或 gen<2")

    print("\n" + "=" * 90)
    print("注: '真实已观察' = 工程路径在真实 API 上可达; '真实可靠收益' = L2 CI>0 (需 L2 评估)")
    print("    '真实效果未确认' = 能力未在本次 run 触发, 不等于能力缺失 (§7.4)")

    # 保存矩阵
    out = os.path.join(run_dir, "e_capability_matrix.json")
    matrix = {"run_dir": run_dir, "n_records": len(records),
              "expand_triggered": len(expand_recs), "promotions": len(promos),
              "overlay_triggered": len(overlay_recs), "prune_triggered": len(prune_recs)}
    json.dump(matrix, open(out, "w"), indent=2)
    print(f"\n矩阵已保存: {out}")


if __name__ == "__main__":
    main()

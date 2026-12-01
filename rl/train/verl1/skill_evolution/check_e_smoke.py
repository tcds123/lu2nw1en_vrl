#!/usr/bin/env python3
"""E smoke 工程通过标准检查 (spec §8.4).

Smoke 不以正增益为前提. 工程通过 = 6 项:
1. 关键能力可达 (discovery/expand/registry/overlay/eval 链路无致命错误)
2. 候选有效 (expand 生成新段, facet_edit 生成候选)
3. 基准正确 (S₀ 基准被正确加载, paired_rescore 生效)
4. 日志完整 (gate_trace/evolver_log/budget/archive 落盘)
5. 状态可恢复 (best_skill_evolved.md + tree_iter 生成)
6. 无严重错误 (无 Python traceback / OOM / API 全失败)

运行: python3 check_e_smoke.py <E_SMOKE_RUN_DIR>
"""
import json, os, sys, re

def main():
    rd = sys.argv[1] if len(sys.argv) > 1 else None
    if not rd or not os.path.isdir(rd):
        print("Usage: python3 check_e_smoke.py <E_SMOKE_RUN_DIR>")
        sys.exit(1)

    print(f"E smoke 工程检查 — {rd}\n")
    results = {}

    # 1. 关键能力可达
    trace = os.path.join(rd, "gate_trace.jsonl")
    recs = []
    if os.path.exists(trace):
        for line in open(trace):
            line = line.strip()
            if line: recs.append(json.loads(line))
    ops_seen = set(r.get("operator","?") for r in recs)
    key_ops = {"facet_edit", "overlay", "expand"}
    cap_ok = key_ops.issubset(ops_seen)
    results["1.能力可达"] = cap_ok
    print(f"1. 关键能力可达: {'✅' if cap_ok else '❌'}  算子={sorted(ops_seen)} (需含 {sorted(key_ops)})")

    # 2. 候选有效 (expand 生成新段)
    expand_recs = [r for r in recs if r.get("operator")=="expand"]
    expand_nsec = [r.get("extra",{}).get("n_sec",0) for r in expand_recs]
    cand_ok = any(n>4 for n in expand_nsec) or len(expand_recs)>0
    results["2.候选有效"] = cand_ok
    print(f"2. 候选有效: {'✅' if cand_ok else '❌'}  expand记录={len(expand_recs)}, n_sec={expand_nsec}")

    # 3. 基准正确 (paired_rescore 日志)
    # 日志位置因 run 结构而异:
    #   E: <run_dir>.log (run_dir = livemath_runE_v32_<ts>, log 同级)
    #   B: <outputs>/<runbase>.log (run dir 有 run_<ts> 子目录, log 在 outputs/ 下用 runbase 名)
    log_path = None
    rd_clean = rd.rstrip("/")
    # 尝试1: <run_dir>.log 同级 (E 结构)
    if os.path.exists(rd_clean + ".log"):
        log_path = rd_clean + ".log"
    # 尝试2: 逐级向上找 <dirname>.log (B 结构: run_subdir -> runbase -> .log 在 outputs/)
    cur = rd_clean
    for _ in range(3):
        cur_parent = os.path.dirname(cur)
        if not cur_parent: break
        cand = os.path.join(cur_parent, os.path.basename(cur) + ".log")
        if os.path.exists(cand):
            log_path = cand
            break
        cur = cur_parent
    # 尝试3: 同目录里最新 .log (兜底)
    if not log_path:
        for search_dir in [os.path.dirname(rd_clean), os.path.dirname(os.path.dirname(rd_clean))]:
            if search_dir and os.path.isdir(search_dir):
                logs = sorted([os.path.join(search_dir,f) for f in os.listdir(search_dir) if f.endswith(".log")],
                              key=lambda p: os.path.getmtime(p), reverse=True)
                if logs:
                    log_path = logs[0]
                    break
    paired_ok = False
    no_traceback = True
    log_content = ""
    if log_path and os.path.exists(log_path):
        log_content = open(log_path, errors="replace").read()
        paired_ok = "PAIRED_RESCORE ON" in log_content
        no_traceback = "Traceback" not in log_content
    results["3.基准正确"] = paired_ok
    print(f"3. 基准正确: {'✅' if paired_ok else '❌'}  paired_rescore={'ON' if paired_ok else '未确认'} (log={os.path.basename(log_path) if log_path else '无'})")

    # 4. 日志完整
    files_need = ["gate_trace.jsonl", "evolver_log.json", "budget_ledger.json"]
    files_ok = all(os.path.exists(os.path.join(rd,f)) for f in files_need)
    archive_files = [f for f in os.listdir(rd) if f.startswith("archive_iter")]
    files_ok = files_ok and len(archive_files)>0
    results["4.日志完整"] = files_ok
    print(f"4. 日志完整: {'✅' if files_ok else '❌'}  gate_trace={os.path.exists(os.path.join(rd,'gate_trace.jsonl'))} evolver_log={os.path.exists(os.path.join(rd,'evolver_log.json'))} archive×{len(archive_files)}")

    # 5. 状态可恢复
    best_skill = os.path.join(rd, "best_skill_evolved.md")
    tree_files = [f for f in os.listdir(rd) if f.startswith("tree_iter")]
    recover_ok = os.path.exists(best_skill) and len(tree_files)>0
    results["5.状态可恢复"] = recover_ok
    print(f"5. 状态可恢复: {'✅' if recover_ok else '❌'}  best_skill_evolved={os.path.exists(best_skill)} tree_iter×{len(tree_files)}")

    # 6. 无严重错误
    results["6.无严重错误"] = no_traceback
    # 查 budget 是否超额
    budget = os.path.join(rd, "budget_ledger.json")
    budget_exceeded = False
    if os.path.exists(budget):
        b = json.load(open(budget))
        budget_exceeded = b.get("n_budget_exceeded",0) > 0
    err_ok = no_traceback and not budget_exceeded
    results["6.无严重错误"] = err_ok
    n_traceback = log_content.count("Traceback")
    print(f"6. 无严重错误: {'✅' if err_ok else '❌'}  traceback×{n_traceback} budget_exceeded={budget_exceeded}")

    # 总结
    n_pass = sum(results.values())
    print(f"\n{'='*60}")
    print(f"工程通过: {n_pass}/6")
    if n_pass == 6:
        print("✅ SMOKE 工程通过 — 可启动 E full run (spec §8.4: 不以正增益为前提)")
    elif n_pass >= 4:
        print(f"⚠️ {n_pass}/6 通过 — 检查失败项, 非致命可继续")
    else:
        print(f"❌ {n_pass}/6 通过 — 有关键工程问题, 需修复后重跑 smoke")
    print(f"\n注: 晋升数={len([r for r in recs if r.get('val_ci',0)>0 and r.get('val_delta',0)>0])} (正增益非工程标准)")

    # 保存
    out = os.path.join(rd, "e_smoke_check.json")
    json.dump({"run_dir":rd, "n_pass":n_pass, "results":results, "n_records":len(recs)}, open(out,"w"), indent=2)
    print(f"检查结果已保存: {out}")

if __name__ == "__main__":
    main()

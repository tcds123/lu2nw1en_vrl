#!/usr/bin/env python3
"""P0 三模型统一门控 — 离线三口径重算 (0 API, 只读已有逐题结果)。

口径:
  independent   独立全量评测: 候选对 val 全部 S₀ 有效题均重跑 → 真实 rescue/regress;
                可由 net_gate 逐题结果 (S₀-pass 题也有候选结果) 直接得出。
  rescue_only   原 eval_on_routed 的结构 (S₀-pass 题复用缓存、不碰候选; 回归结构性 0):
                需要"候选在 S₀-pass 题上的结果"作证据 → 仅在独立全量数据上**可推演**;
                若候选只在 S₀-fail 题上跑过 (纯 routed), 对 S₀-pass 题**没有证据** → 标 UNAVAILABLE,
                **不得伪造** soft/hard。
  historical_routed  严格复现历史路由: 必须同时具备 (a) 历史分所用 S₀ 缓存 (含原始 soft)
                     (b) 候选在 S₀-fail 题上的逐题结果。缺任一 → UNAVAILABLE。

输出: outputs/rq3/_gate_study/offline_recompute/recompute.json (+ 标准输出摘要)
"""
import json, os, glob

ROOT = "/data/zhuldz/lunwen"
OUT = os.path.join(ROOT, "outputs/rq3/_gate_study/offline_recompute")
CB = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline")


def load_rows(fp):
    """接受 list / dict-of-rows / jsonl。"""
    if fp.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
    else:
        d = json.load(open(fp, encoding="utf-8"))
        rows = list(d.values()) if isinstance(d, dict) else list(d)
    return rows


def st(pr):
    if isinstance(pr, (int, float)) and pr >= 0:
        return 1 if pr >= 1.0 else 0
    return None


def summarize(events, soft_pairs=None):
    ev = {}
    for e in events:
        ev[e] = ev.get(e, 0) + 1
    rescue = ev.get("rescue", 0)
    regress = ev.get("regress", 0) + ev.get("regress_uncertain", 0)
    valid = sum(1 for e in events if e not in ("s0_infra",))
    out = {"n": len(events), "n_valid": valid, "rescue": rescue, "regress": regress,
           "net": rescue - regress, "event_counts": ev}
    if soft_pairs:  # [(s0_pr, cand_pr, base_pr)] — base_pr = 历史 basis (routed 题 = 自身, 否则缓存)
        out["soft_routed"] = sum(b - a for a, _, b in soft_pairs if a is not None and b is not None) / max(1, len(soft_pairs))
        out["soft_independent"] = sum(c - a for a, c, _ in soft_pairs if a is not None and c is not None) / max(1, len(soft_pairs))
    return out


def from_net_rows(rows):
    """net_gate 逐题 (s0_status/cand_status/cand_agent_ok/s0_pass_rate/cand_pass_rate)。
    返回 independent, rescue_only(推演), historical_routed(推演, 用同缓存原始 soft)。"""
    events, soft_pairs = [], []
    routed_events, routed_soft = [], []
    n_wall = 0
    for r in rows:
        if r.get("fail_reason") == "wall-clock-timeout":
            n_wall += 1
        s0s, cs = r.get("s0_status"), r.get("cand_status")
        ok = bool(r.get("cand_agent_ok"))
        s0pr, cpr = r.get("s0_pass_rate"), r.get("cand_pass_rate")
        if s0s is None:
            events.append("s0_infra")
            continue
        if not ok:
            ev = "both_fail" if s0s == 0 else "regress_uncertain"
        elif s0s == 0 and cs == 1:
            ev = "rescue"
        elif s0s == 1 and cs == 0:
            ev = "regress"
        elif s0s == 0:
            ev = "both_fail"
        else:
            ev = "neither"
        events.append(ev)
        soft_pairs.append((s0pr, cpr, cpr))
        # 历史路由口径 (S₀-pass 复用 → 该题 routed-pass = 1, 取原始 s0 soft)
        if s0s == 1:
            routed_events.append("neither")
            routed_soft.append((s0pr, None, s0pr))
        else:
            routed_events.append("rescue" if ev == "rescue" else "both_fail")
            routed_soft.append((s0pr, cpr, cpr))
    return {
        "independent": summarize(events, soft_pairs),
        "rescue_only_projected": summarize(events),
        "historical_routed_projected": summarize(routed_events, routed_soft),
        "evidence": "net_gate 全量逐题 (S₀-pass 题亦有候选结果); rescued/regress 全部为 fn-call 题见报告",
        "wall_clock_timeouts": n_wall,
        "valid": n_wall == 0,
    }


def routed_run(run_dir, s0_cache_fp, cand_name="skill_iter{t}.md", test_routed_fp="test_routed_results.json"):
    """纯 routed 历史 run (Flash): 仅能复现 historical_routed + 无 soft 提示。"""
    out = {"run": os.path.relpath(run_dir, ROOT), "iters": []}
    log = json.load(open(os.path.join(run_dir, "tf_run_log.json"), encoding="utf-8"))
    s0 = None
    if s0_cache_fp and os.path.exists(s0_cache_fp):
        rows = load_rows(s0_cache_fp)
        s0 = {str(r["id"]): r for r in rows}
    for it in log.get("iters", []):
        rec = {k: it.get(k) for k in ("t", "val_new_delta", "val_best_delta", "val_new_pass", "accepted",
                                      "s_new_chars", "train_mean_best_delta")}
        rec["historical_routed_reproducible"] = False
        rec["why"] = "per-item candidate results on S₀-fail items 未落盘 (routed run 仅存文本 delta)"
        rec["independent"] = "UNAVAILABLE"
        rec["rescued_soft_fabricated"] = False
        out["iters"].append(rec)
    out["s0_cache_on_disk"] = bool(s0)
    out["s0_soft_minus1"] = (sum(1 for r in s0.values() if r.get("soft") == -1) if s0 else None)
    # test routed (300 rows, 仅最终 best)
    tr = os.path.join(run_dir, test_routed_fp)
    if os.path.exists(tr):
        rows = load_rows(tr)
        hard = [r.get("hard") for r in rows if r.get("agent_ok") is True and r.get("pass_rate", -3) >= 0]
        out["test_routed"] = {"n": len(rows), "hard": sum(hard), "pass_hard": round(sum(hard) / max(1, len(hard)), 4),
                              "soft": round(sum(r["pass_rate"] for r in rows if r.get("pass_rate", -3) >= 0) / max(1, len(hard)), 4),
                              "note": "仅最终 best skill; 无 S₀ 同集 soft → 不要据此算 delta"}
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}

    # ---------- Pro ----------
    pro = {}
    p_net = os.path.join(ROOT, "outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034")
    p_routed = os.path.join(ROOT, "outputs/rq3/xmodel_evolver_pro_20261203")
    for label, d in (("netgate_run_174036_original_void600s", os.path.join(p_net, "_backup_20261208_174944")),
                     ("netgate_run_174036_recovered", os.path.join(p_net, "run_20261207_174036"))):
        pro[label] = {}
        for t in (1, 2, 3):
            fp = os.path.join(d, f"net_val_iter{t}.jsonl")
            if os.path.exists(fp):
                pro[label][f"iter{t}"] = from_net_rows(load_rows(fp))
    # 20261203 routed run: 只存文本 delta; 检查有无逐题
    pro["routed_run_20261203"] = {"per_item_available": False,
                                  "historical_delta_from_log": {"iter1": 0.0771, "iter2": 0.0651, "iter3": 0.0530},
                                  "basis": "同 run 141709 s0_cache_val_d5 (Pro live, pass 294/394) 的原始 soft"}
    # 20261206_181350 Iter1 (net, 另一基座 390/337?) 作为参考
    d = os.path.join(ROOT, "outputs/rq3/xmodel_evolver_pro_netgate_20261206_181350/run_20261206_181351")
    if os.path.exists(os.path.join(d, "net_val_iter1.jsonl")):
        pro["netgate_run_181351"] = {"iter1": from_net_rows(load_rows(os.path.join(d, "net_val_iter1.jsonl")))}
    res["pro_evolver"] = pro

    # ---------- GLM ----------
    glm = {}
    g = os.path.join(ROOT, "outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501")
    glm["netgate_run_012501"] = {}
    for t in (1, 2, 3):
        fp = os.path.join(g, f"net_val_iter{t}.jsonl")
        if os.path.exists(fp):
            glm["netgate_run_012501"][f"iter{t}"] = from_net_rows(load_rows(fp))
    res["glm_evolver"] = glm

    # ---------- Flash (historical routed) ----------
    flash = {}
    flash["tf-appsplus-routing-formal-20261113"] = routed_run(
        os.path.join(CB, "tf-appsplus-routing-formal-20261113/run_20261113_101637"), None)
    flash["tf-appsplus-routing-retention-20261113"] = routed_run(
        os.path.join(CB, "tf-appsplus-routing-retention-20261113/run_20261113_152603"), None)
    a1 = os.path.join(CB, "tf48-arm1-full-20261117/run_20261118_091052")
    flash["tf48-arm1-full"] = routed_run(a1, os.path.join(a1, "s0_cache_val_d5.json"))
    a3 = os.path.join(CB, "tf48-arm3-drop-scaffold-20261117/run_20261119_091235")
    flash["tf48-arm3"] = routed_run(a3, os.path.join(a3, "s0_cache_val_d5.json"))
    res["flash_evolver"] = flash

    # ---------- SkillOpt (Pro / GLM): selection split gate vs val ----------
    so = {}
    val_ids = [str(v["id"]) for v in json.load(open(os.path.join(ROOT, "data/appsplus_seed42_boltonsplit/val/items.json"), encoding="utf-8"))]
    for name, dd in (("pro", "outputs/skillopt_appsplus_deepseek-v4-pro_20261203_140259"),
                     ("glm", "outputs/skillopt_appsplus_glm-5.2_20261206_202150")):
        d = os.path.join(ROOT, dd)
        h = json.load(open(os.path.join(d, "history.json"), encoding="utf-8"))
        steps = h if isinstance(h, list) else h.get("steps", [])
        summ = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))
        rows = []
        for s in steps:
            rows.append({k: s.get(k) for k in ("step", "action", "selection_hard", "selection_soft",
                                               "candidate_gate_score", "best_selection_hard")})
        sel = load_rows(os.path.join(d, "selection_eval_baseline/results.json"))
        so[name] = {"gate": "selection split (env_num=99, 前 99 题 of val, seed 42)",
                    "selection_is_subset_of_val": all(str(r["id"]) in val_ids for r in sel),
                    "eval_baseline_n": len(sel),
                    "baseline_hard": sum(1 for r in sel if r.get("pass_rate", -3) == 1) / max(1, len(sel)),
                    "baseline_soft": sum(r.get("pass_rate", 0) for r in sel) / max(1, len(sel)),
                    "best_selection_hard": summ.get("best_selection_hard"),
                    "baseline_selection_hard": summ.get("baseline_selection_hard"),
                    "accepts": sum(1 for r in rows if r["action"] == "accept"),
                    "rejects": sum(1 for r in rows if r["action"] == "reject"),
                    "history_columns": rows[:2],
                    "val_full_recompute": "UNAVAILABLE: 每步 selection_eval 仅 99 题 (val 子集); 其余 295 题无逐题结果"}
    res["skillopt"] = so

    json.dump(res, open(os.path.join(OUT, "recompute.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    # 摘要
    def fmt(d):
        return (f"rescue={d['rescue']} regress={d['regress']} net={d['net']:+d} n={d['n_valid']}"
                + (f" | soft routed={d['soft_routed']:+.4f} indep={d['soft_independent']:+.4f}"
                   if "soft_routed" in d else ""))
    for m in ("pro_evolver", "glm_evolver"):
        for run, iters in res[m].items():
            if not isinstance(iters, dict):
                continue
            for it, v in iters.items():
                if isinstance(v, dict) and "independent" in v:
                    print(f"{m}/{run}/{it}: indep {fmt(v['independent'])} ; resc-only(proj) net={v['rescue_only_projected']['net']:+d}")
    for k, v in res["flash_evolver"].items():
        print(f"flash/{k}: s0_on_disk={v['s0_cache_on_disk']} s0_soft=-1 count={v.get('s0_soft_minus1')} test={v.get('test_routed')}")
    print(f"→ {OUT}/recompute.json")


if __name__ == "__main__":
    main()

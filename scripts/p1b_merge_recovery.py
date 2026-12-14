#!/usr/bin/env python3
"""P1b 离线合并: 把 iter{t} 崩溃题的单侧复核实测结果覆盖回 net_val_iter{t}.jsonl, 重算门控选择。

口径:
  - 原 per_item 里 cand_agent_ok=False 的 (S₀-pass 子集) 被 A_resguard 判为 infra, 不计回归;
    net _gate 则保守计入回归。这里用复核结果给出**真实** pass/fail。
  - 只覆盖复核覆盖到的题 (rollback_iter{t}.json 的 results)。
  - 然后按三门控重选: net(hard_net) / routed(rescue) / A_resguard(τ)。
  - 同时输出 "infra 视为回归" vs "infra 排除(E_resguard 语义)" / "infra→真实复核" 三口径的 net,
    以便量化 wall-clock 误计的影响。

用法:
  python scripts/p1b_merge_recovery.py --run_dir <run> --i 2 \
      --recover outputs/rq3/p1b_recover_20261214/rollback_iter2.json [--taus 0.13,0.15,0.17]
"""
import argparse
import glob
import json
import os
import sys

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "rl/train/verl1/skill_evolution"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import tf_skill_optimizer_appsplus as M  # noqa: E402
from resguard_gate import compute_resguard_stats  # noqa: E402


def _st(pr):
    return M._state(pr)


def _pass_under(s0):
    return {sid for sid, r in s0.items() if _st(r.get("pass_rate")) == 1}


def _net(items, s0_pass):
    res = reg = 0
    for r in items:
        if r.get("cand_agent_ok") is not True:
            continue
        cst = _st(r.get("cand_pass_rate"))
        if cst is None:
            continue
        sid = str(r["id"])
        if sid in s0_pass and cst == 0:
            reg += 1
        elif sid not in s0_pass and cst == 1:
            res += 1
    return res - reg, res, reg


def _net_infra_regress(items, s0_pass):
    """net 保守口径: S₀-pass 且 候选 infra (agent_ok=False) 计为回归。"""
    res = reg = 0
    for r in items:
        sid = str(r["id"])
        if sid in s0_pass and r.get("cand_agent_ok") is not True:
            reg += 1
            continue
        if r.get("cand_agent_ok") is not True:
            continue
        cst = _st(r.get("cand_pass_rate"))
        if cst is None:
            continue
        if sid in s0_pass and cst == 0:
            reg += 1
        elif sid not in s0_pass and cst == 1:
            res += 1
    return res - reg, res, reg


def _tau_rows(items, s0_pass):
    rows = []
    for r in items:
        sid = str(r["id"])
        s0_st = 1 if sid in s0_pass else 0
        cand_st = _st(r.get("cand_pass_rate")) if r.get("cand_agent_ok") is True else None
        rows.append({"id": sid, "s0_status": s0_st, "cand_status": cand_st,
                     "cand_agent_ok": r.get("cand_agent_ok") is True,
                     "s0_pass_rate": float(s0_st),
                     "cand_pass_rate": (float(cand_st) if cand_st is not None else None)})
    return rows


def _select_net(cands, lens):
    best_t, best = None, None
    for t in sorted(cands):
        sc = cands[t]["hard_net"]
        if best is None or sc > best or (sc == best and lens[t] < lens[best_t]):
            best_t, best = t, sc
    return best_t


def _select_routed(cands, lens):
    best_t, best = None, -1.0
    for t in sorted(cands):
        sc = cands[t]["rescue_frac"]
        if sc > best or (abs(sc - best) <= 1e-9 and best_t is not None and lens[t] < lens[best_t]):
            best_t, best = t, sc
    return best_t


def _select_resguard(cands, lens, taus):
    out = {}
    for tau in taus:
        best_t, best_rf = None, -1.0
        for t in sorted(cands):
            rft, rgt = cands[t]["rescue_frac"], cands[t]["regress_frac"]
            if rgt <= tau + 1e-9 and (rft > best_rf or (abs(rft - best_rf) <= 1e-9 and best_t is not None
                                                        and lens[t] < lens[best_t])):
                best_t, best_rf = t, rft
        out[f"tau_{tau}"] = best_t
    return out


def _apply_recovery(items, recover):
    """把复核结果覆盖到 per_item (原地生成新 dict 序列)。"""
    res = recover.get("results", {})
    n_applied = 0
    out = []
    for r in items:
        sid = str(r["id"])
        if sid in res:
            rr = res[sid]
            r = dict(r)
            r["cand_agent_ok"] = bool(rr.get("agent_ok"))
            r["cand_pass_rate"] = rr.get("pass_rate")
            r["_recovered"] = True
            n_applied += 1
        out.append(r)
    return out, n_applied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--recover", required=True)
    ap.add_argument("--taus", default="0.13,0.15,0.17")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rd = args.run_dir if os.path.isabs(args.run_dir) else os.path.join(ROOT, args.run_dir)
    s0 = json.load(open(os.path.join(rd, "s0_cache_val_d5.json"), encoding="utf-8"))
    s0_pass = _pass_under(s0)
    valid_ids = {sid for sid, r in s0.items() if _st(r.get("pass_rate")) is not None}

    lens = {}
    iters = {}
    for fp in sorted(glob.glob(os.path.join(rd, "net_val_iter*.jsonl"))):
        t = int(os.path.basename(fp).replace("net_val_iter", "").replace(".jsonl", ""))
        items = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        iters[t] = [r for r in items if str(r["id"]) in valid_ids]
        sp = os.path.join(rd, f"skill_iter{t}.md")
        lens[t] = len(open(sp, encoding="utf-8").read()) if os.path.exists(sp) else 0

    rcv_path = args.recover if os.path.isabs(args.recover) else os.path.join(ROOT, args.recover)
    recover = json.load(open(rcv_path, encoding="utf-8"))
    t_rcv = recover["iter"]
    orig_items = iters[t_rcv]
    iters[t_rcv], n_applied = _apply_recovery(orig_items, recover)
    print(f"[merge] 复核覆盖 iter{t_rcv}: {n_applied}/{recover['n']} 题 (复核 results 数)")

    # ── 独立派生产物: 仅落 iter{t_rcv} 的 per_item (保留原始 net_val_iter*.jsonl 不动) ──
    deriv_fp = os.path.join(rd, f"net_val_iter{t_rcv}_merged.jsonl")
    with open(deriv_fp, "w", encoding="utf-8") as f:
        for r in iters[t_rcv]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[派生] {os.path.relpath(deriv_fp, ROOT)} (原始 net_val_iter{t_rcv}.jsonl 未改动)")

    # ── 缺失敏感性: 复核覆盖了哪些 infra、哪些没覆盖到 ──
    # 仅看 S₀-pass 子集的 infra 候选 (这些才是被 A_resguard/net 口径分歧影响的题)
    rcv_ids = set(recover.get("results", {}).keys())
    s0_pass_infra = [str(r["id"]) for r in orig_items
                     if str(r["id"]) in s0_pass and r.get("cand_agent_ok") is not True]
    covered = [i for i in s0_pass_infra if i in rcv_ids]
    uncovered = [i for i in s0_pass_infra if i not in rcv_ids]
    rcv_still_infra = [i for i in covered if not recover["results"][i].get("agent_ok")]
    print(f"[缺失] S₀-pass infra 候选={len(s0_pass_infra)} 复核覆盖={len(covered)} 未覆盖={len(uncovered)} "
          f"复核后仍 infra={len(rcv_still_infra)}")

    taus = [float(x) for x in args.taus.split(",")]

    def _stats(items_t):
        rows = _tau_rows(items_t, s0_pass)
        st = compute_resguard_stats(rows)
        net_ex, res, reg = _net(items_t, s0_pass)               # infra 排除 (E_resguard)
        net_inf, _, _ = _net_infra_regress(items_t, s0_pass)     # infra 计回归 (net 保守)
        return {"hard_net": net_ex, "net_infra": net_inf, "rescue": res, "regress": reg,
                "rescue_frac": st["rescue_frac"], "regress_frac": st["regress_frac"],
                "n_s0fail": st["n_s0fail"], "n_s0pass": st["n_s0pass"]}

    cands = {t: _stats(iters[t]) for t in iters}

    # ── 缺失敏感性: 对**未覆盖**的 S₀-pass infra 题做两界 (best: 全 pass / worst: 全 fail) ──
    # 这两界给出 iter2 真实 regress_frac 的可能范围, 据此判断 τ 选择对缺失是否鲁棒。
    def _sens(force_pass):
        items2 = []
        for r in iters[t_rcv]:
            sid = str(r["id"])
            if sid in uncovered:
                r = dict(r)
                r["cand_agent_ok"] = True
                r["cand_pass_rate"] = 1.0 if force_pass else 0.0
            items2.append(r)
        return _stats(items2)
    sens_best, sens_worst = _sens(True), _sens(False)

    print("\n=== 合并后逐轮 (infra 排除 vs net 保守口径) ===")
    for t in sorted(cands):
        d = cands[t]
        print(f" iter{t}: net(infra排除)={d['hard_net']:+d} [res={d['rescue']} reg={d['regress']}] "
              f"| net(infra计入)={d['net_infra']:+d} | rescue_frac={d['rescue_frac']:.3f}({d['n_s0fail']}) "
              f"regress_frac={d['regress_frac']:.3f}" + ("  ← 复核" if t == t_rcv else ""))
    if uncovered:
        print(f" iter{t_rcv} 缺失敏感性 (未覆盖 {len(uncovered)} 题全 pass↔全 fail): "
              f"regress_frac∈[{sens_best['regress_frac']:.3f},{sens_worst['regress_frac']:.3f}] "
              f"net(infra排除)∈[{sens_best['hard_net']:+d},{sens_worst['hard_net']:+d}]")

    # ── 三门比较 + τ 判定 (统一在 valid_ids 同一题集上) ──
    sel = {"net_infra_excluded": _select_net(cands, lens),
           "net_infra_counted": _select_net({t: {"hard_net": cands[t]["net_infra"]} for t in cands}, lens),
           "routed": _select_routed(cands, lens),
           **{f"resguard_{k}": v for k, v in _select_resguard(cands, lens, taus).items()}}
    sel_sens = {"tau_on_sens_best": _select_resguard(
                    {**cands, t_rcv: sens_best}, lens, taus),
                "tau_on_sens_worst": _select_resguard(
                    {**cands, t_rcv: sens_worst}, lens, taus)}
    all_same = len(set(sel.values())) == 1
    print(f"\n=== 三门选择 (n_valid={len(valid_ids)}) ===\n {json.dumps(sel, ensure_ascii=False)}")
    print(f" 缺失敏感性下 τ 选择: {json.dumps(sel_sens, ensure_ascii=False)}")
    print(f" skill 长度: {lens}")
    print(f" 结论: {'三门一致选 iter' + str(sel['net_infra_excluded']) if all_same else '三门选择分歧'}")

    if args.out:
        json.dump({"run_dir": os.path.relpath(rd, ROOT), "merged_iter": t_rcv, "n_applied": n_applied,
                   "derived_jsonl": os.path.relpath(deriv_fp, ROOT),
                   "coverage": {"s0_pass_infra": len(s0_pass_infra), "covered": len(covered),
                                "uncovered": len(uncovered), "still_infra": len(rcv_still_infra)},
                   "missing_sensitivity": {"sens_best": sens_best, "sens_worst": sens_worst} if uncovered else None,
                   "per_iter": {t: cands[t] for t in cands}, "select": sel, "select_missing_sens": sel_sens,
                   "all_gates_agree": all_same, "n_valid": len(valid_ids), "skill_chars": lens},
                  open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()

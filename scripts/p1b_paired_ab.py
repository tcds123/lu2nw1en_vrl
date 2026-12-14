#!/usr/bin/env python3
"""P1b 同缓存冻结 skill 的离线门控 A/B (0 API): net vs A_resguard(τ) vs routed。

口径 (characterization, 非 canonical 门控):
  - 输入 = 已 done 生产 run 的 net_val_iter{t}.jsonl (每轮冻结 skill 在 val390 上的候选结果)。
  - 各轮/各 S₀ 已配对 → 在**两张 cache**上各算一次:
      A) preservation 缓存 endogenous (历史口径: S₀-pass 题候选用该 run 自己的缓存/崩溃) — 仅作对照;
      B) 干净 S₀ 缓存 (同父本独立跑, S₀-pass 题的 S₀ 状态来自干净缓存, 候选结果仍来自 run) — 主口径。
    两者只差 "哪些题算 S₀-pass", 用来分离 "S₀ 缓存脏 (fn-call)" 与 "候选崩溃" 两种混淆。
  - 门控都基于**同一批冻结候选**做选择 (不重生成, 非 oracle 组合):
      net     : accept ⇔ hard_net > best (tie→更短)
      routed  : accept ⇔ rescue_frac > best (S₀-pass 回归不可见)
      resguard: accept ⇔ rescue_frac > best 且 regress_frac ≤ τ (S₀-pass 真实回归硬约束; infra 不臆造回归)
  - 同时输出离线 routed 上限 (rescue 最高候选) 作为参考。

用法:
  python scripts/p1b_paired_ab.py --run_dir <run> \
      [--clean_s0 <path>] [--taus 0.13,0.15,0.17]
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
from resguard_gate import compute_resguard_stats, resguard_decision  # noqa: E402


def _st(pr):
    return M._state(pr)


def _pass_under(s0):
    return {sid for sid, r in s0.items() if _st(r.get("pass_rate")) == 1}


def _net(items, s0_pass):
    res = reg = 0
    for r in items:
        sid = str(r["id"])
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


def _routed_delta(items):
    res = sum(1 for r in items if r.get("cand_agent_ok") is True and _st(r.get("cand_pass_rate")) == 1)
    return res


def _hard_pass(items, s0_pass):
    """该冻结 skill 的 pass = 本 run 中 S₀-pass 且候选过 + S₀-fail 且候选过 (候选结果来自 run)。"""
    return sum(1 for r in items if r.get("cand_agent_ok") is True and _st(r.get("cand_pass_rate")) == 1)


def _hard_pass_clean(items, s0_pass):
    """在干净 S₀ 缓存口径下: skill pass = (sid∈cleanS₀pass ⇒ 候选过) + (sid∉cleanS₀pass ⇒ 候选过)。
    候选中 S₀-pass 题若崩溃 (cand_agent_ok=False) → 干净口径下视为回归盲 = fail (保守)。"""
    n = 0
    for r in items:
        ok = r.get("cand_agent_ok") is True and _st(r.get("cand_pass_rate")) == 1
        if ok:
            n += 1
    return n


def _tau_rows(items, s0_pass):
    """A_resguard 需要的 per_item (双侧)。infra 候选 → cand_status=None (不记回归)。"""
    rows = []
    for r in items:
        sid = str(r["id"])
        s0_st = 1 if sid in s0_pass else 0
        cand_st = _st(r.get("cand_pass_rate")) if r.get("cand_agent_ok") is True else None
        rows.append({"id": sid, "s0_status": s0_st, "cand_status": cand_st,
                     "cand_agent_ok": r.get("cand_agent_ok") is True,
                     "s0_pass_rate": float(s0_st), "cand_pass_rate": (float(cand_st) if cand_st is not None else None)})
    return rows


def _select(score_fn, cands, tie_len=None):
    best_t, best = None, None
    for t in sorted(cands):
        sc = score_fn(t)
        if sc is None:
            continue
        if best is None or sc > best or (sc == best and tie_len and cands[t] < cands[best_t]):
            best_t, best = t, sc
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--clean_s0", default=os.path.join(
        ROOT, "outputs/rq3/xmodel_evolver_pro_20261203/pro_val_s0_cache.json"))
    ap.add_argument("--taus", default="0.13,0.15,0.17")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rd = args.run_dir if os.path.isabs(args.run_dir) else os.path.join(ROOT, args.run_dir)
    s0_endog = json.load(open(os.path.join(rd, "s0_cache_val_d5.json"), encoding="utf-8"))
    # 干净 S₀ cache 形态兼容: list[dict] 或 {id: dict}
    _raw = json.load(open(args.clean_s0, encoding="utf-8"))
    if isinstance(_raw, list):
        s0_clean = {str(r["id"]): r for r in _raw}
    else:
        s0_clean = {str(k): v for k, v in _raw.items()}
    valid_ids = {sid for sid, r in s0_endog.items() if _st(r.get("pass_rate")) is not None}

    iters = {}
    for fp in sorted(glob.glob(os.path.join(rd, "net_val_iter*.jsonl"))):
        t = int(os.path.basename(fp).replace("net_val_iter", "").replace(".jsonl", ""))
        items = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        iters[t] = [r for r in items if str(r["id"]) in valid_ids]
    lens = {}
    for t in iters:
        sp = os.path.join(rd, f"skill_iter{t}.md")
        lens[t] = len(open(sp, encoding="utf-8").read()) if os.path.exists(sp) else 0

    taus = [float(x) for x in args.taus.split(",")]
    report = {"run_dir": os.path.relpath(rd, ROOT), "n_valid": len(valid_ids), "iters": sorted(iters),
              "skill_chars": lens,
              "note": "canonical-val frozen A/B; 门控在**同一批冻结候选**上选择; B=干净S₀缓存主口径"}
    for label, s0 in (("A_endogenous", s0_endog), ("B_clean_s0", s0_clean)):
        s0_pass = _pass_under(s0) & valid_ids
        per_t = {}
        for t in iters:
            net, res, reg = _net(iters[t], s0_pass)
            rows = _tau_rows(iters[t], s0_pass)
            st = compute_resguard_stats(rows)
            per_t[t] = {"hard_net": net, "rescue": res, "regress": reg,
                        "rescue_frac": round(st["rescue_frac"], 4), "regress_frac": round(st["regress_frac"], 4),
                        "n_s0fail": st["n_s0fail"], "n_s0pass": st["n_s0pass"],
                        "routed_delta": _routed_delta(iters[t]), "skill_hard_pass": _hard_pass(iters[t], s0_pass)}
        # 门控选择
        v = {i: per_t[i]["hard_net"] for i in iters}                 # net
        net_sel = _select(lambda t: v[t], lens, tie_len=True)
        rf = {i: per_t[i]["rescue_frac"] for i in iters}
        routed_sel = _select(lambda t: rf[t], lens, tie_len=True)
        # 离线 routed 上限 = 全 val 真实净收益最高者 (rescue-regress 最高), 参考用
        ub_sel = _select(lambda t: per_t[t]["hard_net"], lens, tie_len=True)
        rg = {}
        for tau in taus:
            best_t, best_rf = None, -1.0
            for t in sorted(iters):
                rft, rgt = per_t[t]["rescue_frac"], per_t[t]["regress_frac"]
                if rgt <= tau + 1e-9 and (rft > best_rf or (abs(rft - best_rf) <= 1e-9 and best_t is not None
                                                            and lens[t] < lens[best_t])):
                    best_t, best_rf = t, rft
            rg[f"tau_{tau}"] = best_t
        report[label] = {"per_iter": {t: per_t[t] for t in iters},
                         "select": {"net": net_sel, "routed": routed_sel, "upper_bound_net": ub_sel, **rg}}

    # 打印摘要
    for label in ("A_endogenous", "B_clean_s0"):
        print(f"\n=== {label} (n_valid={len(valid_ids)}) ===")
        pi = report[label]["per_iter"]
        for t in sorted(pi):
            d = pi[t]
            print(f" iter{t}: hard_net={d['hard_net']:+d} (res={d['rescue']} reg={d['regress']}) "
                  f"rescue_frac={d['rescue_frac']:.3f}({d['n_s0fail']}) regress_frac={d['regress_frac']:.3f} "
                  f"routed={d['routed_delta']} skill_pass={d['skill_hard_pass']} len={lens[t]}")
        print(f" 门控选择: {report[label]['select']}")

    dst = args.out or os.path.join(rd, "p1b_paired_ab.json")
    json.dump(report, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[out] {dst}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P1b τ 定档 — 0-API 反事实 replay (仅 val, 不碰 test), full 双侧版。

问题:
  routed 门控只对 S0-fail 题调候选 → 候选在 S0-pass 题 (294 题) 上从未被调 → 回归不可观测
  (回归盲)。A_resguard 要求整 val 双侧评估, 回归是硬约束。历史 routed 轮无法直接给 regress_frac。

本脚本 (0 API, 但需要候选代码):
  - 候选代码来源 (按优先级):
      (a) net_val_iter*.jsonl 中的 `cand_code` 字段 (TF_CAPTURE_CAND_CODE=1 的新 run);
      (b) 回退: 对 S0-fail 题的重建结果本就有 cand_pass_rate (候选状态已知), 无需代码;
          但对 **S0-pass 题**必须有候选代码才能单侧重评 → 否则记为回归不可观测。
  - 在同口径 valid 子集 (S0 pass_rate 数值>=0, 394 val 中 390) 上重建**整 val** per_item:
      S0-fail: 用现成 cand 状态 (候选调用过)。
      S0-pass: 用候选代码经 D5 harness 重评 (0 API) → 真实回归状态; 无代码则盲。
  - 对历史轮做 A_resguard 反事实选择, 扫 τ∈{0.13,0.15,0.17}, 与 routed(取最高 rescue)对照。

⚠️ 若历史 log 无 cand_code (旧 run), S0-pass 行全盲 → regress_frac=0, A_resguard 退化为 routed。
   这正是为何 P1b 需专门跑一个**带候选代码捕获**的单轮 (同父本, 见第 26 号任务)。

用法:
  python scripts/p1b_resguard_tau_replay.py --run_dir <run> [--taus 0.13,0.15,0.17]
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = "/data/zhuldz/lunwen"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "rl/train/verl1/skill_evolution"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import tf_skill_optimizer_appsplus as M  # noqa: E402
from resguard_gate import compute_resguard_stats  # noqa: E402


def _valid_s0_ids(s0):
    return {sid for sid, r in s0.items() if M._state(r.get("pass_rate")) is not None}


def _per_iter(run_dir):
    out = {}
    for fp in sorted(glob.glob(os.path.join(run_dir, "net_val_iter*.jsonl"))):
        t = int(os.path.basename(fp).replace("net_val_iter", "").replace(".jsonl", ""))
        old = {str(r["id"]): r for r in
               (json.loads(l) for l in open(fp, encoding="utf-8") if l.strip())}
        out[t] = old
    return out


def _reevolve(test_code, question, code):
    if not code or not str(code).strip():
        return {"agent_ok": False, "pass_rate": -3.0, "fail_reason": "empty_code"}
    try:
        ev = M._evaluate_d5(code, test_code, question)
        return {"agent_ok": True, "pass_rate": ev.get("pass_rate", -3.0),
                "fail_reason": ev.get("fail_reason", "")[:80]}
    except Exception as e:  # noqa: BLE001
        return {"agent_ok": False, "pass_rate": -3.0, "fail_reason": f"reeval_err:{e!r}"}


def build_full_per_item(rows, s0, items_by_id, valid_ids):
    """重建整 valid val 的 per_item; 对 S0-pass 题用 cand_code 单侧重评补回归 (0 API)。"""
    by_id = {str(r["id"]): r for r in rows.values()}
    codes = {sid: r.get("cand_code") for sid, r in by_id.items() if r.get("cand_code")}
    s0pass_ids = [sid for sid in valid_ids
                  if M._state(s0[sid].get("pass_rate")) == 1 and sid in codes]
    reeval = {}
    if s0pass_ids:
        def _one(sid):
            it = items_by_id[sid]
            return sid, _reevolve(it.get("test_code", ""), str(it.get("question", "")), codes[sid])
        with ThreadPoolExecutor(max_workers=8) as ex:
            for sid, rr in ex.map(_one, s0pass_ids):
                reeval[sid] = rr

    out, blind = [], 0
    for sid in valid_ids:
        s0r = s0[sid]
        s0_st = M._state(s0r.get("pass_rate"))
        r = by_id.get(sid)
        if r is not None and r.get("cand_agent_ok") is True and M._state(r.get("cand_pass_rate")) is not None:
            # 候选调用过 (S0-fail 题) → 用现有值
            cand_st, agent_ok = M._state(r.get("cand_pass_rate")), True
        elif sid in reeval:
            cand_st, agent_ok = M._state(reeval[sid]["pass_rate"]), reeval[sid]["agent_ok"]
        else:
            cand_st, agent_ok = None, False
            if s0_st == 1:
                blind += 1   # S0-pass 题无候选代码 → 回归不可观测
        out.append({"id": sid, "s0_status": s0_st, "cand_status": cand_st,
                    "cand_agent_ok": agent_ok, "s0_pass_rate": s0r.get("pass_rate"),
                    "cand_pass_rate": None if cand_st is None else float(cand_st)})
    return out, blind


def resguard_select(cands, tau):
    best_iter, best_rf, best_len = None, 0.0, None
    trace = []
    for t in sorted(cands):
        st = compute_resguard_stats(cands[t]["per_item"])
        rf, gf = st["rescue_frac"], st["regress_frac"]
        if (rf > best_rf or (abs(rf - best_rf) <= 1e-9 and best_len is not None
                             and cands[t]["len"] < best_len)) and gf <= tau + 1e-9:
            accept = True
        else:
            accept = False
        if accept:
            best_iter, best_rf, best_len = t, rf, cands[t]["len"]
        trace.append({"t": t, "rescue_frac": round(rf, 4), "regress_frac": round(gf, 4),
                      "rescued": st["rescued"], "n_s0fail": st["n_s0fail"],
                      "regressed": st["regressed"], "n_s0pass": st["n_s0pass"], "accept": accept})
    return best_iter, trace


def routed_select(cands):
    best_iter, best_rf, best_len = None, -1.0, None
    for t in sorted(cands):
        rf = compute_resguard_stats(cands[t]["per_item"])["rescue_frac"]
        if rf > best_rf or (abs(rf - best_rf) <= 1e-9 and best_len is not None
                            and cands[t]["len"] < best_len):
            best_iter, best_rf, best_len = t, rf, cands[t]["len"]
    return best_iter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--split_dir", default=os.path.join(ROOT, "data/appsplus_seed42_boltonsplit"))
    ap.add_argument("--taus", default="0.13,0.15,0.17")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    run_dir = args.run_dir if os.path.isabs(args.run_dir) else os.path.join(ROOT, args.run_dir)
    taus = [float(x) for x in args.taus.split(",")]
    out_dir = args.out_dir or os.path.join(
        ROOT, "outputs/rq3", "p1b_tau_replay_" + os.path.basename(run_dir))
    os.makedirs(out_dir, exist_ok=True)

    s0 = json.load(open(os.path.join(run_dir, "s0_cache_val_d5.json"), encoding="utf-8"))
    valid_ids = _valid_s0_ids(s0)
    items_by_id = {str(it["id"]): it for it in M.load_split(args.split_dir, "val")}
    iters = _per_iter(run_dir)
    n_code = {str(r["id"]) for rows in iters.values() for r in rows.values() if r.get("cand_code")}
    print(f"[P1b replay] val S0={len(s0)} valid={len(valid_ids)} 轮={len(iters)} "
          f"带 cand_code 的题={len(n_code)}")

    cands = {}
    for t, rows in iters.items():
        per_item, blind = build_full_per_item(rows, s0, items_by_id, valid_ids)
        st = compute_resguard_stats(per_item)
        cands[t] = {"per_item": per_item, "len": len(rows)}
        print(f"  iter{t}: rescue_frac={st['rescue_frac']:.4f} ({st['rescued']}/{st['n_s0fail']}) "
              f"regress_frac={st['regress_frac']:.4f} ({st['regressed']}/{st['n_s0pass']}) "
              f"[S0-pass 盲={blind}]")

    summary = {"run_dir": os.path.relpath(run_dir, ROOT), "n_valid": len(valid_ids),
               "s0pass_blind_note": "盲行=cand_agent_ok=False, 不计回归 (保守不臆造)"}
    rsel = routed_select(cands)
    summary["routed_select"] = rsel
    for tau in taus:
        sel, trace = resguard_select(cands, tau)
        summary[f"resguard_tau_{tau}"] = {"select": sel, "trace": trace}
        print(f"[tau={tau}] A_resguard select={sel}  "
              f"({'= routed' if sel == rsel else '≠ routed(' + str(rsel) + ')'})")

    json.dump(summary, open(os.path.join(out_dir, "replay_summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[out] {os.path.join(out_dir, 'replay_summary.json')}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P0-1 Flash 历史完整性复核 (0 API, 只读) — 逐题证据落盘。

四部分:
  A. Flash Train80 S₀ 缓存的 27 道失败是否都是"模型真失败" (infra / 题目缺陷 / 路由歧义)
  B. Flash Val100 selection 用 v2 契约重判分, 对比旧 hard (有原始 response → 可离线重判)
  C. Test2765 逐题缺陷集合与 275 救回 / 201 回归 的交集
  D. Test2765 配对敏感性: 原始 / 排除 guarded-fail / 排除 guarded-fail∪ambiguity
输出: outputs/rq3/p0_1_flash/flash_audit.json
"""
import json
import os
import sys
from collections import Counter

ROOT = "/data/zhuldz/lunwen"
SE = os.path.join(ROOT, "rl/train/verl1/skill_evolution")
sys.path.insert(0, os.path.join(SE, "code"))
sys.path.insert(0, SE)

from json2parquet_skillopt import truncate_test_code  # noqa: E402
import appsplus_eval_runner as R  # noqa: E402

OUT = os.path.join(ROOT, "outputs/rq3/p0_1_flash")
CONTRACT = os.path.join(ROOT, "outputs/rq3/p0_2_contract")
CB = os.path.join(ROOT, "rl/train/verl1/outputs/crossmodel_baseline")
TRAIN_S0 = os.path.join(CB, "tf-appsplus-routing-formal-20261113/train_s0_cache.json")
VAL100 = os.path.join(CB, "appsplus-skillopt-flash-20261111-v2/train/selection_eval_baseline/results.json")
ARM1 = os.path.join(CB, "tf48-arm1-full-20261117/run_20261118_091052/test_independent_results.json")
BL = os.path.join(CB, "phase3b-static-baseline-2765-20261120/run_20261120_030416_full")


def as_items(o):
    return list(o.values()) if isinstance(o, dict) else o


def mcnemar_exact(b, c):
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(ids, base, arm):
    ids = [i for i in ids if i in base and i in arm]
    b = sum(1 for i in ids if base[i] == 0 and arm[i] == 1)
    c = sum(1 for i in ids if base[i] == 1 and arm[i] == 0)
    n, a1, a0 = len(ids), sum(arm[i] for i in ids), sum(base[i] for i in ids)
    return {"n": n, "base_pass": a0, "arm_pass": a1, "delta_n": a1 - a0,
            "delta_pp": round(100 * (a1 - a0) / max(1, n), 3), "rescued": b, "regressed": c,
            "mcnemar_p": float(f"{mcnemar_exact(b, c):.3g}"),
            "p1_rescue_share": round(b / max(1, b + c), 4)}


def oracle_split(split):
    p = os.path.join(CONTRACT, f"contract_{split}.json")
    return {str(r["id"]): r for r in json.load(open(p, encoding="utf-8"))}


def guarded_fail(o):
    """stdin 题: 加了题面入口守卫仍不能全过 → 题目/期望输出存疑 (与模型无关)。"""
    return {i for i, r in o.items() if r.get("task_type") == "stdin"
            and int(r.get("oracle_pass_guarded", r.get("oracle_pass", 0))) < int(r.get("n_pairs", 1))}


def ambiguity(o):
    tags = ("ambiguous_list_route", "class_sig_but_pipe_io", "starter_fn_is_stdin",
            "pipe_with_list_example")
    return {i for i, r in o.items() if set(r.get("defects", [])) & set(tags)}


def hard_defect(o):
    """硬缺陷: 题面/test_code 本身不可用 (与模型无关)。"""
    return {i for i, r in o.items() if "test_code_not_json" in r.get("defects", [])
            or "no_test_pairs" in r.get("defects", [])}


# ---------------------------------------------------------------- A. Train80 失败池
def part_a():
    d = json.load(open(TRAIN_S0, encoding="utf-8"))
    recs = as_items(d)
    sample = recs[0] if recs else {}
    def get(r, k):
        return r.get(k) if isinstance(r, dict) else None
    fails = [r for r in recs if not (int(get(r, "hard") or 0) == 1)]
    o = oracle_split("train")
    gf, amb, hd = guarded_fail(o), ambiguity(o), hard_defect(o)
    rows = []
    for r in fails:
        i = str(get(r, "id"))
        rr = o.get(i, {})
        rows.append({"id": i, "agent_ok": get(r, "agent_ok"),
                     "hard": get(r, "hard"), "fail_reason": str(get(r, "fail_reason") or "")[:120],
                     "route": rr.get("task_type"),
                     "guarded_fail": i in gf, "ambiguity": i in amb, "hard_defect": i in hd})
    infra = [x["id"] for x in rows if x["agent_ok"] is not True]
    return {"source": TRAIN_S0, "n_records": len(recs), "n_fail": len(fails),
            "sample_keys": sorted(sample.keys()) if isinstance(sample, dict) else None,
            "n_infra": len(infra), "infra_ids": infra,
            "n_guarded_fail": sum(x["guarded_fail"] for x in rows),
            "n_hard_defect": sum(x["hard_defect"] for x in rows),
            "n_ambiguity": sum(x["ambiguity"] for x in rows),
            "route_hist": dict(Counter(x["route"] for x in rows)),
            "fail_reason_top": Counter(x["fail_reason"].split(":")[0][:40] for x in rows).most_common(10),
            "rows": rows}


# ---------------------------------------------------------------- B. Val100 离线重判
def part_b():
    recs = as_items(json.load(open(VAL100, encoding="utf-8")))
    o = oracle_split("val")
    vi = as_items(json.load(open("/data/zhuldz/skillopt/data/appsplus_capped_seed42/val/items.json",
                                 encoding="utf-8")))
    item = {str(x["id"]): x for x in vi}
    rows, flips = [], []
    for r in recs:
        i = str(r["id"])
        old = r.get("hard")
        resp = r.get("response")
        it = item.get(i)
        if resp is None or it is None:
            rows.append({"id": i, "old_hard": old, "rejudge": None, "note": "no_response"})
            continue
        try:
            ev = R.evaluate(resp, truncate_test_code(it["test_code"]), it.get("question", ""),
                            it.get("starter_code", "") or "")
            new = ev["hard"]
            rows.append({"id": i, "old_hard": old, "new_hard": new, "route": ev["route"],
                         "rules_hash": ev["rules_hash"]})
            if int(bool(old)) != int(bool(new)):
                flips.append({"id": i, "old": old, "new": new, "route": ev["route"],
                              "route_evidence": ev["route_evidence"],
                              "fail_reason": str(ev["fail_reason"])[:160]})
        except Exception as e:
            rows.append({"id": i, "old_hard": old, "rejudge": None, "note": f"exception: {e!r}"[:200]})
    ok = [x for x in rows if x.get("new_hard") is not None]
    return {"source": VAL100, "n": len(recs), "n_rejudged": len(ok),
            "old_pass": sum(int(bool(x["old_hard"])) for x in ok),
            "new_pass": sum(int(bool(x["new_hard"])) for x in ok),
            "n_flip": len(flips), "flips": flips,
            "n_guarded_fail_in_val": len(guarded_fail(o)),
            "rules_hash": R.RULES_HASH,
            "note": "重判分只改 evaluator 口径, 不重跑模型; 不等于真实重评"}


# ---------------------------------------------------------------- C/D. Test2765
def load_test_bits():
    import glob
    arm = {str(r["id"]): r for r in as_items(json.load(open(ARM1, encoding="utf-8")))}
    s0, sk = {}, {}
    for fp in sorted(glob.glob(os.path.join(BL, "chunks", "chunk_*.json"))):
        c = json.load(open(fp, encoding="utf-8"))
        s0.update({str(k): v for k, v in (c.get("s0") or {}).items()})
        sk.update({str(k): v for k, v in (c.get("skillopt") or {}).items()})
    return arm, s0, sk


def bits(rs, ids):
    return {i: int(bool(rs[i]["hard"])) for i in ids
            if i in rs and rs[i].get("agent_ok") is True}


def part_cd():
    arm, s0, sk = load_test_bits()
    o = oracle_split("test")
    gf, amb, hd = guarded_fail(o), ambiguity(o), hard_defect(o)
    repl_p = os.path.join(CONTRACT, "replay_test.json")
    replay = {str(r["id"]): r for r in json.load(open(repl_p, encoding="utf-8"))} \
        if os.path.exists(repl_p) else {}
    route_flip = {i for i in o if i in replay
                  and replay[i].get("legacy", {}).get("hard") != replay[i].get("v2", {}).get("hard")}
    all_ids = sorted(set(s0) & set(arm), key=int)
    a, s, k = bits(arm, all_ids), bits(s0, all_ids), bits(sk, all_ids)
    common = set(a) & set(s)
    rescued = {i for i in common if s[i] == 0 and a[i] == 1}
    regressed = {i for i in common if s[i] == 1 and a[i] == 0}

    excl = {"none": set(), "route_flip": route_flip, "guarded_fail": gf,
            "hard_defect": hd, "defect_union": route_flip | gf | hd,
            "defect_union_plus_ambiguity": route_flip | gf | hd | amb}
    sens = {}
    for name, e in excl.items():
        ids = [i for i in all_ids if i not in e]
        sens[f"arm1_vs_s0|{name}"] = paired(ids, s, a)
        sens[f"arm1_vs_skillopt|{name}"] = paired(ids, k, a)

    def inter(nm, st):
        return {"set": nm, "n": len(st), "in_set": len(st & set(o)),
                "rescued_in": len(rescued & st), "regressed_in": len(regressed & st),
                "rescued_ids": sorted(rescued & st, key=int),
                "regressed_ids": sorted(regressed & st, key=int)}
    agree = [i for i in all_ids if s0[i].get("agent_ok") is True and arm[i].get("agent_ok") is True]
    return {"inputs": {"arm1": ARM1, "baseline": BL, "n_common": len(all_ids),
                       "n_both_agent_ok": len(agree),
                       "n_arm_agent_ok": sum(1 for i in all_ids if arm[i].get("agent_ok") is True),
                       "n_s0_agent_ok": sum(1 for i in all_ids if s0[i].get("agent_ok") is True),
                       "response_persisted": "chunks 仅存 response_chars → Arm1/S₀ 历史 response 不可还原"},
            "defect_sets": {n: len(e) for n, e in excl.items()},
            "defect_ids": {n: sorted(e, key=int)[:200] for n, e in excl.items()},
            "overlap": {"n_rescued": len(rescued), "n_regressed": len(regressed),
                        **{k_: v for nm, st in (("route_flip", route_flip), ("guarded_fail", gf),
                                                ("hard_defect", hd), ("defect_union", route_flip | gf | hd),
                                                ("ambiguity", amb))
                           for k_, v in ((f"{nm}_rescued", len(rescued & st)),
                                         (f"{nm}_regressed", len(regressed & st)))},
                        "detail": [inter(nm, st) for nm, st in
                                   (("route_flip", route_flip), ("guarded_fail", gf),
                                    ("hard_defect", hd), ("defect_union", route_flip | gf | hd),
                                    ("ambiguity", amb))]},
            "sensitivity": sens,
            "baseline_semantics": "S₀/SkillOpt 的 hard 含 infra 失败按 0 计; 敏感性分析仅在同 agent_ok 子集上配对, n 会小于 2765"}


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"rules_hash": R.RULES_HASH,
           "A_train80_failpool": part_a(),
           "B_val100_rejudge": part_b(),
           "CD_test2765": part_cd()}
    with open(os.path.join(OUT, "flash_audit.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    a = rep["A_train80_failpool"]
    print("A:", {k: a[k] for k in ("n_records", "n_fail", "n_infra", "n_guarded_fail",
                                   "n_hard_defect", "n_ambiguity", "route_hist")})
    b = rep["B_val100_rejudge"]
    print("B:", {k: b[k] for k in ("n", "n_rejudged", "old_pass", "new_pass", "n_flip")})
    cd = rep["CD_test2765"]
    print("CD inputs:", cd["inputs"])
    print("defect_sets:", cd["defect_sets"])
    print("overlap:", {k: v for k, v in cd["overlap"].items() if k != "detail"})
    for k, v in cd["sensitivity"].items():
        print(k, v)


if __name__ == "__main__":
    main()

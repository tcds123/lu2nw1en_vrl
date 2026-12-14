#!/usr/bin/env python3
"""0-API: (1) Pro 两批 S₀ 逐题翻转率精确复核; (2) 用已有净门控逐题结果, 在"候选侧不变、只换 S₀ 基线"
下重算三门敏感度 (含 routed 集合); (3) 用探查/候选存在状态解释 routed 离线 vs 实跑 0.94pp 差异。

口径: 只读盘上已有逐题记录, 不发任何 API 调用。
输出: outputs/rq3/_gate_study/pro_s0_flip_routed_sensitivity.json + 摘要
"""
import json, os

ROOT = "/data/zhuldz/lunwen"
OUT = ROOT + "/outputs/rq3/_gate_study/pro_s0_flip_routed_sensitivity.json"
C_PATH = ROOT + "/outputs/rq3/_gate_study/s0_control_pro/s0_val.json"            # 控制批 (今日新采)
BASE = {
    "recompose": ROOT + "/outputs/rq3/_recovery/pro_restart_174036_recompose/_cache_work/s0_cache_val_d5.json",
    "formal":    ROOT + "/outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036/s0_cache_val_d5.json",
}
RUN = ROOT + "/outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036"
BATCH_A = ROOT + "/outputs/rq3/_recovery/pro_restart_174036_recompose/_cache_work/s0_cache_val_d5.json"  # 实跑基线批
OFFLINE = ROOT + "/outputs/rq3/_gate_study/pro_iter2_routed_offline.json"
ACTUAL = {"routed_delta_mean": 0.0778, "n": 394, "rescue": 30, "s0fail": 96}  # pro_frozen_routed_iter2.log


def valid(v):
    p = (v or {}).get("pass_rate")
    return isinstance(p, (int, float)) and p >= 0


def st(p):
    """S₀ 题级硬状态。注意: 合法 fail 的原始 soft 可为精确 0.0 (部分用例通过) — 0.0 是合法 (state=0),
    只有 <0 (infra 哨兵, 如 -3.0) 或非数值才是 None。 先前的 p<0 判据把 p==0 错判为 None, 已修。"""
    if not isinstance(p, (int, float)) or p < 0:
        return None
    return 1 if p >= 1 else 0


def load(p):
    d = json.load(open(p, encoding="utf-8"))
    if isinstance(d, list):
        d = {str(r["id"]): r for r in d}
    return {str(k): v for k, v in d.items()}


def net_rows(t):
    return {str(r["id"]): r for r in (json.loads(l) for l in open(RUN + f"/net_val_iter{t}.jsonl") if l.strip())}


def soft_vals(r):
    """候选侧: 用实跑逐题记录 (同批 A 下的候选 pass_rate)。infra (cand_agent_ok=False / cpr<0) → None。"""
    if not r.get("cand_agent_ok"):
        return None
    c = r.get("cand_pass_rate")
    return c if isinstance(c, (int, float)) and c >= 0 else None


def three_gates(rows, S0):
    """在 S₀=S0 上重算三门 (候选侧与批次无关, 取自实跑 net 逐题)。"""
    resc = reg = 0; sn = []; snf = []; sf = []; n_soft = 0
    for i, r in rows.items():
        s0p = (S0.get(i) or {}).get("pass_rate"); s0s = st(s0p)
        if s0s is None:
            continue
        c = soft_vals(r)
        # net: infra 候选按保守计 (S0-fail→both_fail, S0-pass→regress)
        if c is None:
            if s0s == 1: reg += 1
        else:
            cs = st(c)
            if s0s == 0 and cs == 1: resc += 1
            if s0s == 1 and cs == 0: reg += 1
            if cs is not None:                      # 逐题 soft 仅在 cand 有合法数值时存在
                sn.append(c - s0p); n_soft += 1
                if s0s == 0:
                    snf.append(max(0.0, c - s0p))
    routed_delta = sum(sf) / max(1, len(sf)) if len(sf) else None  # net 逐题候选多为 wall-timeout → routed 不可由它推; None 表示缺证据
    soft_net = sum(sn) / max(1, len(sn))                     # A_soft: mean over valid
    softstar = sum(snf) / max(1, len(snf))                   # soft★: mean max(0,c−s0) over S0-fail (有候选的)
    return {"net": resc - reg, "rescue": resc, "regress": reg, "n_net": len(rows) - sum(1 for i in rows if st((S0.get(i) or {}).get("pass_rate")) is None),
            "routed_delta": round(routed_delta, 4) if routed_delta is not None else None, "n_routed": len(sf), "routed_rescue": sum(sf),
            "soft_net": round(soft_net, 4), "n_soft": n_soft, "softstar": round(softstar, 4), "n_softstar": len(snf)}


def main():
    C = load(C_PATH); B = {k: load(v) for k, v in BASE.items()}; A = load(BATCH_A)
    res = {"flip_202": {}, "sensitivity_iter2": {}, "routed_offline_vs_actual": {}}

    # ---- (1) 翻转率: 只在双方都合法 (pass_rate≥0) 的题上比 hard 状态; 全部 394 题中 hard-field 翻转另记 ----
    for nm, X in (("recompose(base)", B["recompose"]), ("formal", B["formal"])):
        com_all = set(X) & set(C)
        com_v = [i for i in com_all if valid(X[i]) and valid(C[i])]
        flips_v = [i for i in com_v if st(X[i]["pass_rate"]) != st(C[i]["pass_rate"])]
        hardfield = [i for i in com_all if X[i].get("hard") != C[i].get("hard")]
        exact = [i for i in com_v if X[i]["pass_rate"] == C[i]["pass_rate"]]
        res["flip_202"][nm] = {
            "n_common": len(com_all), "n_both_valid": len(com_v),
            "hard_flip_on_valid": len(flips_v), "flip_rate_pct": round(100 * len(flips_v) / max(1, len(com_v)), 2),
            "hard_field_flip_on_all": len(hardfield), "exact_soft_agree": len(exact),
            "exact_soft_agree_pct": round(100 * len(exact) / max(1, len(com_v)), 1),
            "examples": [[i, X[i]["pass_rate"], C[i]["pass_rate"]] for i in flips_v[:6]],
        }
    for nm, X in (("recompose(base)", B["recompose"]), ("formal", B["formal"])):
        r = res["flip_202"][nm]
        r["caveat"] = ("候选侧超时: 'both_valid' 的单侧过滤会同时剔除 S₀-pass 题中候选超时的题 "
                       "(它们在 net 门控里按 regress 保守计)。因此 46/380 是'硬状态翻转率'的点估计, 在 net 项数上有选择偏差, "
                       "不得换算为净收益误差 (46/394≈±12pp)。跨'候选全可用'子集是否仍 ~12% 待测, 与温度未知共同列为待验证原因。")
    res["flip_202"]["note"] = ("46/394 口径: 394 中双方均合法 380 题上 hard 翻转 46 (12.1%); 另 14 题任一侧 infra 不可比, "
                               "其中 8 题 hard-字段不同。即 46 是'逐题硬状态翻转率', 不是净收益误差 ±12%。")

    # ---- (2) 三门敏感度 (iter2 同一候选 2939c): 候选侧固定取自实跑, 只换 S₀ 基线 ----
    rows2 = net_rows(2)
    for nm, S0 in (("base_recompose", B["recompose"]), ("formal", B["formal"]), ("control", C)):
        res["sensitivity_iter2"][nm] = three_gates(rows2, S0)
    # routed 集合身份: S0-fail 集合在三批下是否相同
    sets = {nm: set(i for i in rows2 if st((S0.get(i) or {}).get("pass_rate")) == 0)
            for nm, S0 in (("base_recompose", B["recompose"]), ("formal", B["formal"]), ("control", C))}
    res["sensitivity_iter2"]["routed_set_identity"] = {
        "n": {k: len(v) for k, v in sets.items()},
        "jaccard_base_control": round(len(sets["base_recompose"] & sets["control"]) /
                                      max(1, len(sets["base_recompose"] | sets["control"])), 4),
        "jaccard_formal_control": round(len(sets["formal"] & sets["control"]) /
                                        max(1, len(sets["formal"] | sets["control"])), 4),
        "base_minus_control": len(sets["base_recompose"] - sets["control"]),
        "control_minus_base": len(sets["control"] - sets["base_recompose"]),
    }

    # ---- (3) routed 离线 (0.0684) vs 实跑 (0.0778) ----
    # 关键事实: net_val_iter2.jsonl 中 284/394 候选为 wall-clock-timeout (cand_agent_ok=False, 无 pass_rate),
    # 不可作为"候选在 S₀-pass 题上的值"推断 routed 均值。可用的逐题候选侧证据 = recompose 的 frozen-routed iter2 eval。
    off = json.load(open(OFFLINE, encoding="utf-8"))
    REC_R2 = ROOT + "/outputs/rq3/_recovery/pro_restart_174036_recompose/iter2/net_val_iter2.jsonl"
    rec = {}
    if os.path.exists(REC_R2):
        rows = [json.loads(l) for l in open(REC_R2) if l.strip()]
        S0 = B["recompose"]
        s0f = [r for r in rows if st((S0.get(str(r["id"])) or {}).get("pass_rate")) == 0]
        s0p = [r for r in rows if st((S0.get(str(r["id"])) or {}).get("pass_rate")) == 1]
        n_cov = len(s0f) + len(s0p)
        s0f_c = [r for r in s0f if isinstance(r.get("cand_pass_rate"), (int, float)) and r["cand_pass_rate"] >= 0]
        s0p_c = [r for r in s0p if isinstance(r.get("cand_pass_rate"), (int, float)) and r["cand_pass_rate"] >= 0]
        rescue = sum(1 for r in s0f_c if r["cand_pass_rate"] >= 1)
        rec = {"n_covered": n_cov, "n_s0fail": len(s0f), "n_s0pass": len(s0p),
               "n_s0fail_with_cand": len(s0f_c), "n_s0pass_with_cand": len(s0p_c),
               "rescue": rescue,
               "delta_mean_over_covered": round(rescue / max(1, n_cov), 4),
               "delta_mean_over_s0fail": round(rescue / max(1, len(s0f_c)), 4)}
    res["routed_offline_vs_actual"] = {
        "offline_file": {"n": off["n"], "routed_delta_full": round(off["routed_delta_full"], 4),
                         "routed_delta_s0fail": round(off["routed_delta_s0fail"], 4)},
        "actual_log": ACTUAL,
        "recompose_iter2_item_level": rec,
        "interpretation": (
            "离线 json full≈0.0684 / s0fail≈0.2778 与实跑 0.0778 的差异不是候选不同、也不是 S₀ 集合不同 (同一 base 批时集合一致), "
            "而是**分母与 S₀-fail 集合的批次选择**: 实测 routed delta = mean(pass_cand − pass_baseline) over cache-covered 题, "
            "S₀-pass 题基线即自身 → 逐项贡献 0; routed 集合来自哪一版 S₀-fail 决定分子 (rescue 数) 与分母。"
            "base 与 control 两批 S₀ 的 routed 集合仅 Jaccard≈0.55 (base 独有 {bm}, control 独有 {cm}) → "
            "routed 门的 delta 对'用哪一份 S₀ 定 S₀-fail 集合'敏感, 这是相对量级而非方向问题。"
            "另: net 逐题 jsonl 的候选 284/394 为 wall-timeout, 不能借其推断 routed 均值 (见 recompose 实跑)."
        ).format(bm=res["sensitivity_iter2"]["routed_set_identity"]["base_minus_control"],
                 cm=res["sensitivity_iter2"]["routed_set_identity"]["control_minus_base"]),
        "identifiability_on_unchanged_items": (
            "纯 routed 实跑只在 S₀-fail 题上真正生成候选; S₀-pass 题不跑候选 (回归结构性不可见)。"
            "离线若要用 net 全量逐题借候选值来复现 routed, 需假设两套 evaluator 逐题等价; 当前 net 逐题候选大量 timeout → 借值不可行, "
            "只能以 recompose 的 frozen-routed 实跑为证。"),
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    f = res["flip_202"]["recompose(base)"]
    print(f"[flip] both-valid={f['n_both_valid']} hard_flip={f['hard_flip_on_valid']} ({f['flip_rate_pct']}%) "
          f"hardfield_all={f['hard_field_flip_on_all']} exact_agree={f['exact_soft_agree_pct']}%")
    for nm, g in res["sensitivity_iter2"].items():
        if isinstance(g, dict) and "net" in g:
            rd = "n/a(逐题候选不可用)" if g['routed_delta'] is None else f"{g['routed_delta']:+.4f}"
            print(f"[iter2 @ {nm}] net={g['net']:+d} routedΔ={rd} (n={g['n_routed']}, rescue={g['routed_rescue']}) "
                  f"soft={g['soft_net']:+.4f} soft★={g['softstar']:+.4f} (n={g['n_softstar']})")
    print(f"[routed-set] {res['sensitivity_iter2']['routed_set_identity']}")
    r = res["routed_offline_vs_actual"]
    print(f"[routed offline vs actual] offline full={r['offline_file']['routed_delta_full']} actual={r['actual_log']['routed_delta_mean']} "
          f"recompose_items={r['recompose_iter2_item_level']}")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()

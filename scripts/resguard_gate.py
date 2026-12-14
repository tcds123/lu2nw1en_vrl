#!/usr/bin/env python3
"""A_resguard: 救回驱动 + 真实回归保护 门控 (Stage 4 独立实现, 0 API)。

设计目标 — 修 A_net 的"净和对消"与 routed 的"回归盲":

| 口径          | 评估集   | 回归可观测 | 门控信号                         | 缺陷                         |
|---------------|----------|-----------|----------------------------------|------------------------------|
| A_net (net)   | 全 val   | 是        | hard net = rescue - regress      | 大量回归可对消救回           |
| soft          | 全 val   | 是        | mean(cand-s0) over all valid     | 微差噪声, rescue≈regress     |
| routed (现)   | 仅 S0-fail| 否(结构性0)| mean_delta on S0-fail           | 完全看不见回归               |
|              |          |           |                                  |                              |
| A_resguard ← | 全 val   | 是        | rescue_frac 主序 + regress 硬约束 | (本文件)                     |

A_resguard 判据:
  rescue_frac  = rescued / n_s0fail          # S0-fail 子集救回比例 (主信号, 救回驱动)
  regress_frac = regressed / n_s0pass         # S0-pass 子集回归比例 (真实回归, 硬约束)
  accept ⇔ rescue_frac > best_rescue_frac  AND regress_frac <= tau
  tie (rescue_frac 相等) → 取更短 skill。

关键区别:
  - 区别于 A_net: 不用净和, 救回与回归**分离**; 回归是**一票否决式上限**而非可对消的抵消项。
  - 区别于 routed: 在**全 val** 上评估 → 回归**真实可观测** (S0-pass 题也跑候选),
    而非 routed 那样结构性地把 S0-pass 固定为 cache(回归恒 0)。
  - tau 为回归容忍上限 (默认 0 = 零回归容忍; 可调做消融)。

纯函数、无 I/O、无 API; per_item 形如 eval_net 输出:
  {"s0_pass_rate": float, "cand_pass_rate": float|None, "s0_status": 0|1|None, ...}
  s0/cand pass_rate <0 或非数值 = infra, 双侧排除 (与 eval_net 同口径)。
"""
from statistics import mean


def _pass_of(pr):
    """pass_rate → 1/0/None (>=1→1, ==0→0, <0 或非数值→None infra)。"""
    if isinstance(pr, (int, float)) and pr >= 0:
        return 1 if pr >= 1.0 else 0
    return None


def compute_resguard_stats(per_item):
    """从 eval_net per_item 计算 rescue_frac / regress_frac / 计数。

    返回 dict:
      n_valid, n_s0pass, n_s0fail,
      rescued (s0fail→cand pass), regressed (s0pass→cand fail),
      rescue_frac, regress_frac, rescue_net(=rescued-regressed),
      mean_soft_delta (诊断, 同 soft 口径, 供对照)
    """
    n_s0pass = n_s0fail = rescued = regressed = 0
    soft_deltas = []
    for r in per_item:
        sp = _pass_of(r.get("s0_pass_rate"))
        cp = _pass_of(r.get("cand_pass_rate"))
        if sp is None or cp is None:
            continue  # infra 两侧排除
        s0pr = r["s0_pass_rate"]; cpr = r["cand_pass_rate"]
        soft_deltas.append(cpr - s0pr)
        if sp == 0:
            n_s0fail += 1
            if cp == 1:
                rescued += 1
        else:  # sp == 1
            n_s0pass += 1
            if cp == 0:
                regressed += 1
    n_valid = n_s0pass + n_s0fail
    rescue_frac = rescued / n_s0fail if n_s0fail else 0.0
    regress_frac = regressed / n_s0pass if n_s0pass else 0.0
    return {
        "n_valid": n_valid, "n_s0pass": n_s0pass, "n_s0fail": n_s0fail,
        "rescued": rescued, "regressed": regressed,
        "rescue_frac": rescue_frac, "regress_frac": regress_frac,
        "rescue_net": rescued - regressed,
        "mean_soft_delta": (sum(soft_deltas) / len(soft_deltas)) if soft_deltas else 0.0,
    }


def resguard_decision(per_item, best_rescue_frac, tau=0.0, s_new_len=None, best_len=None):
    """A_resguard 单轮裁决。

    accept ⇔ rescue_frac > best_rescue_frac AND regress_frac <= tau
              (tie rescue_frac 相等 → 需更短 skill)
    返回 (accept: bool, stats: dict, reason: str)。
    """
    st = compute_resguard_stats(per_item)
    rf, gf = st["rescue_frac"], st["regress_frac"]
    if gf > tau:
        return False, st, f"regress_frac={gf:.4f}>tau={tau:.4f} (回归超限, 否决)"
    if rf > best_rescue_frac:
        if s_new_len is not None and best_len is not None and s_new_len >= best_len:
            # rescue 升但 skill 不更短: 仍接受 (救回优先), 仅记
            pass
        return True, st, f"rescue_frac={rf:.4f}>best={best_rescue_frac:.4f} 且 regress_frac={gf:.4f}<=tau (接受)"
    if rf == best_rescue_frac and s_new_len is not None and best_len is not None and s_new_len < best_len:
        return True, st, f"rescue_frac={rf:.4f}=best 且 len↓ (接受)"
    return False, st, f"rescue_frac={rf:.4f}<=best={best_rescue_frac:.4f} (救回未升, 保留)"


def resguard_proxy_decision(single_stats, pair_stats, base_frac=0.0, tau=0.25):
    """A_resguard 对「单候选 vs 两候选互补组合」的代理裁决 (0 API, 仅在已有候选集上)。

    pair_stats: 由组合两候选的 per_item 合成 (任一候选 pass→组合 pass; 两者都 fail→fail),
    即对每题取"组合救回"=任一候选救回, "组合回归"=任一候选回归? NO —
    回归取"两者都回归"(更安全口径)避免组合把单候选的个别回归也累加。
    ⚠️ 真实部署中组合需要两道 prompt 各跑一遍 (2x API); 此处仅用 val 已有 cache 做**代理估计**,
       用来在写任何 API 实验前判断"组合是否值得"。

    accept ⇔ (combo rescue_frac > best_single rescue_frac) 且 combo regress_frac <= tau。
    """
    sr = max(s["rescue_frac"] for s in single_stats)
    cr, cg = pair_stats["rescue_frac"], pair_stats["regress_frac"]
    if cg > tau:
        return False, f"combo regress={cg:.4f}>tau={tau} (否决)"
    if cr > sr:
        return True, f"combo rescue={cr:.4f}>best_single={sr:.4f} 且 regress={cg:.4f}<=tau (接受)"
    return False, f"combo rescue={cr:.4f}<=best_single={sr:.4f} (组合无增益, 保留单候选)"


def combo_stats(per_item_a, per_item_b, mode="or"):
    """合成两候选的组合救回 / 组合回归 (对 S0-fail 题算救回, 对 S0-pass 题算回归)。

    mode="or"  (默认, 任意候选当 stage1): pass = 任一 pass; 回归题 = 任一回归才判 fail。
      实证 (val 337): OR 最优 — 救回 46-57/130, 回归仅 8-18/207。
    mode="and" (两候选都采纳才 pass): 极保守, 救回跌到 11-21, 回归暴涨 47-55 → 不推荐。
    注意: 原 intersect/union 两参数是错配, 已废弃 → 统一为 pass 级 or/and, 救回归自洽。
    """
    by_a = {str(r.get("id")): r for r in per_item_a}
    n_s0fail = n_s0pass = rescued = regressed = 0
    for r in per_item_b:
        i = str(r.get("id"))
        if i not in by_a:
            continue
        a = by_a[i]
        spa, cpa = _pass_of(a.get("s0_pass_rate")), _pass_of(a.get("cand_pass_rate"))
        spb, cpb = _pass_of(r.get("s0_pass_rate")), _pass_of(r.get("cand_pass_rate"))
        if None in (spa, spb, cpa, cpb) or spa != spb:
            continue
        combo_pass = max(cpa, cpb) if mode == "or" else min(cpa, cpb)
        if spa == 0:
            n_s0fail += 1
            if combo_pass == 1:
                rescued += 1
        else:
            n_s0pass += 1
            if combo_pass == 0:
                regressed += 1
    return {
        "n_s0fail": n_s0fail, "n_s0pass": n_s0pass,
        "rescued": rescued, "regressed": regressed,
        "rescue_frac": rescued / n_s0fail if n_s0fail else 0.0,
        "regress_frac": regressed / n_s0pass if n_s0pass else 0.0,
    }


# ─────────────────────── 离线 mock / 门槛验证 ───────────────────────
if __name__ == "__main__":
    import json
    import sys
    import os

    def _load(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    # 模式 1: 对 valc2_soft.json 4 个真实候选, 用 A_resguard 重判 (与 A_net/soft/routed 对照)
    vc = sys.argv[1] if len(sys.argv) > 1 else \
        "outputs/rq3/_gate_study/glm_arms/valc2_soft.json"
    if os.path.exists(vc):
        data = _load(vc)
        print(f"=== A_resguard 离线重判: {os.path.basename(vc)} ({len(data)} 候选) ===")
        print(f"{'cand':20s} {'hard_net':>8s} {'soft_d':>8s} {'rescue_f':>9s} "
              f"{'regress_f':>9s} {'A_net':>6s} {'A_resguard(tau=0)':>18s}")
        for cand, v in data.items():
            pi = v.get("per_item", [])
            st = compute_resguard_stats(pi)
            hard_net = v.get("net", 0)
            a_net = "ACC" if hard_net > 0 else "REJ"
            # A_resguard: 单候选无 best 参照, 以 0 为基线 (rescue_frac>0 且 regress<=tau)
            acc, _, reason = resguard_decision(pi, best_rescue_frac=0.0, tau=0.0)
            print(f"{cand[:18]:20s} {hard_net:>+8d} {st['mean_soft_delta']:>+8.3f} "
                  f"{st['rescue_frac']:>9.4f} {st['regress_frac']:>9.4f} {a_net:>6s} "
                  f"{'ACC' if acc else 'REJ':>18s}  rescue={st['rescued']}/{st['n_s0fail']} "
                  f"reg={st['regressed']}/{st['n_s0pass']}")
        print("\n(对照: 若某候选 hard_net=0 但 rescue_frac>0 且 regress<=0 → A_net 拒 而 A_resguard 收;)")
        print("(若 regress_frac>0 被 tau=0 否决 → A_resguard 比 routed(回归盲)更严)")

        # 模式 2: 两候选组合 (OR 采纳, 任一 pass 即 pass) 的代理裁决 (0 API)
        import itertools
        names = list(data)
        print("\n=== A_resguard 组合代理裁决 (mode=or, 自洽 eval; ⚠️部署需 2x API) ===")
        for t in (0.10, 0.13, 0.15):
            print(f"  tau={t}:")
            for a, b in itertools.combinations(names, 2):
                cs = combo_stats(data[a]["per_item"], data[b]["per_item"], mode="or")
                ss = [compute_resguard_stats(data[a]["per_item"]),
                      compute_resguard_stats(data[b]["per_item"])]
                acc, reason = resguard_proxy_decision(ss, cs, tau=t)
                tag = "ACC" if acc else "REJ"
                print(f"    {a[:6]}~{b[:6]} rescue_f={cs['rescue_frac']:.3f} "
                      f"reg_f={cs['regress_frac']:.3f} net={cs['rescued']-cs['regressed']:+d} -> {tag}")


#!/usr/bin/env python3
"""Task 4: Train/Val 协同改进研究 — 跨候选救回一致性 (0 API, 仅 val)。

边界: 只用 valc2_soft.json (394 纯 val 题, 与 test 重叠 0), 不触碰任何 test。

三种改进机制的离线定量评估 (全部在 val 上算, 不调 test):
  M1 (选择): 一致性加权救回救门控 — 把"救回题是否被 ≥K 个候选共同救回"作为真实救回
     的证据强度, 替代对单候选所有救回一视同仁 (现有 routed/soft 的盲点: 单救=噪声)。
  M2 (经验积累): 救回一致性蒸馏 — 用"救回持久性 (被几个候选复现)"给经验加权,
     区分 'robust 救回' vs '偶发救回'。定量代理: 真实救回率 = 一致救回题 / 原始救回题。
  M3 (候选生成): 救回互补性 — 单候选独特救回贡献仅 3-5 题/共 33 题 union, 说明
     当前候选高度冗余、互补性弱。附: 每候选自身救回 vs 独特贡献比值。

输出: rescue 分散度、一致性过滤后救回率、互补性表、每条对下游的含义。
纯离线, 假阳风险: 一致性过滤会**减少**救回数 (更保守), 但不改变 S0-pass 回归; 需附 tau 约束。
"""
import json
import itertools
from collections import Counter

VAL = "outputs/rq3/_gate_study/glm_arms/valc2_soft.json"


def _valid(r):
    sp, cp = r.get("s0_pass_rate"), r.get("cand_pass_rate")
    return (isinstance(sp, (int, float)) and sp >= 0
            and isinstance(cp, (int, float)) and cp >= 0)


def main(path=VAL):
    d = json.load(open(path, encoding="utf-8"))
    cands = list(d)
    # per-item: {id: {cand: row}} 仅保留四候选都有效的题
    valid = {}
    for c in cands:
        for r in d[c]["per_item"]:
            if _valid(r):
                valid.setdefault(str(r["id"]), {})[c] = r
    common = [i for i in valid if all(c in valid[i] for c in cands)]
    s0fail = [i for i in common if valid[i][cands[0]]["s0_pass_rate"] == 0]
    s0pass = [i for i in common if valid[i][cands[0]]["s0_pass_rate"] >= 1]

    def rescued(i, c):
        return valid[i][c]["cand_pass_rate"] >= 1

    def regressed(i, c):
        return valid[i][c]["cand_pass_rate"] < 1

    print(f"=== val 协同研究: {len(cands)} 候选, common={len(common)} "
          f"(S0-fail={len(s0fail)}, S0-pass={len(s0pass)}) ===\n")

    # ---------- rescue / regress 分散度 ----------
    rescue_votes = Counter()
    for i in s0fail:
        rescue_votes[i] = sum(1 for c in cands if rescued(i, c))
    reg_votes = Counter()
    for i in s0pass:
        reg_votes[i] = sum(1 for c in cands if regressed(i, c))
    rd = Counter(rescue_votes.values())
    gd = Counter(reg_votes.values())
    print("[救回分散度] S0-fail 题被几个候选救回:")
    for k in sorted(rd):
        print(f"   {k} 个候选救: {rd[k]} 题")
    print("[回归分散度] S0-pass 题被几个候选回归:")
    for k in sorted(gd):
        print(f"   {k} 个候选回归: {gd[k]} 题")
    print()

    # ---------- M1: 一致性加权救回 (K=2, 3) ----------
    print("[M1 选择] 一致性过滤后各候选救回 (K=共同救回票数阈值):")
    print(f"   {'cand':10s} {'原始救回':>8s} {'K>=2':>6s} {'K>=3':>6s} {'退化率':>7s}")
    for c in cands:
        raw = sum(1 for i in s0fail if rescued(i, c))
        k2 = sum(1 for i in s0fail if rescued(i, c) and rescue_votes[i] >= 2)
        k3 = sum(1 for i in s0fail if rescued(i, c) and rescue_votes[i] >= 3)
        print(f"   {c[:8]:10s} {raw:>8d} {k2:>6d} {k3:>6d} "
              f"{(raw - k2) / raw if raw else 0:>7.1%}")
    print("   → 单救(票=1)约占 {:.0%}, 是噪声主体; K>=2 过滤只保留可复现的稳健救回。\n".format(
        sum(1 for i in s0fail if rescue_votes[i] == 1 and any(rescued(i, c) for c in cands))
        / max(1, sum(1 for i in s0fail if rescue_votes[i] >= 1))))

    # ---------- M2: 一致性作为经验权重 (救回持久性) ----------
    # 代理: 一个候选救回集合中, 有多少是"跨候选一致"的 (它的经验更可信)
    print("[M2 经验积累] 救回持久性 — 每候选救回中一致(票>=2)占比 = 可蒸馏的稳健经验比例:")
    for c in cands:
        rset = [i for i in s0fail if rescued(i, c)]
        robust = [i for i in rset if rescue_votes[i] >= 2]
        print(f"   {c[:8]}: 救回 {len(rset)}, 其中跨候选稳健 {len(robust)} "
              f"({len(robust)/len(rset) if rset else 0:.0%})")
    print("   → 一致救回 = 同一失败模式被多路 prompt 改写都修好 → 该经验锚点真实"
          " (对应 v2 蒸馏模板 Anchor 字段: 用跨候选复现作证据强度)。\n")

    # ---------- M3: 候选互补性 (leave-one-out 独特贡献) ----------
    print("[M3 候选生成] 独特救回贡献 (去掉该候选, union 救回损失):")
    union_all = len({i for i in s0fail if any(rescued(i, c) for c in cands)})
    for c in cands:
        others = [o for o in cands if o != c]
        union_wo = len({i for i in s0fail if any(rescued(i, o) for o in others)})
        own = sum(1 for i in s0fail if rescued(i, c))
        print(f"   {c[:8]}: 独特贡献={union_all - union_wo}, 自身救回={own}, "
              f"独特性={ (union_all - union_wo)/own if own else 0:.0%}")
    print(f"   → union={union_all}; 单候选独特贡献 3-5 题 = 高度冗余, 候选生成缺乏多样性。"
          " 改进: 给 rewriter 显式 prompt '与前序候选在失败模式上互补 (覆盖不同 edge case)'。\n")

    # ---------- 最优两候选组合 (覆盖 - 回归, 简化) ----------
    print("[M3 补充] 两两组合的 (union 救回, 共回归替代): 看是否 1+1>1:")
    for a, b in itertools.combinations(cands, 2):
        ra = {i for i in s0fail if rescued(i, a)}
        rb = {i for i in s0fail if rescued(i, b)}
        ga = {i for i in s0pass if regressed(i, a)}
        gb = {i for i in s0pass if regressed(i, b)}
        # 组合回归取交 (两者都回归才回归) — 即取更安全
        g_int = len(ga & gb)
        print(f"   {a[:6]}~{b[:6]}: union救回={len(ra|rb)} "
              f"(重叠={len(ra&rb)}), 共回归(交)={g_int} vs 单 {len(ga)}/{len(gb)}")
    print("   → 两候选交回归 <- 单候选回归 (口径折衷), union 救回 > 单候选。\n")

    print("=== 结论文本见 memory/ 同步记录 ===")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else VAL)

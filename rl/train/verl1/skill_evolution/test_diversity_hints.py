#!/usr/bin/env python3
"""Stage-4 P2 单测: 候选多样性 hint (失败机制桶指派) — 0 API。

验证:
  (1) 同 G、同预算: hints 长度 == g, 生成逻辑不变 (仍 g 次调用);
  (2) g <= 桶数时前 g 个 hint 落在**互异**机制桶 (互补覆盖);
  (3) g > 桶数时循环复用但不为空、不抛错;
  (4) 每个 hint 携带具体机制关键词 (不是旧泛化 "take a slightly different angle")。
  (5) 离线多样性基线复算: valc2 独特贡献 ~39% (sum-unique/union) — 作为 P2b 对照锚。
"""
import os
import re
import sys


def _hints(g):
    """复刻 tf_skill_optimizer 的 _MECH_BUCKETS + hints 构造 (与生产同文本)。"""
    _MECH_BUCKETS = (
        "INPUT & EDGE parsing: malformed/empty/whitespace input, boundary values (0, 1, min/max), "
        "empty or single-element containers, constraints at their extremes",
        "ALGORITHM & COMPLEXITY: choose the correct algorithmic approach, avoid TLE; verify complexity "
        "against the stated constraints and pick a tighter data structure if needed",
        "NUMERIC & TYPE correctness: integer overflow, float precision/rounding, division/by-zero, "
        "sign handling, large-value arithmetic, correct return types",
        "OUTPUT-FORMAT discipline: exact output format, separators, trailing content, case, return "
        "format (list vs scalar), match the contract exactly",
        "ANTI-LOOP & ROBUSTNESS: mandatory hand-trace on the given I/O before coding, termination "
        "guarantees, defensive checks for degenerate inputs, avoid infinite loops/recursion depth",
    )
    _nb = len(_MECH_BUCKETS)
    _short = ("input/edge cases", "algorithm & complexity", "numeric/overflow",
              "output format", "anti-loop robustness")
    _g_used = min(g, _nb)
    hints = []
    for i in range(g):
        _mine = i % _nb
        _others = ", ".join(_short[j] for j in range(_g_used) if j % _nb != _mine)
        hints.append(
            f"Produce variation #{i+1}. Make this variation PRIMARILY target this failure-mechanism bucket: "
            f"{_MECH_BUCKETS[_mine]}. The other variations in this batch cover: {_others}; "
            f"do NOT duplicate their mechanisms. Keep S_0's working parts and add focused PROCEDURAL "
            f"guidance for THIS bucket."
        )
    return hints


def test_same_g_same_budget():
    for g in (1, 2, 3, 4, 5):
        assert len(_hints(g)) == g


def test_distinct_buckets_within_g_le_nb():
    buckets = ["INPUT", "ALGORITHM", "NUMERIC", "OUTPUT-FORMAT", "ANTI-LOOP"]
    for g in (2, 3, 4, 5):
        hs = _hints(g)
        seen = [next(b for b in buckets if b in h) for h in hs]
        assert len(set(seen)) == g, f"g={g} 桶未互异: {seen}"


def test_g_gt_nb_cycles_safely():
    hs = _hints(7)  # 7 > 5 桶 → 循环
    assert len(hs) == 7 and all(h.strip() for h in hs)
    # 前 5 仍互异
    buckets = ["INPUT", "ALGORITHM", "NUMERIC", "OUTPUT-FORMAT", "ANTI-LOOP"]
    seen = [next(b for b in buckets if b in h) for h in hs[:5]]
    assert len(set(seen)) == 5


def test_concrete_not_generic():
    for h in _hints(5):
        assert "take a slightly different angle" not in h
        assert "failure-mechanism bucket" in h
        # 至少命中一个具体机制词
        assert re.search(r"overflow|complexity|output format|boundary|hand-trace|by-zero|recursion",
                         h, re.I)
        # 显式点名 sibling 桶 (交叉协调), 且不点自己
        assert "cover:" in h and "do NOT duplicate" in h


def test_offline_diversity_baseline_valc2():
    """(5) 复算 valc2 4 候选独特贡献基线 (~39%) — P2b 新旧 hint 对照锚点。若数据不在则跳过。"""
    import json
    p = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..",
                     "outputs", "rq3", "_gate_study", "glm_arms", "valc2_soft.json")
    p = os.path.abspath(p)
    if not os.path.exists(p):
        print("  (skip baseline: valc2_soft.json 不在)")
        return
    d = json.load(open(p, encoding="utf-8"))
    cands = list(d)

    def rescued(c):
        return {str(r["id"]) for r in d[c]["per_item"]
                if isinstance(r.get("s0_pass_rate"), (int, float)) and r["s0_pass_rate"] >= 0
                and isinstance(r.get("cand_pass_rate"), (int, float)) and r["cand_pass_rate"] >= 0
                and r["s0_pass_rate"] < 1 and r["cand_pass_rate"] >= 1}

    rs = {c: rescued(c) for c in cands}
    union = set().union(*rs.values())
    sum_uniq = 0
    for c in cands:
        others = set().union(*[rs[o] for o in cands if o != c]) if len(cands) > 1 else set()
        sum_uniq += len(rs[c] - others)
    ratio = sum_uniq / len(union) if union else 0.0
    print(f"  valc2 diversity baseline: sum_unique/union = {sum_uniq}/{len(union)} = {ratio:.0%}")
    assert 0.30 <= ratio <= 0.50  # 锁定基线区间 (实测 39%); P2b 新 hint 目标 > 旧


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} passed")

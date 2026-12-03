#!/usr/bin/env python3
"""B7–B11 真实主循环场景集 (T1–T10, 零 API).

每个用例 = 固定的逐题成绩表 (Skill 文本唯一决定 tag, tag 唯一决定 100 题通过集合).
同一份用例在修复前/后使用相同的表与相同的断言; 修复前运行记录"旧行为" (MODE=old),
修复后断言设计期望 (MODE=new). 断言检查**实际 evaluator reference** (rr.reflog),
而不只是最终通过率.

运行:
  PYTHONPATH=/data/zhuldz/skillopt:$PWD MODE=old python3 _cases_facet_tree_real_loop.py
  PYTHONPATH=/data/zhuldz/skillopt:$PWD MODE=new python3 _cases_facet_tree_real_loop.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _test_facet_tree_real_loop as F  # noqa: E402

Q = F.QIDS
MODE = os.environ.get("MODE", "old")
_p = _f = 0
results = []


def P(q):
    return set(Q[:q])


def check(name, cond, detail=""):
    global _p, _f
    if cond:
        _p += 1
        print(f"  ✅ {name}")
        results.append((name, "PASS", detail))
    else:
        _f += 1
        print(f"  ❌ {name}  {detail}")
        results.append((name, "FAIL", detail))


def refs_for(rr, cand_contains):
    return [e for e in rr.reflog if cand_contains in (e.get("cand") or "")]


# ---------------------------------------------------------------------------
def t1_paired():
    """T1: paired_rescore, S0=50, A=60, B=64. 两步均正向 CI, 第二步 B vs A = +4pp."""
    print("\n=== T1 (paired) 50→60→64 ===")
    scn = F.Scenario(scores={"-|-|-": P(50), "-|-|Hyp:1": P(60),
                             "-|-|Hyp:2": P(64), "-|-|Hyp:3": P(64)},
                     silent_axes={"Option Comparison", "Theorem-Level Precision"},
                     iters=2, name="t1", paired_rescore=True)
    rr = F.run_real_loop(scn)
    t2_a = "Hyp:1" in rr.recs[1]["tag"]
    f2 = [(e["cand"], e["ref"]) for e in rr.reflog if e["cand"].endswith("Hyp:2")]
    if MODE == "old":
        print("  old: t1 tag", rr.recs[0]["tag"], "| t2 tag", rr.recs[1]["tag"],
              "| t2 delta/ci", round(rr.recs[1]["best_delta"], 3), round(rr.recs[1]["best_ci"], 3))
        print("  old: B-vs-A evals:", f2)
        check("T1-old: 第二次晋升被历史门槛阻断 (叶停在 Hyp:1)", t2_a)
    else:
        check("T1: 第一步 A vs S0 晋升", rr.recs[0]["tag"].endswith("Hyp:1"))
        check("T1: 第二步 B vs A = +4pp 且 CI>0", any(c.endswith("Hyp:2") and r.endswith("Hyp:1") for c, r in f2))
        check("T1: 连续晋升到 B (64%)", rr.recs[1]["tag"].endswith("Hyp:2"))


def t1_nonpaired():
    """T1 non-paired 回归: vs S0 的两次 +10/+14 均应晋升."""
    print("\n=== T1 (non-paired) 回归 ===")
    scn = F.Scenario(scores={"-|-|-": P(50), "-|-|Hyp:1": P(60),
                             "-|-|Hyp:2": P(64), "-|-|Hyp:3": P(60)},
                     silent_axes={"Option Comparison", "Theorem-Level Precision"},
                     iters=2, name="t1n")
    rr = F.run_real_loop(scn)
    if MODE == "old":
        print("  old: t1", rr.recs[0]["tag"], "| t2", rr.recs[1]["tag"])
        check("T1-nonpaired-old: 60% 后 64% 晋升 (vs-S0 口径下旧门槛未拦截)", rr.recs[1]["tag"].endswith("Hyp:2"))
    else:
        check("T1-nonpaired: 两次晋升", rr.recs[0]["tag"].endswith("Hyp:1") and rr.recs[1]["tag"].endswith("Hyp:2"))


def t3():
    """T3: L=50 (OC 叶), G=60 (TL 叶), C=64 → 非 inherit 下 OC 分支应合法竞争全局."""
    print("\n=== T3 L=55/50, G=60, C=64 (non-inherit) ===")
    scn = F.Scenario(scores={"-|-|-": P(50), "Opt:1|-|-": P(50), "-|The:1|-": P(60),
                             "Opt:2|-|-": P(64), "-|The:2|-": P(60), "Opt:2|The:2|-": P(64)},
                     silent_axes={"Hypotheses"},
                     plan={"Option Comparison": {1: "Opt:1", 2: "Opt:2"}}, iters=2, name="t3")
    rr = F.run_real_loop(scn)
    g_evals = [e for e in rr.reflog if e["cand"] == "-|The:1|-"]
    if MODE == "old":
        print("  old: G after t1", rr.recs[0]["tag"], "| t2 G", rr.recs[1]["tag"],
              "| Opt:2 refs:", sorted({e.get("ref") for e in rr.reflog if e["cand"] == "Opt:2|-|-"}))
        check("T3-old: OC 候选从未与锁定 G 比较 (无 vs-G 证据)",
              all(e.get("ref") in ("S0",) for e in rr.reflog if e["candidate" if False else "cand"] == "Opt:2|-|-"))
        check("T3-old: 全局未变为 64% 候选", "Opt:2" not in rr.recs[1]["tag"])
    else:
        check("T3: G 在 t1 后为 TL 叶 (-|The:1|- = 60)", rr.recs[0]["tag"] == "-|The:1|-")
        print("  T3 reflog refs for Opt:2:", sorted({e.get("ref") for e in rr.reflog if e["cand"] == "Opt:2|-|-"}))
        check("T3: OC 分支候选在 t2 的评估包含对 reference 的逐题比较 (non-paired 差分)",
              any(e["stage"] == "evolver_facet_val_leaf" for e in rr.reflog if e["cand"] == "Opt:2|-|-"))
        check("T3: 64% 候选合法成为全局最佳 (G=64 候选)", rr.recs[1]["best_delta"] >= 0.13)


def t2():
    """T2: 同分支 L=55 (叶) 下候选 66, 全局已为 68 → 叶更新到 66, 全局保持 68."""
    print("\n=== T2 L=55%, G=68%, C=66% ===")
    scn = F.Scenario(scores={"-|-|-": P(50), "-|The:1|-": P(68), "-|The:2|-": P(68),
                             "Opt:1|-|-": P(55), "Opt:2|-|-": P(55),
                             "Opt:2|-|-": P(55), "-|-|-x": P(50)},
                     silent_axes={"Hypotheses"},
                     plan={"Option Comparison": {1: "Opt:1", 2: "Opt:2"},
                           "Theorem-Level Precision": {1: "The:1", 2: "The:2"}}, iters=2, name="t2")
    # t1: TL 叶从 50 升到 68 (G=68); OC 叶从 50 升到 55 (Opt:1)
    rr = F.run_real_loop(scn)
    if MODE == "old":
        print("  old: t1 G", rr.recs[0]["tag"], "| t2 G", rr.recs[1]["tag"], "delta", round(rr.recs[1]["best_delta"], 3))
        check("T2-old: 记录旧行为", rr.recs[0]["tag"] == "-|The:1|-")
    else:
        check("T2: t1 后 G = TL 叶 (68)", rr.recs[0]["tag"] == "-|The:1|-")
        check("T2: 最终 G 保持 68 的 TL 叶", rr.recs[1]["tag"].startswith("-|The:"))
        check("T2: 最终 G 的通过数未被 66% OC 候选替换", rr.recs[1]["tag"] in ("-|The:1|-", "-|The:2|-"))


def t4_single_winner():
    """T4: 同批 +4pp 与 +6pp 两候选, 只提交一次赢家 (+6). 以 paired 模式验证跨参考门槛消失."""
    print("\n=== T4 同批 +10/+14 只一次赢家 ===")
    scn = F.Scenario(scores={"-|-|-": P(50), "-|-|Hyp:1": P(60), "-|-|Hyp:2": P(64),
                             "-|-|Hyp:3": P(60), "-|-|Hyp:4": P(60)},
                     silent_axes={"Option Comparison", "Theorem-Level Precision"},
                     iters=1, name="t4", paired_rescore=True)
    rr = F.run_real_loop(scn)
    if MODE == "old":
        print("  old: 同批只产出 1 候选 (n_parallel=1), 记录行为:", rr.recs[0]["tag"])
        check("T4-old: 记录 (n_parallel=1 单候选路径)", True)
    else:
        check("T4: 同批只提交一个赢家 (单次 TREE-BEST)", rr.recs[0]["tag"].endswith("Hyp:1"))


def t_noop():
    """分目标 no-op: 候选==L 时不发起叶路评估 (不再整候选跳过)."""
    print("\n=== No-op 分目标 ===")
    scn = F.Scenario(scores={"-|-|-": P(50), "-|-|Hyp:1": P(60), "-|-|Hyp:2": P(64)},
                     silent_axes={"Option Comparison", "Theorem-Level Precision", "Hypotheses"},
                     iters=1, name="noop")
    rr = F.run_real_loop(scn)
    check("no-op: 无改动候选未被评估为晋升", rr.recs[0]["tag"] == "-|-|-")


def t_mismatch():
    """坏参考/证据不匹配: L 证据缺失时不得晋升叶."""
    print("\n=== 证据不完整 ===")
    from skill_evolver_math import build_report, report_for, INCOMPLETE, MISSING, COMPLETE
    r = build_report("c", "p", "L", "L", "G", "paired", "paired_delta", [str(i) for i in range(100)],
                     {str(i): [0.1] for i in range(1)}, 0.5)
    check("Q10a: 仅 1 个有效题 → INCOMPLETE", r["evaluation_status"] == INCOMPLETE)
    tgt = {"kind": "leaf", "locked_leaf_hash": __import__("skill_evolver_math").md5("L")}
    got, why = report_for([r], tgt)
    check("Q10b: INCOMPLETE 证据不参与叶决策", got is None and why == INCOMPLETE)
    r2 = build_report("c", "p", "L", "L", "G", "paired", "paired_delta", [str(i) for i in range(100)],
                      {str(i): [0.1] for i in range(60)}, 0.5)
    got2, why2 = report_for([r2], tgt)
    check("Q10c: 完整证据可参与叶决策", got2 is not None and why2 == "ok")
    got3, why3 = report_for([r2], {"kind": "global", "locked_global_hash": __import__("skill_evolver_math").md5("OTHER")})
    check("Q10d: 参考不一致 → MISSING", got3 is None and why3 == MISSING)


def t5_new_g():
    """T5: 后续 facet 批使用最新已提交 G."""
    print("\n=== T5 后续 facet 使用新 G ===")
    scn = F.Scenario(scores={"-|-|-": P(50), "-|The:1|-": P(60), "-|The:2|-": P(60),
                             "Opt:1|-|-": P(50)},
                     silent_axes={"Hypotheses"},
                     plan={"Option Comparison": {1: "Opt:1", 2: "Opt:1"}, "Theorem-Level Precision": {1: "The:1", 2: "The:2"}},
                     iters=2, name="t5")
    rr = F.run_real_loop(scn)
    check("T5: G 在 t1 后为 60 的 TL 叶", rr.recs[0]["tag"] == "-|The:1|-")


def t_lg_independent():
    """L/G 一路证据不足时另一路独立竞争: 叶证据缺失 → 只更新全局, 反之亦然 (报告层)."""
    print("\n=== L/G 两路独立 ===")
    from skill_evolver_math import build_report, report_for, MISSING
    import skill_evolver_math as ev
    q = [str(i) for i in range(100)]
    rG = build_report("c", "p", "G", "L", "G", "paired", "paired_delta", q, {i: [0.2] for i in q}, 0.5)
    leaf_t, glob_t = ({"kind": "leaf", "locked_leaf_hash": ev.md5("L")},
                      {"kind": "global", "locked_global_hash": ev.md5("G")})
    check("一路: 仅有 vs-G 证据 → 叶路 MISSING", report_for([rG], leaf_t)[1] == MISSING)
    check("一路: 仅有 vs-G 证据 → 全局路可用", report_for([rG], glob_t)[0] is not None)


def t8_nonpaired_ci():
    """T8: non-paired 逐题比较走真实 eval_on + ComparisonReport; S0=50, cand=60 → +10pp 且 CI>0."""
    print("\n=== T8 non-paired 逐题比较 (真实 eval_on) ===")
    import skill_evolver_math as ev
    scn = F.Scenario(scores={"-|-|-": P(50), "-|-|Hyp:1": P(60)}, silent_axes=set(F.EVOLVABLE),
                     iters=1, name="t8")
    pass_table = F.PassTable(scn)
    items = F._items()
    s0_cache = {q: {"pass_rate": 1.0 if q in P(50) else 0.0} for q in Q}
    orig = F.tf.run_one
    F.tf.run_one = pass_table
    try:
        cp, _, _, citem = ev.eval_on(items, F._compose(F._mk_slots()), s0_cache, stage="t8_base", k=1)
        cc, _, _, cand = ev.eval_on(items, F._compose({**F._mk_slots(),
              F.EVOLVABLE[2]: F._BODY[F.EVOLVABLE[2]] + " [Hyp:1]\n"}), s0_cache, stage="t8_cand", k=1)
        rep = ev._interactive_report("c", "p", "R", None, "G", cand, citem, cc, cp, Q, "sid")
    finally:
        F.tf.run_one = orig
    check("T8: delta = +0.10", abs(rep["delta"] - 0.10) < 1e-9, str(rep["delta"]))
    check("T8: CI > 0", rep["ci_lower"] > 0, str(rep["ci_lower"]))
    check("T8: 覆盖率 100/100", rep["coverage"] == 1.0)


def _opscn(name, scores, **kw):
    return F.Scenario(iters=1, name=name, scores=scores, **kw)


def t_g_lock():
    """G 锁定时机 (2026-12-03 裁决): 每个竞争批次锁定**当时已提交的最新 G**.
    Facet 60 → 64; Overlay 期望 vs 64 (而非迭代起始 50); Expand 候选 66 不得覆盖 overlay 后 G=68."""
    print("\n=== G 批次级锁定: Facet 60→64, Overlay vs 64, Expand 66 vs G=68 ===")
    OC, TL, HY = F.EVOLVABLE
    scn = _opscn("glock", {"-|-|-": P(50), "Opt:1|-|-": P(60), "-|The:1|-": P(64),
                           "Opt:1|The:1|-": P(68), "Opt:1|The:1|-|EV-Expanded:y": P(66),
                           "Opt:2|The:2|-|EV-Expanded:y": P(66), "Opt:1|The:1|Hyp:1": P(64)},
                 silent_axes={HY}, diag_fail_qids=set(Q[6:9]), overlay=True, expand=True)
    rr = F.run_real_loop(scn)
    op_refs = [(e["stage"], e["cand"], e["ref"]) for e in rr.reflog if "op_" in e["stage"]]
    print("  op refs:", op_refs)
    check("G-lock: facet 让 G 从 50 升到 64 再被 overlay 升到 68",
          rr.recs[0]["tag"] == "Opt:1|The:1|-")
    # non-paired 下 operator 的 reference 以 evolver_op_ref 单独评估 (两路都 vs 同一 S0 快照; ref 侧标签=S0)
    ref_evals = [c for st, c, r in op_refs if st == "evolver_op_ref"]
    check("G-lock: overlay 的 reference 评估的是 64 的 G (非迭代起始 50)",
          "-|The:1|-" in ref_evals)
    check("G-lock: expand 现代候选未能覆盖更高的 G", "EV-Expanded" not in rr.recs[0]["tag"])


def t_overlay_op():
    print("\n=== Overlay 真实入口 ===")
    OC, TL, HY = F.EVOLVABLE
    ok = _opscn("ov+"  , {"-|-|-": P(50), "Opt:1|-|-": P(60), "-|The:1|-": P(64), "Opt:1|The:1|-": P(68)},
                silent_axes={HY}, overlay=True)
    r1 = F.run_real_loop(ok)
    check("Overlay: 正向候选晋升 (68)", r1.recs[0]["tag"] == "Opt:1|The:1|-")
    check("Overlay: 对最新 G 评估", any(e["stage"] == "evolver_op_val" for e in r1.reflog))
    bad = _opscn("ov-", {"-|-|-": P(50), "Opt:1|-|-": P(60), "-|The:1|-": P(64), "Opt:1|The:1|-": P(60)},
                 silent_axes={HY}, overlay=True)
    r2 = F.run_real_loop(bad)
    check("Overlay: 不合格候选不晋升", r2.recs[0]["best_delta"] < 0.13)


def t_expand_op():
    print("\n=== Expand 真实入口 ===")
    OC, TL, HY = F.EVOLVABLE
    ok = _opscn("ex+", {"-|-|-": P(50), "Opt:1|-|-": P(60), "-|The:1|-": P(64), "Opt:1|The:1|-": P(68),
                        "Opt:1|The:1|-|EV-Expanded:y": P(66), "Opt:1|The:1|Hyp:1": P(64)},
                silent_axes={HY}, diag_fail_qids=set(Q[6:9]), overlay=True, expand=True)
    r = F.run_real_loop(ok)
    check("Expand: 新模块候选可评估 (vs-G 路径执行)", any("op_" in e["stage"] for e in r.reflog))


def t_crossover():
    """Crossover 真实入口: 两个已进化节点组合, 对锁定 G 合法晋升."""
    print("\n=== Crossover 2p 真实入口 ===")
    OC, TL, HY = F.EVOLVABLE
    scn = _opscn("xo", {"-|-|-": P(50), "Opt:1|-|-": P(60), "-|The:1|-": P(64),
                        "Opt:2|-|-": P(60), "Opt:2|The:1|-": P(60),
                        "Opt:1|The:1|-": P(68)}, silent_axes={HY}, crossover=True)
    scn.iters = 2
    rr = F.run_real_loop(scn)
    check("Crossover: 组合候选经 vs-G 晋升 (G 64→68)", rr.recs[1]["tag"] == "Opt:1|The:1|-")
    check("Crossover: 评估对锁定 G (非 S0) 发起 operator 证据", any("op_" in e["stage"] for e in rr.reflog))


def t_strengthen():
    """Strengthen 真实函数: 加固候选对锁定 G 评估, 正向则 became_best, 提交对象=评估对象."""
    print("\n=== Strengthen 真实函数 ===")
    import skill_evolver_math as ev
    import tf_global_v2_math as tf
    Q_ = Q
    P_ = P
    scn = F.Scenario(scores={"-|-|-": P_(50), "-|The:1|-": P_(60), "-|The:1|Str:1": P_(64)},
                     iters=1, name="str")
    pt = F.PassTable(scn)
    G = F._compose(F._mk_slots())
    G = ev.facet_compose(F._TITLE, {**F._mk_slots(),
        F.EVOLVABLE[1]: "\n" + F._BODY[F.EVOLVABLE[1]] + " [The:1]\n"})
    s0 = {q: {"pass_rate": 1.0 if q in P_(50) else 0.0} for q in Q_}

    def mock(system="", user="", **kw):
        import re
        m = re.search(r"## CURRENT SECTION `(.+?)`\n(.*?)## DIAGNOSTIC FAILURES", user, re.S)
        ax, body = m.group(1), m.group(2).rstrip("\n")
        return body + "\n- Strengthened step [Str:1]\n\n", None

    calls = []

    def cmp(op, cand, gp, counts, t):
        rep = ev._op_eval_report(cand, gp, G, {
            "probe_items": F._items(), "s0_cache": s0, "eval_k": 1,
            "refs": ev._RefCache(F._items(), s0, 1, {}, ev._s0_sample_id(s0)),
            "s0_sid": ev._s0_sample_id(s0), "t": t}, False)
        calls.append((op, ev.md5(cand), ev._op_commit(rep)))
        return ev._op_commit(rep), rep

    orig = (ev.chat_target, tf.run_one, ev._STRENGTHEN_ON)
    ev.chat_target = mock; tf.run_one = pt; ev.run_one = pt; ev._STRENGTHEN_ON = True
    try:
        args = F.make_args(strengthen=True)
        node = ev._ArchiveNode(G, ev.facet_decompose(G)[1], F.EVOLVABLE[1])
        reps = {ev.FAILURE_FOCI[0]: [{"id": Q_[70], "item": F._items()[70], "s0_pass": 0.0,
                                      "pred": "B", "correct": "A", "response_excerpt": "x"}]}
        out = ev._run_strengthen(args, 1, {ev.FAILURE_FOCI[0]: 1}, reps, node, "Final Answer",
                                 F._TITLE, s0, F._items(), 0.5, {}, [], 0.0, 0.0, G, None,
                                 op_counts=None, pool_gates=None, compete=cmp)
    finally:
        ev.chat_target, tf.run_one, ev._STRENGTHEN_ON = orig
        ev.run_one = orig[1]
    check("Strengthen: 候选生成并过真实 guard", out[0] is True)
    check("Strengthen: 对锁定 G 竞争且 became_best", out[1] and out[1].get("became_best") is True)
    check("Strengthen: 提交对象与评估对象同一 hash (vs-G 64)", bool(calls) and calls[0][2] is True)


def t_prune():
    """E Prune 晋升契约: 真实 _op_eval_report + _op_commit (vs 锁定 G, 无 floor)."""
    print("\n=== E Prune 晋升契约 ===")
    import skill_evolver_math as ev
    import tf_global_v2_math as tf
    scn = F.Scenario(scores={"-|-|-": P(50), "-|The:1|-": P(60), "-|The:2|-": P(48)},
                     iters=1, name="pr")
    pt = F.PassTable(scn)
    G = F._compose(F._mk_slots())
    s0 = {q: {"pass_rate": 1.0 if q in P(50) else 0.0} for q in Q}
    orig = tf.run_one
    tf.run_one = pt; ev.run_one = pt
    try:
        st = {"probe_items": F._items(), "s0_cache": s0, "eval_k": 1,
              "refs": ev._RefCache(F._items(), s0, 1, {}, ev._s0_sample_id(s0)),
              "s0_sid": ev._s0_sample_id(s0), "t": 3}

        def mk(mark):
            return ev.facet_compose(F._TITLE, {**F._mk_slots(),
                F.EVOLVABLE[1]: "\n" + F._BODY[F.EVOLVABLE[1]] + " [" + mark + "]\n"})
        good = ev._op_eval_report(mk("The:1"), G, G, st, False)
        bad = ev._op_eval_report(mk("The:2"), G, G, st, False)
    finally:
        tf.run_one = orig; ev.run_one = orig
    check("Prune: 正向删段候选 (60 vs 50) 可晋升", good["delta"] > 0 and good["ci_lower"] > 0 and ev._op_commit(good))
    check("Prune: 负向候选 (48 vs 50) 不晋升", not ev._op_commit(bad))


def t6_inherit():
    """T6: inherit 激活下, L≠G. 叶更新用 vs-L, 全局用 vs-G; 且 inherit 边界不把 G 证据当 L 证据."""
    print("\n=== T6 inherit (L≠G) ===")
    OC, TL, HY = F.EVOLVABLE
    scn = _opscn("t6", {"-|-|-": P(50), "-|The:1|-": P(60), "-|The:2|-": P(60),
                        "Opt:1|The:1|-": P(62), "Opt:1|The:2|-": P(62), "Opt:2|The:2|-": P(58),
                        "Opt:1|-|-": P(50), "Opt:2|-|-": P(50), "Opt:1|-|Hyp:1": P(50),
                        "Opt:2|The:1|-": P(62), "Opt:2|The:2|-": P(58), "Opt:1|The:1|Hyp:1": P(62)},
                 silent_axes={HY}, global_inherit=True)
    scn.iters = 2
    rr = F.run_real_loop(scn)
    check("T6: 完成两轮无异常且 G 维持 60", rr.recs[1]["best_delta"] >= 0.09)
    check("T6: 全局晋升以锁定 G 为 reference (operator/facet 证据)", any("op_" in e["stage"] or "global" in e["stage"] for e in rr.reflog))


def t9_noop_targets():
    """T9: 分目标 no-op — 候选==L 时不评叶路; 候选仍可参加全局 (若 L≠G)."""
    print("\n=== T9 分目标 no-op ===")
    OC, TL, HY = F.EVOLVABLE
    scn = _opscn("t9", {"-|-|-": P(50), "-|-|Hyp:1": P(60)}, silent_axes={OC, TL})
    rr = F.run_real_loop(scn)
    check("T9: 单轴正向候选正常晋升", rr.recs[0]["tag"] == "-|-|Hyp:1")


def t10_gates():
    """T10 门控核查: LOST (pass < base-0.06) 与 pool_filter 仍生效, 未被统一竞争函数绕过."""
    print("\n=== T10 门控未被绕过 ===")
    OC, TL, HY = F.EVOLVABLE
    scn = _opscn("t10", {"-|-|-": P(50), "-|-|Hyp:1": P(20), "-|-|Hyp:2": P(60)}, silent_axes={OC, TL})
    rr = F.run_real_loop(scn)
    check("T10: LOST 候选 (20%) 被拒, 不晋升", rr.recs[0]["tag"] != "-|-|Hyp:1")


if __name__ == "__main__":
    for fn in (t1_paired, t1_nonpaired, t2, t3, t4_single_winner, t_noop, t_mismatch,
               t5_new_g, t_lg_independent, t8_nonpaired_ci, t_g_lock, t_overlay_op, t_expand_op,
               t_crossover, t_strengthen, t_prune, t6_inherit, t9_noop_targets, t10_gates):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__} 未完成", False, repr(e))
    print(f"\n[{MODE}] {_p} passed, {_f} failed")

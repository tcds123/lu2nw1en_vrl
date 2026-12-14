#!/usr/bin/env python3
"""rescue_regression_guard 零 API mock 验证 (2026-12-14)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescue_regression_guard import eval_rescue_with_regression_guard


def make_items(n_fail, n_pass):
    items = [{"id": f"f{i}"} for i in range(n_fail)] + [{"id": f"p{i}"} for i in range(n_pass)]
    s0 = {f"f{i}": {"pass_rate": 0.0} for i in range(n_fail)}
    s0.update({f"p{i}": {"pass_rate": 1.0} for i in range(n_pass)})
    return items, s0


def test_no_regression():
    """候选在 fail 池全救回, pass 池零回归 → net_point=rescue, guard 正."""
    items, s0 = make_items(40, 60)
    def cand(it):
        return {"id": it["id"], "agent_ok": True, "pass_rate": 1.0}  # 全对
    r = eval_rescue_with_regression_guard(items, s0, cand, seed=0)
    assert r["rescue"] == 40, r
    assert r["regress_sampled"] == 0, r
    assert r["regression_hat"] == 0.0, r
    assert r["net_point"] == 40.0, r
    assert r["net_lower_guard"] > 0, r
    assert not r["regress_risk"], r
    print(f"V1 no_regression PASS: rescue={r['rescue']} net={r['net_point']} guard={r['net_lower_guard']}")


def test_real_regression():
    """候选略有回归: pass 池 20% 变 fail → regression_hat≈12, 护栏应捕获风险 (大幅回归)."""
    items, s0 = make_items(40, 100)
    def cand(it):
        sid = it["id"]
        if sid.startswith("f"):
            return {"id": sid, "agent_ok": True, "pass_rate": 1.0}  # fail 全救
        # pass 题: 20% 回归
        idx = int(sid[1:])
        return {"id": sid, "agent_ok": True, "pass_rate": 0.0 if idx % 5 == 0 else 1.0}
    r = eval_rescue_with_regression_guard(items, s0, cand, pass_sample_frac=1.0, seed=0)
    assert r["rescue"] == 40, r
    assert r["n_pass_sampled"] == 100, r  # frac=1.0 全采
    assert r["regress_sampled"] == 20, r  # 每 5 个回归 → 20
    assert abs(r["regression_hat"] - 20.0) < 0.5, r
    assert r["net_point"] == 20.0, r
    print(f"V2 real_regression PASS: rescue={r['rescue']} regress_hat={r['regression_hat']} net={r['net_point']} guard={r['net_lower_guard']} risk={r['regress_risk']}")


def test_sample_controls_cost():
    """抽样规模受 frac/min/max 控制: 大 pass 集不全跑, 节省调用."""
    items, s0 = make_items(40, 5000)
    calls = {"n": 0}
    def cand(it):
        calls["n"] += 1
        return {"id": it["id"], "agent_ok": True, "pass_rate": 1.0 if it["id"].startswith("f") else 1.0}
    r = eval_rescue_with_regression_guard(items, s0, cand, pass_sample_frac=0.3, pass_sample_max=200, seed=0)
    # 40 fail 全跑 + pass 采样 200 (max) → 240 calls (< 5040 的 A_net 全量)
    assert calls["n"] == 40 + 200, (calls["n"], r)
    assert r["n_pass_sampled"] == 200, r
    print(f"V3 sample_controls_cost PASS: total_calls={calls['n']} (A_net 全量=5040) pass_sampled={r['n_pass_sampled']}")


def test_guard_catches_blind_high_regression():
    """严重回归: pass 题半数坏 → rescue 被上界护栏抵消, regress_risk=True (不像 routed 盲)."""
    items, s0 = make_items(10, 100)
    def cand(it):
        sid = it["id"]
        if sid.startswith("f"):
            return {"id": sid, "agent_ok": True, "pass_rate": 1.0}
        idx = int(sid[1:])
        return {"id": sid, "agent_ok": True, "pass_rate": 0.0 if idx % 2 == 0 else 1.0}  # 50% 坏
    r = eval_rescue_with_regression_guard(items, s0, cand, pass_sample_frac=1.0, seed=0)
    assert r["rescue"] == 10, r
    assert r["regress_risk"], r  # rescue 10 < regression_upper (~50) → 风险
    assert r["net_point"] < 0, r
    print(f"V4 guard_catches_blind PASS: rescue={r['rescue']} regress_upper={r['regression_upper']} net={r['net_point']} risk={r['regress_risk']}")


def test_infra_excluded():
    """infra (agent_ok False / pass<0) 被排除, 不计 rescue 也不计 regression."""
    items, s0 = make_items(4, 4)
    def cand(it):
        sid = it["id"]
        if sid in ("f0", "p0"):
            return {"id": sid, "agent_ok": False, "pass_rate": -3.0}  # infra
        return {"id": sid, "agent_ok": True, "pass_rate": 1.0}
    r = eval_rescue_with_regression_guard(items, s0, cand, pass_sample_frac=1.0, seed=0)
    assert r["fail_infra"] == 1, r   # f0 infra
    assert r["rescue"] == 3, r        # f1,f2,f3 救回 (f0 excluded)
    assert r["pass_infra"] == 1, r    # p0 infra
    print(f"V5 infra_excluded PASS: fail_infra={r['fail_infra']} rescue={r['rescue']} pass_infra={r['pass_infra']}")


if __name__ == "__main__":
    test_no_regression()
    test_real_regression()
    test_sample_controls_cost()
    test_guard_catches_blind_high_regression()
    test_infra_excluded()
    print("\nALL rescue_regression_guard V1-V5 PASS")

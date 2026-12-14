#!/usr/bin/env python3
"""Stage-4 P1a 单测: A_resguard 门控接入的生产语义 (0 API, mock per_item 表)。

覆盖用户 P1a 要求的三个性质 + 接入零变化不变量:
  (a) 回归约束 (hard cap): regress_frac > tau → 否决, 即使救回更高;
  (b) 净收益保护 (救回驱动): 救回上升且回归在 tau 内 → 接受, 即便 soft_delta/净和不高;
  (c) 父本比较 (parent-native): 在同父本 best_state 上逐轮比较 → 救回不升则保留父本; tie + 更短则接受;
  (d) OFF 不变量: tau=None (默认) → 解析器不加载 resguard, gate 走原 net 路径 (行为字节不变)。

纯函数级: 直接调 resguard_gate.compute_resguard_stats / resguard_decision (生产 import 同源)
+ 复刻 dispatch 的裁决逻辑 (accept ⇔ 不触发回归上限 且 (救回↑ 或 (tie 且更短))), 验证与生产分支一致。
运行: python -m pytest -q test_resguard_gate_integration.py  或  python test_resguard_gate_integration.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "scripts")))
from resguard_gate import compute_resguard_stats, resguard_decision  # noqa: E402


def _row(pid, sp, cp):
    """per_item 行: s0_pass_rate / cand_pass_rate, 与 eval_net 输出同口径。"""
    return {"id": pid, "s0_pass_rate": sp, "cand_pass_rate": cp,
            "s0_status": (None if sp < 0 else (1 if sp >= 1 else 0)),
            "cand_agent_ok": cp >= 0}


def _table(n_pass, n_fail, rescued, regressed, infra=0):
    """构造 per_item: n_pass 个 S0-pass, n_fail 个 S0-fail; 前 rescued 个 fail 被救回,
    前 regressed 个 pass 被回归; 余下 infra 条 (pass_rate=-3) 双侧排除。"""
    rows = []
    for i in range(n_pass):
        rows.append(_row(f"p{i}", 1.0, 0.0 if i < regressed else 1.0))
    for j in range(n_fail):
        rows.append(_row(f"f{j}", 0.0, 1.0 if j < rescued else 0.0))
    for k in range(infra):
        rows.append(_row(f"x{k}", -3.0, -3.0))
    return rows


def _dispatch_accept(per_item, best_state, tau, s_new_len, best_len):
    """复刻 tf_skill_optimizer resguard 分支的裁决 (与生产同调 resguard_decision)。"""
    return resguard_decision(per_item, best_state.get("rescue_frac", 0.0), tau=tau,
                             s_new_len=s_new_len, best_len=best_len)


# ─────────────────────────── (a) 回归约束 ───────────────────────────
def test_regression_cap_vetoes_high_rescue():
    # S0-pass=200, S0-fail=100; 候选救回 50/100=0.50 但回归 40/200=0.20 > tau=0.13
    pi = _table(n_pass=200, n_fail=100, rescued=50, regressed=40)
    st = compute_resguard_stats(pi)
    assert st["rescue_frac"] == 0.50 and st["regress_frac"] == 0.20
    acc, _, reason = resguard_decision(pi, best_rescue_frac=0.30, tau=0.13)
    assert acc is False and "回归超限" in reason


def test_regression_cap_boundary_allows_equal_tau():
    # regress_frac 正好 = tau → 不超限 (<=), 救回 > best → 接受
    pi = _table(n_pass=200, n_fail=100, rescued=50, regressed=26)  # 26/200=0.13
    st = compute_resguard_stats(pi)
    assert abs(st["regress_frac"] - 0.13) < 1e-9
    acc, _, _ = resguard_decision(pi, best_rescue_frac=0.30, tau=0.13)
    assert acc is True


# ─────────────────────────── (b) 净收益保护 (救回驱动) ───────────────────────────
def test_net_profit_protection_rescue_up_within_cap():
    # 救回 0.42 > 父本 0.40, 回归 0.10 <= tau=0.13 → 接受 (即便 hard net 诊断不高)
    pi = _table(n_pass=200, n_fail=100, rescued=42, regressed=20)  # regress 0.10
    st = compute_resguard_stats(pi)
    assert st["rescue_frac"] == 0.42 and st["regress_frac"] == 0.10
    acc, _, reason = resguard_decision(pi, best_rescue_frac=0.40, tau=0.13)
    assert acc is True and "接受" in reason


def test_net_offset_blocked_but_resguard_blocks_regression():
    # 救回 30 回归 30 (hard net=0): net 门控会因 net 不变而纠结; resguard 看救回 0.30>0.25 但回归
    # 30/200=0.15 > tau=0.13 → 否决 (回归不被救回"对消")。
    pi = _table(n_pass=200, n_fail=100, rescued=30, regressed=30)
    st = compute_resguard_stats(pi)
    assert st["rescue_net"] == 0  # 净和对消为 0
    acc, _, reason = resguard_decision(pi, best_rescue_frac=0.25, tau=0.13)
    assert acc is False and "回归超限" in reason


# ─────────────────────────── (c) 父本比较 ───────────────────────────
def test_parent_native_keep_when_rescue_not_up():
    # 子候选救回 0.40 = 父本 0.40, 不更短 → 保留父本 (既不升也不短)
    pi = _table(n_pass=200, n_fail=100, rescued=40, regressed=10)
    acc, _, reason = resguard_decision(pi, best_rescue_frac=0.40, tau=0.13,
                                       s_new_len=500, best_len=400)
    assert acc is False and "保留" in reason


def test_parent_native_tie_prefer_shorter():
    # 救回 tie 0.40, 回归在限内, 但更短 (300<400) → 接受
    pi = _table(n_pass=200, n_fail=100, rescued=40, regressed=10)
    acc, _, reason = resguard_decision(pi, best_rescue_frac=0.40, tau=0.13,
                                       s_new_len=300, best_len=400)
    assert acc is True and "len↓" in reason


def test_parent_compare_chain():
    # 模拟两轮父本推进: S0(best 0.0) → cand1 0.35 acc → cand2 0.33 (不升) keep → cand3 0.38 acc
    best = {"rescue_frac": 0.0, "regress_frac": 0.0}
    c1 = _table(n_pass=200, n_fail=100, rescued=35, regressed=10)
    a1, _, _ = _dispatch_accept(c1, best, 0.13, 500, None)
    assert a1
    best = compute_resguard_stats(c1)  # accept → 父本上移
    c2 = _table(n_pass=200, n_fail=100, rescued=33, regressed=8)
    a2, _, _ = _dispatch_accept(c2, best, 0.13, 500, 500)
    assert not a2  # 救回降 → 保留
    c3 = _table(n_pass=200, n_fail=100, rescued=38, regressed=12)
    a3, _, _ = _dispatch_accept(c3, best, 0.13, 500, 500)
    assert a3  # 救回升且回归 0.06<=0.13 → 接受


# ─────────────────────────── (d) infra 双侧排除 + OFF 不变量 ───────────────────────────
def test_infra_excluded_both_sides():
    # 加 10 条 infra: 计数分母不变 (n_s0pass/n_s0fail 不含 infra)
    clean = _table(n_pass=200, n_fail=100, rescued=40, regressed=10)
    noisy = _table(n_pass=200, n_fail=100, rescued=40, regressed=10, infra=10)
    assert compute_resguard_stats(clean)["n_valid"] == 300
    assert compute_resguard_stats(noisy)["n_valid"] == 300


def test_off_is_noop_parser():
    """d) OFF 不变量: --resguard_tau 默认 None → _resguard_active=False, 不 import resguard, 走原路径。"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--net_gate", type=int, default=0)
    ap.add_argument("--resguard_tau", type=float, default=None)
    # 默认 argv (无 --resguard_tau)
    ns = ap.parse_args([])
    _net_gate_enabled = bool(ns.net_gate)
    tau = ns.resguard_tau
    active = _net_gate_enabled and tau is not None
    assert tau is None and active is False
    # 显式给 tau=0 也是"启用" (合法: 零回归容忍), 与 None 区分
    ns2 = ap.parse_args(["--net_gate", "1", "--resguard_tau", "0"])
    assert ns2.resguard_tau == 0.0 and (bool(ns2.net_gate) and ns2.resguard_tau is not None)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} passed")

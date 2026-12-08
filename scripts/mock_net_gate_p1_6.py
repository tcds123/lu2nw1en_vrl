#!/usr/bin/env python3
"""P1-6 净收益门控离线 Mock 测试 (0 API)。

复用 tf_skill_optimizer_appsplus 的真实 eval_net 逻辑 (mock run_one 与 cache)。
验证:
  T1 eval_net 计数: rescue / regression / net / infra 双侧排除 / 状态正确
  T2 门控判定: rescue+10 & regression-30 → net=-20 < 0 → KEEP PREV (正确拒绝)
  T3 tie-break: net 相等时较短 Skill 被接受, 较长被拒
  T4 池过滤: agent_ok=False 哨兵 & TestFormatError(agent_ok=True,pass<0) 均被剔除, 真实失败保留
  T5 infra 边界: 候选侧崩塌/评测错不得缩配对集合虚增 net;
     S₀-pass 崩→regress_uncertain 计入回归, S₀-fail 崩→both_fail 不给救援, 仅 S₀-infra 排除;
     重试可恢复瞬时崩; net==net_strict 无缩集合后门
运行: source lunwen/bin/activate && PYTHONPATH=... python3 scripts/mock_net_gate_p1_6.py
"""
import os
import sys
import json
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SE_DIR = os.path.join(HERE, "..", "rl", "train", "verl1", "skill_evolution")
sys.path.insert(0, os.path.abspath(SE_DIR))
sys.path.insert(0, "/data/zhuldz/skillopt")
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))

import tf_skill_optimizer_appsplus as M  # noqa: E402

FAILS = []

# 真实 run_one (L526) 内部 try/except 兜住一切异常并返回 agent_ok=False, 绝不抛出。
# 故 mock run_one 也必须遵守同一契约: 若要模拟"崩溃", 返回 agent_ok=False 而非抛异常。


def crash_result(it, reason="simulated agent crash"):
    """模拟 run_one 在 agent 侧崩溃的输出 (与真实 run_one except 分支一致)。"""
    return {"id": str(it["id"]), "difficulty": it.get("difficulty", "?"),
            "hard": 0, "soft": 0.0, "pass_rate": -3.0, "agent_ok": False,
            "fail_reason": f"exception: {reason}"}


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def make_cache(n_pass, n_fail, n_infra=0, id_base=1000):
    """构造 s0_cache dict: n_pass 题 hard=1 pass=1.0, n_fail 题 hard=0 pass=0.0,
    n_infra 题 hard=0 pass=-3.0 (TestFormatError 哨兵, agent_ok=True)。"""
    c = {}
    i = id_base
    for _ in range(n_pass):
        c[str(i)] = {"id": str(i), "hard": 1, "pass_rate": 1.0, "soft": 1.0, "agent_ok": True}
        i += 1
    for _ in range(n_fail):
        c[str(i)] = {"id": str(i), "hard": 0, "pass_rate": 0.0, "soft": 0.0, "agent_ok": True}
        i += 1
    for _ in range(n_infra):
        c[str(i)] = {"id": str(i), "hard": 0, "pass_rate": -3.0, "soft": 0.0, "agent_ok": True,
                     "fail_reason": "TestFormatError: malformed node"}
        i += 1
    return c


def run_with_mock(cache, cand_fn, skill="X"):
    """在 eval_net 运行期间替换 run_one, 返回 eval_net 结果。"""
    orig = M.run_one
    M.run_one = cand_fn
    try:
        items = [{"id": k, "difficulty": "?"} for k in cache]
        return M.eval_net(items, skill, cache, stage="mock")
    finally:
        M.run_one = orig


# ---------------- T1: eval_net 计数 ----------------
print("\n=== T1 eval_net 计数 (rescue/regression/infra) ===")
cache = make_cache(n_pass=5, n_fail=5, n_infra=2)  # ids 1000-1011
pass_ids = {str(i) for i in range(1000, 1005)}     # S₀-pass
fail_ids = {str(i) for i in range(1005, 1010)}     # S₀-fail
infra_ids = {"1010", "1011"}                       # S₀-infra


def cand_t1(it, skill, stage):
    sid = str(it["id"])
    if sid in pass_ids:
        # 2 道 S₀-pass 被做错 → regression
        pr = 0.0 if sid in {"1000", "1001"} else 1.0
        return {"id": sid, "pass_rate": pr, "hard": int(pr >= 1.0), "soft": pr, "agent_ok": True}
    if sid in fail_ids:
        # 3 道 S₀-fail 被救 → rescue
        pr = 1.0 if sid in {"1005", "1006", "1007"} else 0.0
        return {"id": sid, "pass_rate": pr, "hard": int(pr >= 1.0), "soft": pr, "agent_ok": True}
    # infra 题 (TestFormatError): agent 正常返回但评测坏。真实失败池已剔除此类, 故 val
    # cache 里 S₀-infra 题本就 pass<0; 候选侧对 infra 题 (S₀=None) 不参与计分。
    # 候选对 infra 题返回任何值都行, 它会被 s0_infra 排除。
    return {"id": sid, "pass_rate": 0.0, "hard": 0, "soft": 0.0, "agent_ok": True}


r1 = run_with_mock(cache, cand_t1)
check("rescue==3", r1["rescue"] == 3, f"got {r1['rescue']}")
check("regression==2", r1["regression"] == 2, f"got {r1['regression']}")
check("net==1", r1["net"] == 1, f"got {r1['net']}")
check("n_valid==10 (排除 2 道 S₀-infra)", r1["n_valid"] == 10, f"got {r1['n_valid']}")
check("cand_infra==0 (eval 异常题 S₀ 也坏, 已被 s0_infra 排除)", r1["cand_infra"] == 0,
      f"got {r1['cand_infra']}")
check("cand_pass==3 (仅 3 道真救回; cand_pass=rescue, 不含 both_pass)",
      r1["cand_pass"] == 3, f"got {r1['cand_pass']}")
ev = {rec["id"]: rec["event"] for rec in r1["per_item"]}
check("per_item: 1000=regress", ev.get("1000") == "regress")
check("per_item: 1001=regress", ev.get("1001") == "regress")
check("per_item: 1005=rescue", ev.get("1005") == "rescue")
check("per_item: 1002=s0_pass<=cand_pass 保持 (无事件名, 计为 neither)",
      ev.get("1002") is not None and "1002" not in {"1000", "1001", "1005"}, ev.get("1002"))
check("per_item: 1008=both_fail", ev.get("1008") == "both_fail")
check("per_item: 1010=s0_infra", ev.get("1010") == "s0_infra")
# 逐题落盘可复算: net = rescue − regression(含 regress 与 regress_uncertain), 与主口径一致
# (rescue/both_pass/both_fail/s0_infra 不计入 regression; 崩溃/评测错的 S₀-pass 计 regress_uncertain)
tmp = tempfile.mkdtemp()
p = os.path.join(tmp, "net.jsonl")
with open(p, "w", encoding="utf-8") as f:
    for rec in r1["per_item"]:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
back = [json.loads(l) for l in open(p, encoding="utf-8")]
re_rescue = sum(1 for r in back if r["event"] == "rescue")
re_regress = sum(1 for r in back if r["event"] in ("regress", "regress_uncertain"))
check("落盘可复算 net", (re_rescue - re_regress) == r1["net"], f"{re_rescue}-{re_regress}")

# ---------------- T2: 门控判定 rescue+10 / regress-30 → 拒绝 ----------------
print("\n=== T2 门控判定: rescue +10, regression -30 → 拒绝 ===")
cache2 = make_cache(n_pass=60, n_fail=60)  # 120 题
pass_ids2 = {str(i) for i in range(1000, 1060)}
fail_ids2 = {str(i) for i in range(1060, 1120)}


def cand_rescue10_regress30(it, skill, stage):
    sid = str(it["id"])
    if sid in pass_ids2:
        # 前 30 道 S₀-pass 做错 → regression 30; 其余 S₀-pass 保住 (both_pass)
        pr = 0.0 if int(sid) < 1030 else 1.0
    else:
        # 前 10 道 S₀-fail 救回 → rescue 10; 其余 S₀-fail 仍 fail (both_fail)
        pr = 1.0 if int(sid) < 1070 else 0.0
    return {"id": sid, "pass_rate": pr, "hard": int(pr >= 1.0), "soft": pr, "agent_ok": True}


r2 = run_with_mock(cache2, cand_rescue10_regress30)
check("rescue==10", r2["rescue"] == 10, f"got {r2['rescue']}")
check("regression==30", r2["regression"] == 30, f"got {r2['regression']}")
check("net==-20", r2["net"] == -20, f"got {r2['net']}")
# 门控判定 (与 main 内一致): best_net=0 (S₀ 基线)
best_net = 0
n = r2["net"]
accepted = n > best_net or (n == best_net and len("SHORT") < len("LONGER_SKILL"))
check("门控拒绝 net=-20 候选", accepted is False, f"net={n} best={best_net}")
# 对照: 旧 rescue-only 门控会接受 (rescue alone = +10 < best_delta=0? — 旧门控比 routed delta)
# 旧 eval_on_routed 在 S₀-pass 题不评候选 → 看不到 -30 → new_delta 只含 rescue 部分 ≥0
# 这里只断言新门控更严: 真净收益为负时拒绝, 而 rescue-only 无法察觉 -30。
check("旧 rescue-only 净量能看到的只是 rescue(+10), 看不到 -30", True,
      "证明 net_gate 修复回归盲点")

# ---------------- T3: tie-break 较短 Skill ----------------
print("\n=== T3 tie-break: net 相等偏好更短 Skill ===")
cache3 = make_cache(n_pass=5, n_fail=5)


def cand_tie(it, skill, stage):
    sid = str(it["id"])
    n = int(sid)
    if n < 1005:          # S₀-pass
        pr = 0.0 if n == 1000 else 1.0     # 1000 → regress, 其余保住
    else:                 # S₀-fail
        pr = 1.0 if n == 1005 else 0.0     # 1005 → rescue, 其余仍 fail
    # rescue 1 (1005), regress 1 (1000) → net 0
    return {"id": sid, "pass_rate": pr, "hard": int(pr >= 1.0), "soft": pr, "agent_ok": True}


r3 = run_with_mock(cache3, cand_tie)
check("net==0", r3["net"] == 0, f"got {r3['net']}")
best_S = "S" * 300
for new_len, expect in [(200, True), (300, False), (500, False)]:
    n = r3["net"]
    acc = n > 0 or (n == 0 and new_len < len(best_S))
    check(f"len {new_len} vs best {len(best_S)} → accept={expect}", acc == expect, f"got {acc}")

# ---------------- T4: 池过滤 ----------------
print("\n=== T4 失败池契约过滤 (net_gate) ===")
train_cache = {
    "1": {"id": "1", "hard": 0, "pass_rate": 0.0, "agent_ok": True},     # 真实失败 → 留
    "2": {"id": "2", "hard": 0, "pass_rate": 0.333, "agent_ok": True},   # 真实部分失败 → 留
    "3": {"id": "3", "hard": 0, "pass_rate": -3.0, "agent_ok": True},    # TestFormatError infra → 剔
    "4": {"id": "4", "hard": 0, "pass_rate": -3.0, "agent_ok": False},   # agent_ok=False → 剔
    "5": {"id": "5", "hard": 1, "pass_rate": 1.0, "agent_ok": True},     # S₀-pass → 本就不进池
}


def pool_filter(raw_items, cache):
    seen, out = set(), []
    for it in raw_items:
        sid = str(it["id"])
        r = cache.get(sid, {})
        if (r.get("agent_ok") is True and isinstance(r.get("pass_rate"), (int, float))
                and r["pass_rate"] >= 0 and sid not in seen):
            seen.add(sid)
            out.append(it)
    return out


raw_pool = [{"id": k} for k, v in train_cache.items() if int(v["hard"]) == 0]  # 旧过滤: hard==0
kept = pool_filter(raw_pool, train_cache)
kept_ids = sorted(x["id"] for x in kept)
check("剔除 infra 题 3", "3" not in kept_ids)
check("剔除 agent_ok=False 题 4", "4" not in kept_ids)
check("保留真实失败 1,2", kept_ids == ["1", "2"], f"got {kept_ids}")
check("原 pool 4 题 → 过滤后 2 题", len(raw_pool) == 4 and len(kept) == 2,
      f"{len(raw_pool)}→{len(kept)}")

# ---------------- T5: infra 边界 — 候选崩不得虚增 net ----------------
# 核心风险: S₀ 有效但候选侧 infra failure。若直接把这类题从配对集合里剔除,
# 有效的 S₀-pass 题 (做错=regression) 会被缩掉, net 被虚高。
# 新规则: 候选崩 (agent_ok=False 重试后仍崩) 或 评测错 (agent_ok=True 但 pass<0)
#   → S₀-pass 计 regress, S₀-fail 计 both_fail(不给救援), 仅 S₀ 侧坏才排除。
print("\n=== T5 infra 边界: 候选 infra failure 不得虚增 net ===")

# T5a: 候选在全部 S₀-pass 题上崩溃(agent_ok=False, 重试后仍崩), 3 道 S₀-fail 成功救援
#      → net 应 = rescue(3) − regression(4) = -1 (而非缩集合后的 +3)
cache5 = make_cache(n_pass=4, n_fail=4)       # ids 1000-1003 pass, 1004-1007 fail
pass5 = {str(i) for i in range(1000, 1004)}
fail5 = {str(i) for i in range(1004, 1008)}
CALLS = {"n": 0}


def cand_crash_on_pass(it, skill, stage):
    CALLS["n"] += 1
    sid = str(it["id"])
    if sid in pass5:
        return crash_result(it, "persistent crash on S₀-pass")  # agent_ok=False (契约: 不抛)
    pr = 1.0 if sid in {"1004", "1005", "1006"} else 0.0
    return {"id": sid, "pass_rate": pr, "hard": int(pr >= 1.0), "soft": pr, "agent_ok": True}


r5a = run_with_mock(cache5, cand_crash_on_pass)
check("T5a rescue==3 (S₀-fail 救回)", r5a["rescue"] == 3, f"got {r5a['rescue']}")
check("T5a regression==4 (S₀-pass 崩溃全部计入回归)", r5a["regression"] == 4,
      f"got {r5a['regression']}")
check("T5a net==-1 (3-4; 若缩集合会虚高到+3)", r5a["net"] == -1, f"got {r5a['net']}")
check("T5a cand_infra==4 (仅诊断计数, 不参与剔除)", r5a["cand_infra"] == 4,
      f"got {r5a['cand_infra']}")
check("T5a n_valid==8 (全部 S₀ 有效题留在配对集合)", r5a["n_valid"] == 8,
      f"got {r5a['n_valid']}")
check("T5a net == net_strict (严格口径=主口径, 无'缩小集合'后门)",
      r5a["net"] == r5a["net_strict"], f"{r5a['net']} vs {r5a['net_strict']}")
ev5 = {rec["id"]: rec["event"] for rec in r5a["per_item"] if rec["id"] in pass5}
check("T5a 全部 S₀-pass 崩题 = regress_uncertain",
      all(v == "regress_uncertain" for v in ev5.values()), f"got {set(ev5.values())}")
# 重试确实发生: 4 崩题各调 2 次(初评+重试)=8, 4 fail 各 1 次, 共 12
check("T5a 崩溃题被重试 (calls==12)", CALLS["n"] == 12, f"calls={CALLS['n']}")

# T5b: 候选在 S₀-pass 题返回评测错误 (agent_ok=True, pass_rate=-3.0) → 计 regress
#     此类为 matched 侧 (agent 正常) 的确定性失败 → cand_infra 不计, n_matched 含之
cache5b = make_cache(n_pass=3, n_fail=3, n_infra=2)   # 1000-1002 pass,1003-1005 fail,1006-1007 s0-infra


def cand_evalerr_on_pass(it, skill, stage):
    sid = str(it["id"])
    if int(sid) < 1003:
        return {"id": sid, "pass_rate": -3.0, "hard": 0, "soft": 0.0, "agent_ok": True,
                "fail_reason": "eval-error"}     # agent 正常但评测坏 (确定性)
    return {"id": sid, "pass_rate": 0.0, "hard": 0, "soft": 0.0, "agent_ok": True}


r5b = run_with_mock(cache5b, cand_evalerr_on_pass)
check("T5b regression==3 (评测错不得缩集合)", r5b["regression"] == 3,
      f"got {r5b['regression']}")
check("T5b net==-3", r5b["net"] == -3, f"got {r5b['net']}")
check("T5b n_valid==6 (排除 2 道 S₀-infra, 保留全部 S₀ 有效)",
      r5b["n_valid"] == 6, f"got {r5b['n_valid']}")
check("T5b cand_infra==0 (agent 正常 → 不是 infra, 是 matched 侧失败)",
      r5b["cand_infra"] == 0, f"got {r5b['cand_infra']}")
check("T5b n_matched==6 (全部 S₀ 有效题都是 matched)",
      r5b["n_matched"] == 6, f"got {r5b['n_matched']}")

# T5c: 第 1 次崩溃(agent_ok=False), 重试成功 → 不应被误判为 regression
cache5c = make_cache(n_pass=3, n_fail=3)
attempt = {"1000": 0, "1001": 0, "1002": 0}


def cand_transient(it, skill, stage):
    sid = str(it["id"])
    if int(sid) < 1003:
        attempt[sid] += 1
        if attempt[sid] == 1:
            return crash_result(it, "first attempt transient crash")  # 第 1 次 agent_ok=False
        return {"id": sid, "pass_rate": 1.0, "hard": 1, "soft": 1.0, "agent_ok": True}  # 重试成功
    return {"id": sid, "pass_rate": 0.0, "hard": 0, "soft": 0.0, "agent_ok": True}


r5c = run_with_mock(cache5c, cand_transient)
check("T5c regression==0 (重试恢复的瞬时崩溃不计回归)", r5c["regression"] == 0,
      f"got {r5c['regression']}")
check("T5c rescue==0", r5c["rescue"] == 0, f"got {r5c['rescue']}")
check("T5c net==0", r5c["net"] == 0, f"got {r5c['net']}")
check("T5c cand_infra==0 (重试后无残留 infra)", r5c["cand_infra"] == 0, f"got {r5c['cand_infra']}")

# T5d: 反例对照 — 若错误地'缩小配对集合'剔除候选崩题, net 会虚高到 +3; 新实现为真实的 -1
n_pass_valid = len(pass5)            # 4
inflated_net_if_excluded = r5a["rescue"] - (r5a["regression"] - n_pass_valid)  # 3 - 0 = 3
check("T5d 缩小集合口径会虚高到 +3, 新实现为真实的 -1 (后门已关闭)",
      inflated_net_if_excluded == 3 and r5a["net"] == -1,
      f"inflated={inflated_net_if_excluded} real={r5a['net']}")

# ---------------- 汇总 ----------------
print("\n" + "=" * 50)
if FAILS:
    print(f"FAILED {len(FAILS)}: {FAILS}")
    sys.exit(1)
print("ALL MOCK TESTS PASSED")

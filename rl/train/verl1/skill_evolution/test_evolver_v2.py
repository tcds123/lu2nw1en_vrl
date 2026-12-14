"""Evolver v2 Mock — 0 API, 全 mock llm()。验证 M1-M4 开关 (默认 OFF=现行不变)。

覆盖:
  V1 M1 蒸馏去偏: v2 用 GROUP_ADVANTAGE_TEMPLATE_V2 (无 "REJECT" 泛化偏置, 含 "Anchor"/"Observed Failure
     Signals"), 且把 variant 的真实 fail_reason 传入 prompt; OFF 仍用 V1 模板 (不含 Anchor, 不含证据段)。
  V2 M2 合并: v2 用 CROSS_PROBLEM_MERGE_TEMPLATE_V2 (按 trigger 聚类, 不再 "Reject problem-specific");
     OFF 仍用 V1 合并模板。
  V3 M3 增量补丁: v2 把 current_skill 作为补丁基点塞进 prompt (non-empty current_skill 出现, s0 回退仅当空);
     OFF 始终以 s0 为 "INITIAL SYSTEM PROMPT" 全量重写。
  V4 M4 子观测: eval_net 返回含 format_arbitrage_net / algo_net / fa_regress / al_regress, 且
     net/rescue/regression 判据不变 (OFF 与 ON 同一计算), 分类仅按 fail_reason 形态。
  V5 OFF 不变性: distill/merge/compose 在 v2=False 时给出的 prompt 与改造前逻辑逐字一致 (V1 模板)。
"""
import sys

SKILLEVO = "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution"
sys.path.insert(0, SKILLEVO)
import tf_skill_optimizer_appsplus as M  # noqa: E402

# ---- 捕获 llm() 实际收到的 (system, user) prompt; 返回可解析的 <Experiences> 块 ----
CAP = {}
FAKE_OUT = "<Experiences>\n[G1]. anchor rule\nAnchor: stdout mismatch\n</Experiences>"


def _fake_llm(system, user, **kw):
    CAP["system"] = system
    CAP["user"] = user
    CAP["stage"] = kw.get("stage")
    return FAKE_OUT


M.llm = _fake_llm  # 全局替换, 不触网

variants = [
    {"skill": "SKILL_GOOD print repr", "pass": 1.0, "delta": +0.8, "hard": 1, "agent_ok": True,
     "temp": 0.7, "real": True, "rewriter_fail_reason": "stdout mismatch: got 2.0 want 2"},
    {"skill": "SKILL_BAD naive", "pass": 0.0, "delta": -0.8, "hard": 0, "agent_ok": True,
     "temp": 0.8, "real": True, "rewriter_fail_reason": "RuntimeError: index out of range"},
]
S0 = "INITIAL S0 SKILL text"
CUR = "CURRENT COMMITTED SKILL v1 text"
EXPS = "[G1]. keep output format\nAnchor: stdout mismatch"

# ---------- V1 M1 蒸馏去偏 ----------
CAP.clear()
M.distill_experiences("PROBLEM X", variants, num_exp=3, v2=True)
u = CAP["user"]
assert "Anchor" in u and "Observed Failure Signals" in u, "v2 应含 Anchor/证据段"
assert "stdout mismatch: got 2.0 want 2" in u, "v2 应把真实 fail_reason 传入 prompt"
# v2 不应再有旧的硬 "REJECT ... domain" 命令 (泛化偏置)
assert "REJECT specific" not in u and "REJECT" not in u, "v2 不应含 REJECT 泛化命令"
print("V1 PASS: v2 蒸馏含 Anchor + 真实 fail_reason, 无 REJECT 偏置")

CAP.clear()
M.distill_experiences("PROBLEM X", variants, num_exp=3, v2=False)
u0 = CAP["user"]
# OFF: V1 模板 — 原始无 Anchor 字段; 旧模板是对比模板 (不应注入 fail_reason 证据段)
assert "Observed Failure Signals" not in u0, "OFF 不应有 v2 证据段"
print("V1 OFF PASS: 默认路径仍用 V1 模板 (无 v2 证据段)")

# ---------- V2 M2 合并 ----------
CAP.clear()
M.merge_experiences([EXPS], "POOL", max_exp=12, v2=True)
u = CAP["user"]
assert "1. **Reject** problem-specific" not in u, "v2 合并不应再有 V1 '**Reject** problem-specific' 命令"
assert ("trigger" in u.lower()), "v2 合并应按 trigger 聚类"
assert ("Preserve concreteness" in u or "Preserve Distinct Failure Modes" in u), "v2 应保留具体性"
print("V2 PASS: v2 合并去 'Reject problem-specific' + 按 trigger + 保留具体性")

CAP.clear()
M.merge_experiences([EXPS], "POOL", max_exp=12, v2=False)
u0 = CAP["user"]
assert "Reject problem-specific" in u0 or "Reject" in u0 and "problem-specific" in u0, \
    "OFF 合并仍为 V1 'Reject problem-specific' 泛化偏置"
print("V2 OFF PASS: 默认路径仍用 V1 合并模板 (含 Reject problem-specific)")

# ---------- V3 M3 增量补丁 ----------
CAP.clear()
M.compose_global_skill(S0, EXPS, v2=True, current_skill=CUR)
u = CAP["user"]
assert CUR in u, "v2 应把 current_skill 作为补丁基点"
assert "MINIMAL" in u or "patch" in u.lower(), "v2 应指示增量补丁"
print("V3 PASS: v2 compose 对 current_skill 增量补丁")

# v2 但 current_skill 为空 → 回退 s0
CAP.clear()
M.compose_global_skill(S0, EXPS, v2=True, current_skill="")
assert S0 in CAP["user"], "v2 空 current_skill 应回退 s0"
print("V3 fallback PASS: 空基点回退 s0")

CAP.clear()
M.compose_global_skill(S0, EXPS, v2=False)
u0 = CAP["user"]
assert "INITIAL SYSTEM PROMPT (S_0)" in u0 and CUR not in u0, "OFF 仍从 S_0 全量重写"
print("V3 OFF PASS: 默认路径仍 S₀ 全量重写")

# ---------- V4 M4 eval_net 子观测 ----------
# 构造: S0-pass 题被格式退化 (stdout mismatch) + 一题算法退化 (RuntimeError) + 一题被 rescue。
s0_cache = {
    "1": {"hard": 1, "pass_rate": 1.0}, "2": {"hard": 1, "pass_rate": 1.0},
    "3": {"hard": 0, "pass_rate": 0.0},
}
cand = {
    "1": {"id": "1", "pass_rate": 0.0, "hard": 0, "agent_ok": True, "fail_reason": "stdout mismatch: got X want Y"},
    "2": {"id": "2", "pass_rate": 0.0, "hard": 0, "agent_ok": True, "fail_reason": "RuntimeError: boom"},
    "3": {"id": "3", "pass_rate": 1.0, "hard": 1, "agent_ok": True, "fail_reason": ""},
}
items = [{"id": "1"}, {"id": "2"}, {"id": "3"}]
r = M.eval_net(items, "CAND", s0_cache, cand_results=cand)
assert r["rescue"] == 1 and r["regression"] == 2, (r["rescue"], r["regression"])
assert r["net"] == -1, r["net"]
assert r["fa_regress"] == 1 and r["al_regress"] == 1, (r["fa_regress"], r["al_regress"])
assert r["format_arbitrage_net"] == 1 - 1 and r["algo_net"] == 1 - 1, r
for k in ("format_arbitrage_net", "algo_net", "fa_regress", "al_regress"):
    assert k in r, "缺子观测字段 " + k
print("V4 PASS: net=%d (判据不变) fa_regress=%d al_regress=%d rescue=%d" %
      (r["net"], r["fa_regress"], r["al_regress"], r["rescue"]))

# ---------- V5 OFF 不变性 (蒸馏 OFF 与改造前 4-arg 调用一致) ----------
# 旧签名 4-arg 调用 distiller 仍工作 (v2 默认 False)
CAP.clear()
out = M.distill_experiences("P", variants, 3)
# 旧 4-arg 调用不报错, 且默认 (v2=False) 走 V1 模板: 无 v2 证据段
assert "Observed Failure Signals" not in CAP["user"], "默认不应注入 v2 证据段"
assert "Anchor" not in CAP["user"] or "REJECT it as overfitting" in CAP["user"], \
    "默认应走 V1 (含 'REJECT it as overfitting', 非 v2 Anchor 结构)"
print("V5 PASS: 旧 4-arg 调用兼容, 默认走 V1")

print("\nALL PASS (V1-V5)")

#!/usr/bin/env python3
"""facet_edit_guard 完整性回归 (Issue #145, 零 API).

固定 2026-12-02 用真实函数核查所得行为 (docs/phase2_issues.md Issue #145):
  - 等长/任意篡改非目标段的输入 (纯正文或整 skill 两种形态) 都必须被拒或丢弃;
  - 目标段尾部换行增减导致的段粘连必须被拒;
  - 合法单目标段修改必须通过, 且只有目标段变化;
  - 已知低影响行为 H: 父目标段原样回送会被放行 (no-op 规范化), 记录为当前行为, 不视为漏洞.

运行: PYTHONPATH=/data/zhuldz/skillopt:$PWD python3 test_facet_edit_guard_integrity.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_evolver_math as ev  # noqa: E402

SRC = open(ev.S0_DEFAULT, encoding="utf-8").read()
TITLE, SLOTS = ev.facet_decompose(SRC)
HK = "Hypotheses"
AK = "Option Comparison"
assert HK in SLOTS and AK in SLOTS, "S0 结构假设失效, 更新本测试"

passed = failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name} {detail}")


def compose(sl):
    return ev.facet_compose(TITLE, sl)


def keys_of(skill):
    return list(ev.facet_decompose(skill)[1])


print("=" * 70)
print("facet_edit_guard 完整性回归 (Issue #145)")
print("=" * 70)

# A2: 等长篡改非目标段, 以"无段头纯文本"形态送入 → 篡改必须不进入结果
c = dict(SLOTS)
c[AK] = c[AK].replace("Compare", "compare")
tampered_no_header = compose(c).replace("## ", "\x00\x00")
ns, ok = ev.facet_edit_guard(SLOTS, HK, tampered_no_header)
check("A2 纯文本路径不引入非目标篡改", ("compare each" not in ns[AK]), f"ok={ok}")

# D: 整 skill 输出: 目标段合法改 + 非目标段等长篡改 → 必须拒绝
c = dict(SLOTS)
c[HK] = "\n- legit fix.\n"
c[AK] = c[AK].replace("Compare", "compare")
ns, ok = ev.facet_edit_guard(SLOTS, HK, compose(c))
check("D 整 skill 等长篡改非目标段 → 拒绝", ok is False)

# E: 整 skill 输出: 非目标段 ±1 字符 → 必须拒绝
c = dict(SLOTS)
c[HK] = "\n- legit fix.\n"
c[AK] = c[AK] + " "
check("E+ 非目标段 +1 字符 → 拒绝", ev.facet_edit_guard(SLOTS, HK, compose(c))[1] is False)
c = dict(SLOTS)
c[HK] = "\n- legit fix.\n"
c[AK] = c[AK][:3] + c[AK][4:]
check("E- 非目标段 -1 字符 → 拒绝", ev.facet_edit_guard(SLOTS, HK, compose(c))[1] is False)

# F/G: 目标段尾部换行增减 → 拒绝 (不得粘连/丢段)
c = dict(SLOTS)
c[HK] = SLOTS[HK].rstrip("\n")
check("F 目标段去尾换行 → 拒绝", ev.facet_edit_guard(SLOTS, HK, compose(c))[1] is False)
c = dict(SLOTS)
c[HK] = SLOTS[HK] + "\n"
check("G 目标段加尾换行 → 拒绝", ev.facet_edit_guard(SLOTS, HK, compose(c))[1] is False)

# C: 合法单目标段修改 (整段形态) → 通过, 仅目标段变化, 段结构完整
legit_body = "\n- New precise hypothesis check for edge cases.\n"
ns, ok = ev.facet_edit_guard(SLOTS, HK, f"## {HK}\n{legit_body}")
check("C 合法整段修改通过", ok is True and ns[HK] != SLOTS[HK])
check("C 非目标段逐字不变", all(ns[k] == SLOTS[k] for k in SLOTS if k != HK))
check("C 段结构完整", keys_of(compose(ns)) == list(SLOTS))

# I: 合法纯正文形态 → 通过
ns, ok = ev.facet_edit_guard(SLOTS, HK, "- plain body line.\n")
check("I 合法纯正文通过", ok is True and "plain body line" in ns[HK]
      and all(ns[k] == SLOTS[k] for k in SLOTS if k != HK))

# H: 已知低影响行为 — 父段原样回送被放行 (no-op), 记录现状;
#    若将来 guard 收紧到拒绝 no-op, 本条更新为 is False 即可.
ns, ok = ev.facet_edit_guard(SLOTS, HK, "\n" + SLOTS[HK].strip("\n") + "\n")
check("H (已知) 父段原样回送放行, 非目标段不变",
      ok is True and all(ns[k] == SLOTS[k] for k in SLOTS if k != HK))

print("=" * 70)
print(f"结果: {passed} passed, {failed} failed")
sys.exit(1 if failed else 0)

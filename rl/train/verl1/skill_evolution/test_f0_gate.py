#!/usr/bin/env python3
"""
F0 Candidate Validity Gate 测试 (零 API)
验证:
1. V1 正确识别 no-op (cand==comparator)
2. V1 不误杀真实不同候选
3. V2 正确识别历史重复 (同 cand+comparator)
4. V2 允许不同 comparator 的合法重新竞争
5. overlay/expand 路径集成正确 (语法+逻辑)
6. 不影响合法诊断复评 (skip_v2=True)
"""
import sys, os, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# 直接 import Gate 函数 (不激活 evolver 全量 import)
from skill_evolver_math_e import candidate_validity_gate

passed = 0
failed = 0
def check(name, cond):
    global passed, failed
    if cond: passed += 1; print(f"  ✅ {name}")
    else: failed += 1; print(f"  ❌ {name}")

print("=== F0 Candidate Validity Gate 测试 ===\n")

# 测试数据
S0 = "# Skill S0\n\n## Section A\n- Rule 1"
CAND_DIFF = "# Skill Candidate\n\n## Section A\n- Rule 2 (modified)"
CAND_SAME = S0  # no-op
BEST = "# Skill Best\n\n## Section A\n- Rule 3 (best)"

print("--- V1: 文本变化检查 ---")
# no-op: cand == comparator
valid, reason, key = candidate_validity_gate(CAND_SAME, S0, "overlay", 1)
check("V1 no-op 检测 (cand==comparator)", not valid and reason.startswith("INVALID_NOOP"))

# 有效: cand != comparator
valid, reason, key = candidate_validity_gate(CAND_DIFF, S0, "facet_edit", 1)
check("V1 有效候选通过 (cand!=comparator)", valid and reason == "VALID")

# strip 后相同也算 no-op
valid, reason, key = candidate_validity_gate(CAND_SAME + "  \n", S0, "overlay", 1)
check("V1 strip 后相同检测 no-op", not valid and reason.startswith("INVALID_NOOP"))

print("\n--- V2: 历史重复检查 ---")
seen = {(hashlib.md5(CAND_DIFF.strip().encode()).hexdigest()[:10],
         hashlib.md5(S0.strip().encode()).hexdigest()[:10]): 1}
# 重复: 同 cand + 同 comparator
valid, reason, key = candidate_validity_gate(CAND_DIFF, S0, "facet_edit", 2, seen_pairs=seen)
check("V2 重复检测 (同cand+同comparator)", not valid and reason.startswith("INVALID_DUP_CACHE"))

# 合法重新竞争: 同 cand + 不同 comparator
valid, reason, key = candidate_validity_gate(CAND_DIFF, BEST, "facet_edit", 2, seen_pairs=seen)
check("V2 允许不同comparator重新竞争", valid and reason == "VALID")

# skip_v2=True: 跳过重复检查 (诊断复评场景)
valid, reason, key = candidate_validity_gate(CAND_DIFF, S0, "facet_edit", 2, seen_pairs=seen, skip_v2=True)
check("V2 skip_v2 允许诊断复评", valid and reason == "VALID")

print("\n--- 边界情况 ---")
# 空文本
valid, reason, key = candidate_validity_gate("", "", "overlay", 1)
check("V1 空文本 no-op", not valid and reason.startswith("INVALID_NOOP"))

# 仅空白差异
valid, reason, key = candidate_validity_gate("  text  ", "text", "expand", 1)
check("V1 仅空白差异 = no-op", not valid and reason.startswith("INVALID_NOOP"))

print(f"\n=== 结果: {passed} passed, {failed} failed ===")
sys.exit(0 if failed == 0 else 1)

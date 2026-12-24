---
name: flash-orchestrator-gate-bug-20261221
description: 编排器 Phase A 验证1 门控 bug — TREE-BEST 标记字符串不匹配 + grep -c||echo 0 换行陷阱
metadata:
  type: project
---

# 编排器 Phase A 验证1 门控 bug (2026-12-21)

## 症状
编排器 (PID 69833) 21:07 日志: `验证1: TREE-BEST iter2 标记 = 0\n0`（裸 0 换行再 0），随后仍判"三重验证通过"推进 Phase B。

## 根因 (双重 bug)
1. **字符串不匹配**: `grep -c "TREE-BEST iter2" launch.log`，但 Evolver 实际完成标记是 `✅ Facet-Tree done. init val delta=... → best val delta=...`，无 "TREE-BEST iter2" 字面 → 永远 0 匹配。
2. **`grep -c || echo 0` 陷阱**: `grep -c` 0 匹配时退出码=1，触发 `|| echo 0`，`TB="0\n0"`（含换行）。`[ "$TB" -eq 0 ]` 因非整数报错 → 软警告分支从未触发。
3. **设计缺陷**: 验证1 只是 `log "⚠"` 软警告，非阻断门（不像验证2/3 失败进 `A_FAILED`）。

## 影响
本案例无实质危害 — Evolver 真完成 (Facet-Tree done, hash=37d2bfcc5a 一致)，验证2/3 真实通过，Phase B skill 正确。但若 Evolver 异常退出，验证1 无法捕获，编排器仍推进，可能用兜底 iter1 skill 跑 Phase B 而不自知。

## 待修复 (本轮结束后)
`scripts/flash_study/weekend_orchestrator.sh` 行 110-113:
- grep 字符串改 `Facet-Tree done`（匹配真实标记）或匹配多候选标记
- `TB=$(grep -c ... || true)` + `[ "$TB" -ge 1 ]` 正向断言，避免换行污染
- 验证1 升级为阻断门：无完成标记 → `A_FAILED`（符合用户"必须确认 TREE-BEST 判定才启动 Phase B"要求）

**Why**: 门控名不副实会让"进程异常退出仍推进 Phase B"的隐患潜伏。**How to apply**: 修编排器时同步检查另两处 `grep -c||echo 0` 模式（行 90 的 `grep -q` 检测也用同字符串，需一并修）。

关联 [[flash-orchestrator-v2-hardening-20261221]] [[flash-evolver-iter2-cumulative-20261221]]。详见 `docs/phase2_issues.md` (2026-12-21 条目)。

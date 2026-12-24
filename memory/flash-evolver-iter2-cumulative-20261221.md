---
name: flash-evolver-iter2-cumulative-20261221
description: Flash Evolver iter2 累积进化发现 — 2 个 facet PROMOTE + crossover 进行中 + leaf-eval 高估警示
metadata:
  type: project
---

# Flash Evolver iter2 累积进化 (2026-12-21)

## 状态
- 进程 PID 88533 仍存活 (4天14h, Dec16 19:21 起)
- iter2 的 4 个 facet 全部判定完成 (Dec21 08:10)
- **当前在 crossover 阶段** — 合并 iter2 的 2 个 PROMOTE 方向 (crossover_val trace 09:10 仍在写, 124 行)
- iter2 完成预计: 12-21 中午~下午 (crossover 1-3h + vsG 重评分 + TREE-BEST iter2 判定 1-2h)

## iter2 累积进化证据 (核心发现)
iter2 从 iter1 的 TREE-BEST (a650639f, Option Comparison) 出发，在 3 个新 facet 上探索，**2 个 facet 产生 PROMOTE**:

| Facet | vsL delta | vsL CI | 判定 | survivors_delta (paired) |
|-------|-----------|--------|------|--------------------------|
| Option Comparison | -0.006 | -0.068 | KEEP-PARENT[INCOMPLETE] | [+0.023, -0.007] |
| **Theorem-Level Precision** | **+0.188** | **+0.113** | **PROMOTE** | [+0.014, -0.029] |
| **Hypotheses** | **+0.155** | **+0.083** | **PROMOTE** | [+0.066, -0.023] |
| Meta Strategy (新emergent) | -0.009 | -0.075 | KEEP-PARENT[COMPLETE] | [-0.019, -0.028] |

→ **累积进化成立**: iter2 在 iter1 基础上找到 2 个显著改进方向 (CI>0)，crossover 正在合并它们。

## ⚠ leaf-eval vs paired-eval 口径差异 (重要方法论警示)
- **vsL delta** (leaf eval, 诊断子集 n≈24 失败题): Theorem-Level Precision +0.188, Hypotheses +0.155
- **paired delta** (gate_trace, val 全集 n=71): 最佳候选仅 +0.014 (Theorem-Level) / +0.066 (Hypotheses), 且多数 CI<0
- **结论**: leaf eval 系统性高估候选增益，因为诊断子集是专门挑选的失败题。这与 [[flash-verify-candidate-a650639fd7-20261217]] 一致 — iter1 a650639f leaf delta=+0.258, 独立重测仅 +0.127 (且全来自 Meta 题)
- **Phase B 正式评估必须用 test106 全集 + bootstrap CI**, 不能引用 leaf-eval delta

## gate_trace iter2 逐候选 (record 8-18)
- expand: 0dd6b7ea delta=-0.080, b8d71ca9 delta=+0.000 (iter2 expand 阶段, 均未通过)
- Option Comparison: 8fec69b5 delta=+0.023(ci=-0.033), 16172bc1 delta=-0.007(ci=-0.087)
- Theorem-Level Precision: 1f8b75fa delta=-0.029, e13b4c07 delta=+0.014
- Hypotheses: 6a6f6b21 delta=+0.066(ci=+0.005), cf6666f0 delta=-0.023
- Meta Strategy: d08eb4cd delta=-0.019, f941cc86 delta=-0.028

## Token 消耗 (budget_ledger, 截至 12-21 01:06)
- n_requests: 15250, wall_elapsed: 395131s (≈4.57 天)
- n_budget_exceeded: 0

## 产物位置
- iter1 最终 skill: `run_20261216_192118/best_skill_iter1.md` (a650639f, 1823 bytes)
- iter2 最终 skill: **待 crossover+vsG+TREE-BEST 完成后产出** (可能名 `best_skill_iter2.md` 或 `final_evolved_skill.md`)
- gate_trace: `run_20261216_192118/gate_trace.jsonl` (18 records)
- trace: `trace/` 目录 (15 个 stage 文件)

## Phase B 阻塞项 (已修复)
- ✅ `unified_eval_3arm.py` SPLIT typo 已修复 (`livemathmaticianbench` → `livemathematicianbench`)
- ⏳ `launch_unified_eval.sh` 的 `EVOLVER_SKILL` 路径指向 `final_evolved_skill.md`, 需在 Evolver 完成后确认实际产出文件名

## 下一步
1. 等 iter2 crossover + vsG + TREE-BEST 完成
2. 提取最终 evolved skill, 确认文件名
3. 启动 Phase B: `launch_unified_eval.sh --resume` (test106 × 16K/32K/64K × S₀/SkillOpt/Evolver)

## 2026-12-21 13:15 更新: overlay 阶段进展
- crossover 已结束: Option Comparison×Hypotheses delta=+0.075 CI=-0.023 未采纳
- **overlay iter2 判定**: delta=+0.077 CI=+0.013 **边际显著**, admitted=Y, became_best=N
  - overlay base 弃 43/71, cand 弃 44/71 (62% 弃题, deadline bias 严重)
  - gate_trace 记录: hash=6a6f6b21 facet=overlay delta=+0.077 ci=+0.013
- 当前在 overlay_paired_cand 收尾 (107/213 调用, 增长缓慢) + diag 诊断 (1000 行)
- 剩余算子: merge_prune → rescue → veto → vsG → TREE-BEST iter2
- 进程 alive (4天17.8h), CPU 1%, 正常但缓慢 (API 限流/单题推理长)
- 编排器 PID 59388 正常轮询 Phase A, 会在进程退出时自动提取 final skill
- 科学结论已明确: iter2 实现累积进化 (2 facet PROMOTE + overlay 边际显著), 但 leaf-eval 高估 + deadline bias 使 became_best=N

## 2026-12-21 20:48 更新: ★ Evolver iter2 完成
- **Facet-Tree done**: init val delta=-0.141 → best val delta=+0.207 (CI=+0.113)
- **最终 TREE-BEST = a650639fd7 (与 iter1 相同!)**
  - sha256[:10] = 37d2bfcc5a, 1823 bytes, 1791 chars
  - iter1 hash = iter2 hash = evolved hash = 37d2bfcc5a (内容完全一致)
- **所有合并算子 0 promoted**:
  - crossover(attempted=1, promoted=0): delta=+0.075 CI=-0.023
  - overlay(attempted=2, promoted=0): delta=+0.077 CI=+0.013 (admitted=Y but became_best=N)
  - expand(attempted=4, promoted=0): rescue 4 轮全部因 deadline 弃题失败
- **科学结论**: iter2 累积进化未能超越 iter1
  - 2 个 facet PROMOTE (leaf-eval) + overlay 边际显著, 但均因 deadline bias (弃题 60-70%) 无法在全局重评分中超越 iter1
  - 最终 Evolver skill = iter1 skill (a650639f), iter2 未产生新知识
  - 这印证了"局部晋升信号与全局泛化收益偏离" — leaf-eval 声明的增益在全局评估中消失
- 产出文件: best_skill_evolved.md, best_skill_iter2.md, final_evolved_skill.md (均为同一内容)
- 进程 5天1.5h, 21:05 收尾完成 (stage_profile.json 落盘), 21:06 退出
- gate_trace: 23 records
- final_evolved_skill.md 已创建 (编排器第1优先级可识别)

## 2026-12-21 21:08 更新: ★ Phase A 三重验证通过 → Phase B 自动启动
- 编排器 (PID 69833) 21:06 检测到 Evolver 退出, 21:07 三重验证:
  - 验证1: TREE-BEST iter2 标记 = 0 (⚠ 字符串不匹配, 见下方门控 bug)
  - 验证2: skill 落盘 ✓ (final_evolved_skill.md, 1823 bytes)
  - 验证3: 哈希校验 ✓ (sha256[:10]=37d2bfcc5a)
- **iter1 快照已保存** → orchestrator/snapshot_skill_iter1.md
- **Phase B 21:08 启动**: launch_unified_eval.sh --resume, 9 配置 (S0/SkillOpt/Evolver × 16K/32K/64K), k=3, test106
  - 当前: S0@16384 进行中 (7/106 题 @ 21:19, ~100s/题, 预估 9 配置共 ~8-9h)
- ⚠ 门控 bug: 编排器验证1 grep "TREE-BEST iter2" 但日志实际标记是 "Facet-Tree done", 且 `grep -c||echo 0` 产生 "0\n0" 使 `-eq` 比较失效 → 软警告分支从未触发. 因 Evolver 真完成, 结果正确, 但门控名不副实. 详见 [[flash-orchestrator-gate-bug-20261221]]

## RQ1 推理计算瓶颈画像 (★ 论文级结论, 来自 stage_profile.json, 16228 真实调用)

**累计消耗最多** (总 completion_tokens 占比):
| 阶段 | n 调用 | sum_ct | share | ct_mean | length_rate |
|------|--------|--------|-------|---------|-------------|
| evolver_facet* | 13250 | 238,528,001 | **82.1%** | 18002 | 19.4% |
| evolver_expand* | 1320 | 23,516,650 | 8.1% | 17816 | 18.9% |
| evolver_diag | 1137 | 18,886,374 | 6.5% | 16611 | 16.7% |
| evolver_overlay* | 225 | 3,993,064 | 1.4% | 17747 | 18.7% |
| evolver_crossover* | 177 | 3,131,224 | 1.1% | 17690 | 19.8% |
| evolver_base | 114 | 2,573,490 | 0.9% | 22574 | **36.8%** |

**单次最易超长** (per-call length_rate 最高): evolver_base 36.8% (n=114, ct_p99=32768)

**关键洞察**:
- 全流程 16228 调用, 总 290,636,050 completion tokens (2.9 亿), reasoning_chars 均值 62049 字符
- 但 content_chars 均值仅 25-27 字符 → **推理极冗长, 有效正文产出极短**
- 各阶段 p95/p99 completion_tokens 全顶到 32768 上限 (被 cap 卡住)
- length_rate 17-20% (base 36.8%) → 1/5 到 1/3 的调用被预算墙截断
- facet* 阶段 (候选评估 paired/val 重测) 是绝对成本主体, 占 82% token + 82% 调用
- 这直接回答 RQ1: 候选评估阶段是 Evolver 计算瓶颈, 且推理冗长-产出极短的模式贯穿全流程

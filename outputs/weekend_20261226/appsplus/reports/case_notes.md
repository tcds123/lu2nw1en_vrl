# 知识演化案例（可核实；来自 W/evidence 与 diagnosis）

## 案例 1：2158（rescue；P hard=0 / variant1 hard=1）
- P 程序把负数转字符串时先取绝对值 `s = str(-n)` 再 `print(-best)` → max/min 语义反转，V1 直接 `str(n)` 保留符号 → 通过。
- 诊断指出"规则存在但未体现"（技能没写负数符号语义）；AR1 新增 **Sign and String Semantics** 一条。
- 测试集验证：见 mechanism.md §2 (class-Solution 未能验证) — 该类为普通题，效果需以整体为准。

## 案例 2：2128（rescue；P hard=0 (0.67) / variant1 hard=1）
- 几何可达面积题，P 与 V1 算法同为坐标压缩网格 BFS，V1 通过的差异在多起点/边界处理。
- 诊断列为 P3（单案例证据，中等强度）。AR1 未加入专门规则（仍体现在 Protected 的通用边界/验证条款）。
- 测试集：不可隔离验证单条。

## 案例 3：197（protect；P hard=1 / variant0 hard=0）
- 字符串 run-length 构造题：P 通过，V0 只 0.67 → 支撑"保留 P 原规则"的行为保护案例。
- AR1 保留了 P 全部 7 个原小节（diff 显示仅新增+重写部分段落）。

## 诊断发现与 AR1 修改对应
- P0 LeetCode/class Solution I/O 协议缺失 → AR1 新增 "LeetCode-Style I/O Protocol"（检测 → 解析 stdin → repr/直接输出）。
  - 测试集结果：class-Solution 260 题 AR1 3/260 vs S0 2/260、A0 2/260、A1 3/260、SkillOpt 3/260 → **未观察到提升**（该类题在 test 中普遍失败）。
- P1 推理过长导致 finish=length / STOP 规则未生效 → AR1 新增 Reasoning Budget 与 STOP Protocol 两条。
- P2 负数符号处理 → AR1 Sign and String Semantics；P2 问题特定边界 → AR1 Problem-Specific Degenerate States。
- 保留：P 的 Output Protocol / Execution Interface / Hand-Trace / Pattern Falsification / Anti-Patterns / Complexity / Boundary Audit / Modulo / Type Safety / Exact Matching 全部保留（见 skill_diff_vs_P.txt）。

## 未证实/限制
- 诊断基于 24 题（12 rescue / 6 protect / 6 hard, P 为父本，seed 42）的自有训练执行证据；不包含评测集。
- class-Solution 修改未见 Test 收益；AR1 整体增益来自哪条规则**未做逐条因果隔离**（无逐规则消融，任务书只批准一种消融且需 AR1 gate+mini>=365，未触发）。
- Direct Evidence Synthesis 未触发（Mini559 361 < 365）。

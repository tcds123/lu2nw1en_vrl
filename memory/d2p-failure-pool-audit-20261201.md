---
name: d2p-failure-pool-audit-20261201
description: D2′ 失败池审计 — 结论已被 Issue #151 修订
metadata:
  type: project
---

> ⚠️ **2026-12-01 修订 (见 Issue #151)**: 本文 "Pro val 21/28 坏题 / GLM 3 坏题 / 5449+3516+5430+5266 数据损坏 / val 门控 delta ~3/4 由坏题" 已被推翻。
> 修复 contract oracle `_unwrap_expected` 后 (`RULES_HASH=e7a96b2aa6751b0c`) val 395 严格坏题仅 3011，Pro val 28 道参考解全过，5449/3516/6968/5089/5395 均可评。
> **以 `docs/p0_3_expansion_contract_audit.md` §2–§3 为准**；本文可作"坏题判定内联脚本口径不可复现"的过程证据保留，D2′ A–E 裁决须重做。
> 仍然成立的机制: `_d5_is_fn_call_item` 漏路由、stdin 路径字符串比较致浮点尾零假失败、`class Solution` 题面与 stdin 指令冲突。
# D2′ 失败池信号审计 (#29, Phase 1, 0 API) — 2026-12-01

**输入**: 已有 Train80 / val100 / Pro·GLM S₀ cache + `appsplus_capped_seed42` 题面 (含 `raw_solution`)。
**约束**: 不读 test 结果, 不提取任何训练经验, 不发请求。
脚本: `scripts/d2p_offline_analysis.py` → `outputs/rq3/d2p/offline_report.json`;
参考解交叉校验为一次性内联脚本 (逻辑见下方"校验方法"), 未落盘为长期工具。
语料口径: train 80 题**全部** `difficulty=interview` (无 hard 组), split 中**没有** `solutions` 字段,
唯一参考实现是 `raw_solution`。

## 结论先行

**现有失败池里大部分失败不是"经验不足", 而是评测口径错误。** 训练池可解释失败只有 4–6 道,
GLM train 的 9 道 legal fail 中 6 道与 Pro 重合于同一批题。

| 池 | legal fail | 走错评测路径 (参考解本可通过) | 题面/测试本身损坏 | **residual (真候选)** |
|---|---|---|---|---|
| Pro train | 17 | 13 | 1 (5449) | **3** {1430, 3516, 5987} |
| GLM train | 9 | 6 | 3 {6968, 5089, 5395} | **6** = Pro 的 3 道 ∪ {6911, 7205} |
| Pro val | 28 | 7 | 21 | **7** {920*, 1914*, 4849*, 5266*, 7267} + 2 待复核 |
| GLM val | 18 | 未细分 | 未细分 | — |

Pro∩GLM 跨模型共错 = {1430, 3516, 5089, 5449, 5987, 6968} (其中 5089/6968 是坏题)。
\* 4 道标 * 的题同时另有**测试 I/O 转义损坏** (见 P0-B "字符串多一层引号"), 修路由后仍不过。

## P0-A 测试 I/O 有三套互不兼容的字面量约定 (根因, 影响所有池)

同一个 `test_code` 里 `stdin/stdout` 的形态不统一, 评测器按 `isinstance(si[0], list)` 二分 (fn-call / stdin),
任何第三形态都会走错路。实测三套:

1. **参数列表**: `stdin=[[13, 2]]` (5987)。**正确**。
2. **实参包在 list 里**: `stdin=[[[[3,0,8,4],…,[]]]]` (3516), 测试里 grid 多了两行 `[]`; 按调用语义应取 `a[0]` 作实参。
3. **Python repr 字符串**: `stdin=['"0110111"']` (1430), 应为实参 `"0110111"` 而不是带引号的 `'"0110111"'`。

按 (1) 的语义修好路由后, 参考解: 5987 `1/1`、1430 `1/1`、3516 `1/1` (需取 `a[0]`)。
`_d5_is_fn_call_item` (`tf_skill_optimizer_appsplus.py:690`) 对 (1) 能判对, 但 (2)(3) 以及
"参数是字符串但题干是 `class Solution`"(如 5266 `'"babad"'`) 都会被判成 stdin 或错误参数 → 输出全错。
train 80 题里 fn-call 检出 = 9 = 原始 list 数, 但这 9 道之外的 13 道接口题**题面有 `class Solution` 却完全没被识别**。

**为什么这是口径错而不是模型错 (2026-12-01 补证)**: 题面本身以 `class Solution:` + docstring 开头 (5987/1430/3516/7205/5395/6911),
而 SkillOpt `appsplus/rollout.py:_build_user` 写死 "Write a complete, self-contained Python program that reads from stdin"。
⟹ 同一题的"题目"和"指令"互相矛盾, 模型两种写法都可能被判错; `S0_DEFAULT=initial.md` 亦纯 stdin 启发式。
已记录为 Issue #146。

## P0-B 数据损坏 (参考解在任何路由下都过不了)

- **不匹配的测试用例**: 5449 `stdin` 里 grid 有 5 行 (含两行 `[]`), `stdout=[0]`, 但题面示例/参考解给 3
  (`maxDistance([[1,0,1],[0,0,0],[1,0,1]])` = 3); 3516 期望 `[0]` 而题面示例 = 35。
- **期望值转义损坏**: 5430 `stdin=['"abab"']` 期望 `'"bab"'`, 5266 期望 `'"bab"'` —— 期望字符串里多了一层引号。
- **Pro val**: 28 道里 **21 道**参考解在修好路由后仍不过 ⟹ val 门控 delta 的约 3/4 由坏题贡献,
  门控信号本身失效 (D4 直接输入; 也解释 D1′ 回归: routed 把候选在坏题上的运气记成 rescue)。
- train 80 全为 `interview` 难度、无 `solutions` 字段 ⟹ 无法用官方解复核 `raw_solution`,
  损坏只能逐题人工确认, 不能自动清洗成"合格池"。

## P0-C 评测覆盖向"评测器友好题"倾斜 (机制未查清, 只记录现象)

val100 从 395 题里选出; 其中 fn-call 21 道, 而 val split **未被选入的 36 道 fn-call 题里有 30 道题面带 `class Solution`**。
选样规则尚未在代码里定位, 但结论不变: val 100 的接口题覆盖率不能代表 395, 且现有 fn-call 轴几乎只有失败没有成功对照。
未入选的 36 道里 6 道 (18/938/3606/2690/6535/1843) 参考解在任何路由下都不过。

## P1-D 失败形态聚类 (只对 residual 有意义)

- **Pro train residual 3 道**: 1430 (S₀ 无 `import collections`, 模型写法依赖它 → 成就真实), 3516/5987 属 P0-A/P0-B。
- **Val residual**: `RuntimeError: Traceback … sol = Solution(...)` 6 道 (920/1914/2688/3617/4849/5266), 其中 3 道修路由后参考解可过;
  `nonzero returncode=1` 2 道 (2871/6540); 均为"一次运行内的实现错误", 不是输出格式。
- **`stdout mismatch` 不是"格式经验"的证据**: 16 道 stdout mismatch 中, 纯浮点尾零差异只有 4 道
  (4191 `4666.6666666667` vs `…666`、6679、5700 `1` vs `1.0`、7219 `4` vs `4.0`);
  3309 是**多一个空格** (`15 0` vs `15  0`) —— 注意 `JSON` 序列化恢复后这一个空格消失,
  这反向印证"原始 `test_code` 字面量本身有多余空白/引号"(P0-B); 其余 11 道是逻辑错误 (如 5837 参考解输出正好是期望的一半)。
- 尾零类差异应当由评测器的数值比较吸收: D5 harness 已有 `_d5_values_equal` (数值相等即 pass),
  但 **stdin 路径仍是 `_normalize_stdout` 字符串比较** ⟹ 同一份答案两路结论不同 (评测器不一致, P0-A 的另一个面)。
- 同一模型同一错误形态最多覆盖 6 道 ⟹ 不支撑"一条规则覆盖全池"的多失败归纳主张。

## P1-E 成功对照可用性

- Pro train 合法 pass 59 道 (fn-call 4 道) 可作反回归对照集 (`success_control_ids`), 但
  **ram 原评测路径同样是 stdin 路径**, 4 道 fn-call pass 需在修复后的路由下重评才算对照成立。
- 同一 IO 形态内既有 pass 又有 fail ⟹ 形态不是充分规则, 经验必须写成可判定条件式。

## 对 #29 A–E 的裁决建议

| 子项 | 结论 |
|---|---|
| A 合法性 | 不满足。先修 P0-A (路由) + 剔除 P0-B (坏题), 现有池才能用于生成经验 |
| B 覆盖度 | 训练池 residual 3–6 道, 不足以支撑多失败归纳; Flash 2×2 (共同 93) 分母同样被污染 |
| C 代表性 | 无法评估: S₀ cache 均单次采样, pos2 文件是快照副本, 不可当第二样本; 需新采样 (与"本轮不发请求"冲突) |
| D 多失败归纳 | 只在跨模型共错集 {1430, 6911, 7205, 3516/5987 修好后复核} 上做; 其余题先修数据 |
| E 成功对照 | 需先按修复后路由重评 59 道 pass (0 API 可做, 但 cache 里没存 response ⟹ 需重算或重生成) |

**#29 Phase 1 处置建议 (需用户确认)**: 记录为"输入不满足, 先修数据层"; 本轮不发请求;
下一步 ① 用 `raw_solution` 建 0-API 回归夹具, 量化 P0-A 修复对 80+100 题的影响; ② 题面按 `class Solution`/`def f(` 抽签名,
统一三套字面量约定; ③ 排除 P0-B 后重算失败池并重跑 D2′ A–E; ④ val 选样改为按"可评性"而非历史通过率; ⑤ D2′-D 限于跨模型共错集。

## 0-API 可立即执行的两项抽样 (修数据层之前)

1. **抽样重跑残差**: 对 residual 题 (Pro 3 / GLM 6) 各补 k 次采样 → 直接量化 D2′-C "单次失败是否稳定"。
   不触发定案闸: 这些题不进任何门控/晋升, 只作**描述统计**。
   代价: (3+6) × k 次目标模型请求 (k=4 → 36 次); 若只跑 GLM 冻结实验对应题 = 6 × 4 = 24 次。
2. **修路由后重算 S₀ 的代价**: 修好 P0-A 后按口径需要重算 train/val/test 的 S₀ cache,
   但 cache 里没存 response (Issue #140) ⟹ 等于全部重跑; 只有本轮 D2′ 产物 (370 请求) 有原始输出。
   ⟹ 建议把"存 response"作为下一轮任何评测的强制字段, 否则每次口径修正都要重付。

## 校验方法 (可复现)

参考解交叉校验: 从 `question` 抽 `def NAME(self, ...)`, 以 `stdin[i]` 作实参调用 `Solution().NAME(*args)`,
期望值取 `stdout[i][0]`; 之前用 `HDR` 注入 `from typing import *` / `collections` 消除头文件差异。
三种判据分别对应表内三列: "走错评测路径" = 原路径 stdin 失败但该判据通过; "题面/测试损坏" = 该判据也失败。

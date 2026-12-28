# Agent A APPS-Plus — 证据流审计 + A2 算法（2026-12-24）

## 1. 旧轨迹审计（A0, `outputs/stage5_formal_20261219/A0`，0 API）

脚本 `scripts/stage5_agent_a/evidence_flow_audit.py` → `outputs/stage5_agent_a/evidence_flow_audit.{md,json}`。

关键事实：

| 阶段 | 数量 | 说明 |
|---|---|---|
| A0 R1 / R2 items | 70 / 70 | 49/51 current_fail, 21/19 current_pass |
| 每轮 rescue 槽（变体 hard=1 且文本不同） | 82 / 99 | 但其中 current_pass 题占 48/44（父本已过，不算救回） |
| distill 调用 | 140 | finish=stop 140/140，共 420 条 `[G#]` 经验（3/题） |
| distill 后代码级字面量（反引号内代码片段） | R1 110 个 distinct / R2 82 | 例如 `% MOD`、`stack holds indices with strictly decreasing A-values` |
| merge 调用 | 4 次（base + `#c2` 重试 × 2 轮） | base 均 `finish_reason=length`（cap 2000 不够），重试 cap 4000 才 stop |
| merge 输出后的代码级字面量 | **7 个**（两轮同一份，15614 字符） | 12 条池条目的"Example"全是泛化模板句 |
| pool R1 == R2 | True（15585 字符） | 第二轮 merge 把 R2 新蒸馏的 210 条压回与 R1 逐字节相同 |
| compose 调用 | 2 次 | prompt 相同（pool 相同），输出不同（temp .3），R2 才被 gate 接受（net +21） |
| A0 最终技能 | 3526 字符，8 个 `##` 节 | 无一条"算法捷径"（对照 SkillOpt 17598 字符，20 个算法小节） |

**结论：有效知识在「蒸馏 → 合并」之间被抽象掉。**
1. 蒸馏 prompt 带 `CRITICAL: Generalization Check`（"REJECT problem-specific"，"if the skill mentions specific data structures, algorithm names → REJECT"），
   但模型仍写了不少具体内容；
2. 合并 prompt 带 `Reject problem-specific skills that don't generalize across problem types`，
   把 210 条候选（含 110/82 个代码级字面量）压成 12 条通用质量条目（只剩 7 个代码片段），
   逐条 bigram 覆盖率在最终技能中仅 0.05–0.29；
3. 第二轮再合并（+210 条新候选）后输出与第一轮逐字节相同 → 有效新信息在 merge 处被完全丢弃；
4. 最终技能 vs SkillOpt：A0 有 8 节全是过程/格式/边界提示，SkillOpt 有 20 个"算法捷径"（并查集、二分答案、位掩码 DP、奇偶 XOR 等）
   + 5K 字符 pitfalls 清单 → 8.36pp 差距基本来自这里。

其他发现：
- A0 的 R1 merge base 调用 finish=length 被 F4 重试救回（cap 4000），R1/R2 两轮 `#c2` 输出字节相同（不同输入）→ 复现了
  "merge 坍缩"（服务器对同一 prompt 前缀的缓存/确定性，已记录，不作因果解释）。
- Test 260 道 `class Solution` 题在四臂上几乎全灭（S0 2/260, A0 2/260, SkillOpt 3/260）→ 它们对所有臂都是死题，
  差距不来自它们（非 cls 题上 SkillOpt−S0 = +11.18pp）。
- Train 失败池 326 题里 68 道 `class Solution`（A0 训练里也混入）。

## 2. A2 算法实现

`scripts/stage5_a2_run.py` — 继承 A0 全部机制（G=4 变体、每槽温度、per-qid distill、轮级 merge、全文合成、gate net 接受、跨轮 pool 传递、
父链检查），**唯一改动：知识选择策略（operation 记录，保真保留可执行操作）**。

开关（可独立消融）：
- `--distill {operational,a0fix,legacy}`
- `--merge {operational,a0fix,legacy}`
- `--compose {operational,legacy-v2}`
- `--pool-max N` (默认 24)
- `--rounds/--train-n/--g`

A2 operational 的 distill 提示词（与审阅者给的 A2 核心指令一致）：
"比较父本与各变体产生的程序。说明哪个可观察的决策改变了行为，保留足以复用的具体操作、判断条件或不变量。
可以使用算法、数据结构、题型和简短伪代码。只要一个条件明确的题族能用，就值得进入候选。……"
输出 JSON 运行 `{when, do, example, avoid}`。

A0-fix 模式（对照臂）：沿用 A0 的 `<Experiences>` 模板 + 泛化过滤，但做共同修复：
① 变体不截 1500 字（2200 字 + 完整 reason）、② 传变体程序代码（`<program>`，1200 字）、
③ 父本 fail reason 传入、④ merge cap 提到 8192（F2 类似修复）。

## 3. 离线验收 (`scripts/stage5_agent_a/test_a2_offline.py`)

- operational 一轮：roles 次数正确（rewrite 8, distill 2, merge 1, compose 1, gate 2），variant 温度 [0.7,0.8,0.9,0.7]×2，
  net = rescues − regressions = 1，accepted=True，pool JSON 往返；distill prompt 不含 "REJECT/problem-specific"；
- legacy 一轮：走 A0 模板（<Experiences> + problem-specific 字样出现）；
- 两轮链：round2 parent_sha == round1 committed_sha（接受时）。

## 4. 真实 smoke（GLM-5.2，`outputs/stage5_a2_smoke_v1/A2`）

- 2 train qids (5273, 3671) × g=4，gate 前 10 题（仅 smoke 用）。
- 1 次 shell `timeout 600` 打断，留下 1 条 reserved（`A2/1/train/3671/2`）→ 已按 manual recovery 记录 `accept_infra`
  （请求已发出未回执，未重放，计 1 次 infra）。
- 续跑完成：round 1 accepted=True net=2 rescue=2 regress=0 (gate 10 题)、committed `89c6672a5697`，spent=32。
- distill 产出的 operation 例子（5273）：class-method stub 接口处理 + 返回类型精确匹配（真实可执行操作）。
- **smoke 暴露：** train pool 含 68 道 `class Solution` 类题（如 5273），在 stdin 外壳下是契约不匹配 → A2 pool 会写入大量
  "class Solution 接口"操作（可能稀释真实算法操作）。这是数据侧属性，A0/A2 都面对；记录在案，不当作 bug。

## 5. 下一步（主实验）

1. A2 全量：2 轮 × 70 题 × g=4 + gate 337 → 得到最终技能；
2. A0-fix 对照：同样规模（legacy 模板 + 共同修复）；
3. Mini559（dev）评估 A2 / A0-fix / S0 / (A0, SkillOpt 基线复用)；优势者进 Mini241 verify；与历史 A0 / SkillOpt 比较。
4. 视结果追加：如 A2 未超 SkillOpt，继续在操作池容量 / 轮数 / distill 目标上迭代（开关已备）。

## 6. main_v1 启动与对齐修正（12:33–13:05）

- 首次 A2 启动 pool-max 24；按评审「合并预算/池容量一致」要求改为 12 并重启（archive：`main_v1_aborted_pool24_A2`，8 条 accept_infra）。
- 首次 A0fix 启动 `--merge legacy`（A0 原版 cap 2000）与 distill 模板漏了 A0 的 `CRITICAL: Generalization Check` →
  两次停止重来（archive：`main_v1_aborted_A0fix_legacy_merge`、`main_v1_aborted_A0fix_missing_gencheck`，各 8 条 accept_infra）。
- 最终 main_v1（约 13:05 起）：
  - A2：`--distill operational --merge operational --compose operational --pool-max 12`
  - A0fix：`--distill a0fix --merge a0fix --compose legacy-v2 --pool-max 12`
  - 均为 `--rounds 2 --train-n 70 --g 4 --workers 8`，gate 全 337，训练顺序与 A0 完全相同。
- 共同修复（A0fix 相对 A0）：distill 给变体完整文本(2200)+程序代码(1200)+准确 reason+父本 reason 与程序；merge cap 8192（CROSS 模板不变）；
  compose 与 A0 同为 legacy `compose_global_skill`（s0 全文重写）。
- 唯一差异：A2 的 distill/merge/comp输出使用 operation 记录（`{when, do, example, avoid}`），
  distill 无泛化过滤、merge 不丢窄 scope 操作。A0fix 保留 A0 的泛化过滤。

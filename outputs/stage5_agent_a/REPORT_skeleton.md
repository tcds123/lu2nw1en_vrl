# Agent A — APPS-Plus 主算法 A2 & A0fix 对照（draft, 填充中）

> 本文件在 main_v1 两臂 + Mini 评估完成后补全数字。所有产物：
> - `scripts/stage5_a2_run.py` — A2 / A0-fix runner（开关：--distill/--merge/--compose/--pool-max/--workers）
> - `outputs/stage5_a2_main_v1/{A2,A0fix}/journal.sqlite, rounds.json`
> - `outputs/stage5_agent_a/evidence_flow.csv` — A0 轨迹逐条操作流转（420 条蒸馏条目）
> - `outputs/stage5_agent_a/evidence_flow_audit.{md,json}` — 审计摘要
> - `outputs/stage5_a2_main_v1/mini_eval/` — Mini559 评估

## 0. 首页（待填）

| 对比 | 新方案多过题数 | 说明 |
|---|---|---|
| A2 − A0fix (Mini559) | TBD | |
| A2 − A0 (历史, Mini559 基线) | TBD | |
| A2 − S₀ (Mini559) | TBD | |
| A2 − SkillOpt (Mini559) | TBD | |

变化来自新增救回还是保护：TBD。
差距是否可定位到某一环：TBD。

## 1. 旧轨迹审计：知识在哪一步消失（A0，0 API）

见 `scripts/stage5_agent_a/smoke_and_audit_summary.md` §1 与 `evidence_flow.csv`。

- 420 条蒸馏条目（378 个标题），126 条含代码级字面量；
- merge（`Reject problem-specific` 模板）后只余 12 条池条目、7 个代码级字面量；两轮 merge 输出逐字节相同（pool R1=R2）；
- 最终技能 3526 字符 8 节，无算法捷径；SkillOpt 17598 字符 20 个算法小节；
- merge base 调用 finish=length（cap 2000 被截断），F4 重试 cap 4000 才生效。

## 2. A2 算法（唯一改动：知识选择）

- 继承 A0 完整循环：G=4 变体（temp 0.7/0.8/0.9/0.7）、per-qid distill、轮级 merge、全文合成、gate net 接受（同分短者）、跨轮 pool 传递、父链校验。
- A2 的 distill/merge 输出 operation JSON `{when, do, example, avoid}`：保留算法/数据结构/题型/短伪代码，允许窄 scope，不因“仅一个题族”丢弃；merge 只在同条件同操作时合并。
- A0fix：A0 原版 `<Experiences>` 模板（含 `CRITICAL: Generalization Check`）+ CROSS merge 模板 + 共同修复
  （变体完整文本 2200 字 + 程序代码 1200 字 + 正确 reason + 父本 reason；merge cap 8192；compose 同为 legacy）。

## 3. 候选技能与哈希（待填）

## 4. 命令与耗时（待填）

## 5. 真实调用与 token（待填）

## 6. 结果（Mini559 dev / Mini241 verify / 全量 Test 说明）（待填）

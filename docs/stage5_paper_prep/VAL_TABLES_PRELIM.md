# Stage 5 v3 论文主结果表模板（Val 337，Test 完成后补）

> 数据来源：`outputs/stage5_formal_20261219/`（v3 正式实验，冻结）。所有数字可复现：`analysis_v3.json`、各臂 `journal.sqlite`。
> Test 结果只在 `outputs/stage5_formal_20261219/TEST_EVAL/test_analysis.json` 完成后填入；本文不预测 Test。

## 表 1：两轮进化轨迹（Val gate 337，冻结协议）

| 实验臂 | 轮次 | 父本 | 候选 | Rescue | Regression | Net | Accepted | Committed |
|---|---|---|---|---|---|---|---|---|
| A0 | 1 | S₀ 607686d2 | a08d1bab | 35 | 36 | −1 | ✗ | S₀ |
| A0 | 2 | S₀ | 399d041c | 50 | 29 | **+21** | ✓ | 399d041c |
| A1 | 1 | S₀ | ccbf651f | 45 | 29 | **+16** | ✓ | ccbf651f |
| A1 | 2 | ccbf651f | ad100aa1（恢复 compose） | 34 | 25 | +9 | ✗ (<16) | ccbf651f |

注：A1 R2 原始 compose 候选因条款 2328B > 1600B 被确定性拒绝；恢复分支为 Compose-only 重试（加字节提醒），candidate ad100aa1，net +9 < best 16。

## 表 2：最终 Skill 在 337 Val 上的配对（历史使用，非独立 Audit）

| 对比 | A only pass | B only pass | Diff | McNemar p (two-sided) |
|---|---|---|---|---|
| A1 vs A0 | 25 | 30 | −5 | 0.59 |
| A1 vs S₀ | 45 | 29 | +16 | — |
| A0 vs S₀ | 50 | 29 | +21 | — |

同表 S₀ 分层：
- S₀-pass (207)：A1 保持 178，A0 保持 178（真实回归各 29）
- S₀-fail (130)：A1 救回 45，A0 救回 50

## 表 3：机制执行统计（训练题，70 题/轮，g=4）

| 指标 | A1 R1 | A1 R2 | A0 R1 | A0 R2 |
|---|---|---|---|---|
| current_fail / current_pass | 55 / 15 | 48 / 22 | 49 / 21 | 51 / 19 |
| current_fail→candidate_pass | 23 | 22 | 18 | 23 |
| current_pass→candidate_pass | 15 | 22 | 17 | 17 |
| Evidence occurrences | 48 | 43 | (legacy 文本) | (legacy 文本) |
| Retained pool (≤12) | 12（selection 淘汰 12） | 12（selection 淘汰 7） | 12 | 12 |
| Merge 截断 | 否（5136 tok） | 否 | R1 #c2 重试成功 | #c2 重试成功 |
| Compose 合法 | 是（2 add） | 原 ✗ → 恢复是 | 是 | 是 |
| Gate 执行 | 337 | 恢复 337 | 337 | 337 |

## 表 4：调用与 token 成本（v3；旧版 3,989 次保留不计）

| 部分 | 调用 |
|---|---|
| A1 两轮 | 1,706 |
| A0 两轮 | 2,080 |
| A1 R2 compose 恢复 | 338 |
| v3 合计 | 4,124 |
| Test 四臂（待完成） | 4 × 2765 = 11,060（计划，实际以 journal 计） |

## 已知局限（如实写）
1. 337 Val 是历史 gate 集，非独立 Audit；两臂差异 −5（p=0.59）无统计显著。
2. A1 第二轮没有超过第一轮（net 9 < 16）；A0 第二轮才晋升（+21）。两臂晋升时序不同。
3. A1 R2 的 compose 恢复是版本化的 compose-only 重试（增加 1600B 字节提醒）；原始拒绝记录保留。
4. 旧版 v2 的 A0 legacy key 碰撞与 A1 merge 截断问题记录保留在 `stage5_formal_20261217/`，不用于结论。

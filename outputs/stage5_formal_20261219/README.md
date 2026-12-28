# Stage 5 v3 正式两轮实验：结果汇总（2026-12-22）

> 版本：`stage5-formal-v3`（`scripts/stage5_formal_run_v3.py`，修复旧版 A0 legacy llm 调用键碰撞、A1 merge cap=2000 截断、retained>12 的容量筛选解耦、截断重试一次）
> 原始旧版记录保留在 `outputs/stage5_formal_20261217/`，未改动；本目录为正式公平对比的实验场。
> 全程 0 Test 访问。

## 1. 两臂最终结果

| 臂 | 轮次 | 父本 | 候选 | Gate（337 Val） | accepted | 最终 committed |
|---|---|---|---|---|---|---|
| A1 | R1 | S₀ `607686d2` | `ccbf651f` | rescue 45 / regress 29 / net **+16** | ✅ True | **`ccbf651f3ac6…`** |
| A1 | R2 | `ccbf651f` | （原）Compose 超 1600 字节被拒绝；恢复 Compose 候选 `ad100aa1` | 恢复候选 gate：rescue 34 / regress 25 / net **+9** < best 16 | ❌ False | 保持 `ccbf651f3ac6…` |
| A0 | R1 | S₀ `607686d2` | `a08d1bab` | rescue 35 / regress 36 / net **−1** | ❌ False | 保持 S₀ `607686d2` |
| A0 | R2 | S₀ `607686d2` | `399d041c` | rescue 50 / regress 29 / net **+21** | ✅ True | **`399d041c7d33…`** |

- **A1 最终 Skill**：`ccbf651f3ac67050d929107ffbacce689dead1c701862326403d6410985e8a5d`（相对 S₀ 新增 2 个 clause：Complexity & Closed-Form Formulas [732B]、Algorithm Design Pitfalls [1210B]，保留全部 6 个 S₀ clause）
- **A0 最终 Skill**：`399d041c7d3303a3a06ea3f4f31798b673a60229a13075f5fa6a45c7e617a5f3`（整段重写，9 个 clause，相对 S₀ 改写/新增 4 个 section：Input Parsing、Output Format、Pre-Coding Gate、Edge Cases…）

## 2. 逐题配对分析（337 道历史 Val，最终 Skill 对比）

| 对比 | 结果 |
|---|---|
| A1 final `ccbf651f` vs A0 final `399d041c` | A1-only pass 25 / A0-only pass 30 / both pass 198 / neither 84；**差 −5**；exact McNemar 双侧 p=0.59（无统计显著差异） |
| S₀-pass 保持率（207 题） | A1: 178/207，A0: 178/207（真实回归 A1 29、A0 29） |
| S₀-fail 救回（130 题） | A1: 45/130，A0: 50/130 |
| A1 R2 恢复候选 `ad100aa1` vs A1 R1 committed | 候选仅 26 / R1 仅 33，net 9 < 16 → 未晋升 |
| A1 R2 恢复候选 vs S₀ | rescue 34 / regress 25 / net **+9**（属于第二轮新增知识后的候选，有正收益但小于第一轮） |

**关键事实**：两臂最终 Skill 在 337 道 Val 上差异 −5 题（A0 略高），**无统计显著差异**（p=0.59）。两臂各自相对 S₀ 都有正 net（A1 +16，A0 +21）。

## 3. 知识新增 / 能力保留 / 真实回归 / 机制执行成功率

### 知识积累
| 指标 | A1 | A0 |
|---|---|---|
| R1 有效证据（distill occurrences） | 48 | 0（legacy 文本型） |
| R1 merge retained（≤12） | 12（从 48 经 selection 淘汰 12） | 12 条经验池（legacy，70/70 distill 成功，merge 一次 #c2 重试） |
| R2 有效证据 | 43 | 0 |
| R2 知识是否产生新 Skill | 恢复候选 `ad100aa1`（net +9），未超 best | 候选 `399d041c`（net +21），晋升 |
| 第二轮相对第一轮的新增收益 | 无（R2 候选 net 9 < R1 的 16） | 有（R1 rejected net −1 → R2 accepted net +21） |
| 唯一救回（A1-only / A0-only） | 25 | 30 |

### 能力保留与真实回归
- S₀-pass 207 题中，两臂都保留 178（真实回归 29 题，均来自新 Skill 覆盖/重写引起的失败）。
- 回归未因 A1 的“局部补丁”而小于 A0 的“整段重写”：两者回归数相等（29）。

### 机制执行成功率（A1）
| 环节 | R1 | R2 |
|---|---|---|
| Distill 成功 | 55/55 current_fail 题（48 occurrences） | 48/48 current_fail 题（43 occurrences） |
| Merge 无截断 | ✅（5136 tokens） | ✅ |
| 容量筛选（>12 时） | ✅ selection 淘汰 12 | ✅ selection 淘汰 7 |
| Compose 合法 | ✅ 2 intents | 原候选 ❌ (2328B > 1600B)，恢复后 ✅ 2 intents |
| Patch Builder 合法 | ✅ 2 add | 恢复后 ✅ 2 add |
| Gate 执行 | ✅ 337 | 恢复后 ✅ 337 |

## 4. 调用成本（v3 实验场）

| 部分 | 调用数 |
|---|---|
| A1（2 轮，含 R2 失败的 compose） | 1,706 |
| A0（2 轮） | 2,080 |
| A1 R2 Compose 恢复（1 compose + 337 gate） | 338 |
| **合计** | **4,124** |

旧实验场（`stage5_formal_20261217/`）3,989 次保留；不含在本次 v3 结论内。

## 5. 冻结与版本

- 最终 Skill 已冻结：`outputs/stage5_formal_20261219/FINAL_FREEZE/`（A1_final_ccbf651f.md、A0_final_399d041c.md、S0.md、FREEZE_MANIFEST.json）
- 旧版原始记录：`outputs/stage5_formal_20261217/`（A0、A1、A1_recovery_r1–r4，未改动）
- 修复脚本：`scripts/stage5_formal_run_v3.py`（含 F1–F6 说明）；A1 R2 compose 恢复：`scripts/stage5_a1_r2_compose_recovery.py`

## 6. 诚实结论

1. 修复协议后，两臂都能完成两轮真实进化；**A1 第 1 轮晋升（net +16），A0 第 2 轮晋升（net +21）**。
2. A1 第 2 轮（在新父本上）知识候选在 Val 上 net=+9，低于第 1 轮的 +16，**没有进一步推高**；A0 在 S₀ 父本上第 2 轮才晋升（+21）。两臂最终 Skill 的 Val 配对差异为 −5（p=0.59），**统计上不可区分**。
3. 相对 S₀ 两者都带来正收益（+16 与 +21），真实回归均为 29 题，S₀-pass 保留均为 178/207。
4. 机制的“知识新增”路径 A1 完整可追溯（clause → knowledge_id → evidence_id），A0 沿用 legacy 文本型经验池，无结构化血缘。

## 7. 最小消融与正式 Test 方案（待批准，未执行）

### 最小消融（建议，3 组，各 1 轮 70 题 + 337 Val gate，预估 ~700×3 + 337×3 调用）
1. **A1_no_patch**：同一 A1 流程但禁用 patch（候选=父本）——检验“知识积累”是否因无候选而不影响结果（对照/检查 gate 跳过行为）。
2. **A1_full_rewrite**：A1 的知识证据 + 整段重写 compose（相当于 A0 的 compose 但用 A1 证据）——分离“证据锚定”与“局部补丁”的贡献。
3. **A0_evidence**：A0 蒸馏池 + 确定性局部补丁——分离“知识来源”与“patch 机制”的贡献。
判据：在 337 Val 上相对各自父本的 net 差异与 McNemar 检验；不新增数据集、不复用 Test。

### 正式 Test 方案（不提前访问）
- 冻结：算法（`stage5_formal_run_v3.py` + `stage5_prod_v2.py` + `stage5_patch_builder.py`）、最终 Skill（A1 `ccbf651f`、A0 `399d041c`）、S₀（`607686d2`）、门控配置（Net 同公式，阈值不修改）。
- 冻结的 Test 输入只做一次读取：对 S₀、A1 final、A0 final（以及可能的 SkillOpt 基线）分别用同一沙箱 evaluator 逐题评测；逐题配对（McNemar + bootstrap CI，种子 20261216）。
- Test 不参与任何选择、调参或门控；预算预估：3 套 Skill × Test 题数 × 1（无重试）调用。
- 启动需单独授权；本阶段 0 Test 访问。

## 8. 剩余风险
- A1 R2 的 Compose 在原始 v3 路径中因 1600 字节上限被拒，恢复分支的 compose prompt 增加了字节数提醒（已记录为恢复版本差异，原始记录保留）。
- 两臂最终 Skill 的 p=0.59，仅在 337 历史 Val 上（历史使用，非独立 Audit）。
- A0 的 R2 晋升依赖 S₀ 父本（R1 被拒后 best=0，R2 在 S₀ 上比较 net>0）——A0 的“两轮”实为 R1 未采纳 + R2 采纳，与 A1 的“R1 采纳 + R2 维持”时序不同，是协议本身的行为差异（gate 要求严格改进），须在论文中如实说明。

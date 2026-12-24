# Stage 5.1：定向知识消融、冲突和协同（离线设计，2026-12-16）

> **2026-12-16 范围修订**：本文中"必须先建独立 Audit / 新题集"等条款已被 [stage5_appsplus_scope_revision_20261216.md](stage5_appsplus_scope_revision_20261216.md) 取代。历史 Val 仅作受限机制比较（历史使用）；Test 仍严格隔离；付费 NO-GO 不变。本文其余内容保留为证据记录。

本方案不改变 A0/A1 主实验，不跑模型。`scripts/stage5_interaction_mock.py` 是隔离的结构验证和统计 fixture，不接生产。

## 选择与冻结

1. A1 完成两轮且冻结后，在打开 Audit 结果前选择。只考虑**已提交**、可从真实 Train qid/response → evidence ID → 语义代表 → clause ID → patch/hash 回放的条款；优先有源题父本 `0→1` 的具体证据，或独立 Gate 上有明确目标失败族的稳定信号。Gate 证据只作挑选消融对象，不当独立效果。禁止用 Audit 或 Test 结果反推挑选。
2. 首批最多 **2 个单条／1 对定向组合**。预先写明 hypothesized trigger、scope、最小反例、冲突方向；允许零组。优先：(a) 对相同输入区间给不同操作、可能冲突；(b) 前置 guard 与后续算法步骤、可能互补；(c) 语义等价对不作全组合测试。对修改／合并／删除的候选用真实 before snapshots 判断可逆性。
3. 对单条比较 `full` vs `full−k`，其余所有字节保持，冻结 rendered SHA、操作/逆操作及需求哈希。对两条 A/B，构建 `00=full−A−B`、`10=full−B`、`01=full−A`、`11=full`，按固定顺序从 `00` 应用原始已提交局部操作验证四者；`11` 必须精确等于已提交 SHA。操作依赖、同源重复赋值、失效 anchor 或脆弱的渲染边界导致不能独立开关时，**只做 bundle 消融，记单条交互不可识别**，不调用模型改写四个版本。
4. 冲突表分别记录结构风险（同条款写入、依赖、保护段、before hash）与双人语义评审（trigger 是否重叠、scope 是否重叠、行为是否不相容）。语义分歧保留 unknown；行为表现差可能来自采样或遵循度，不能单凭负交互定性为语义冲突。

## 行为与统计

- 同协议、同一冻结 qid 集，每题四个 cell 都存在才能纳入；以 frozen S₀ 作为救回/回归分层，infra 单报。全部比较先锁共同完整集；记录各 cell 分母、排除 ID、finish、合约和 response 引用。单条 `full vs full−k` 报双向硬翻转、exact McNemar、20,000 次 qid 配对 bootstrap 95% CI；S₀-fail 上单条独有硬救回、S₀-pass 上真实回归分开。
- 定义每题交互 `I_i=Y11−Y10−Y01+Y00`，报告均值、qid bootstrap CI，附正/负交互的具体 qid。例：`(00,10,01,11)=(0,0,0,1)` 且 S₀=0 是仅组合救回；`(1,1,1,0)` 且 S₀=1 是仅组合回归。I 的符号并不等于上述某一种模式，也不证明模型如何使用条款。McNemar 用于二臂配对，**不能**拿四 cell 交互均值直接做 McNemar。
- 只列预先说明的一个主组合，其余对比探索性，不影响 Stage 5.1 主裁决。不要因为某一子群有效而回到 Audit 选条款；若要迭代，需另留数据。单 Skill 单次采样限制因果措辞为该条件下的行为对照，不外推种子稳定性。
- 单条额外最多 `H_raw`；一对互动最多 `3H_raw`（复用独立评估的 `11` 和同协议 S₀；若现成单条或 bundle hash 与 cell 完全相同可继续扣减）；最多一次 Solver 重试则对应额外上界乘二。仅预留可选预算，不含在主计划且未获授权。

Mock：`scripts/test_stage5_interaction_mock.py` 验证四个精确版本、依赖条款拒绝、冲突/unknown、共用 infra 掩码和定向的协同救回／组合回归。不存在可从历史 GLM 三轮安全挑出的“已提交新知识”，本次不编真实候选条款。

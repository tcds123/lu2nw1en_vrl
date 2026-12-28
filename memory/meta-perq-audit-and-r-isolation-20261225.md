---
name: meta-perq-audit-and-r-isolation-20261225
description: Task3逐题Meta标签审计(177题ID/哈希/标签) + R使用test106诊断信息的数据隔离违规确认
metadata: type: project
---

# Task 3 逐题 Meta 标签审计 + R 数据隔离违规确认 (2026-12-25)

## 一、数据哈希 (177题源文件)

| Split | n | sha256前16 | Meta数 |
|---|---|---|---|
| train | 18 | e8bc7a6f9db3625d | 12 |
| val | 53 | 904debd7412c620a | 27 |
| test | 106 | 51a852759642c718 | 46 |

分类口径: `META_TEXT="one of the remaining options is correct, but a stronger result can be proven"`, 检查 `item["choices"]` 文本 (shuffle-invariant, gold 标签虽全为 A 但不影响 Meta 判定). 函数: `tf_global_v2_math.is_meta_item` / `meta_qid_set`. 完整 85 题 meta_set 存于 `meta_set_full177.json`.

## 二、Val53 逐题 Meta 标签 (27 Meta / 26 Normal)

**27 道 Meta**: 202512:25, 202512:16, 202512:2, 202512:32, 202602:47, 202512:33, 202602:26, 202512:41, 202601:38, 202602:8, 202512:50, 202511:1, 202511:17, 202601:39, 202601:25, 202601:45, 202601:19, 202512:10, 202602:6, 202512:46, 202601:20, 202601:42, 202512:38, 202602:4, 202602:32, 202512:51, 202602:40

**26 道 Normal**: 202602:41, 202602:10, 202512:24, 202602:46, 202512:21, 202602:45, 202601:14, 202601:31, 202512:37, 202601:24, 202601:46, 202512:15, 202602:15, 202602:12, 202601:3, 202511:4, 202512:4, 202511:15, 202512:26, 202601:13, 202602:1, 202511:18, 202512:5, 202511:19, 202512:36(注:标Normal)

## 三、R 使用 Test106 诊断信息 — 数据隔离违规确认

**发现**: R (anti-override 候选) 的诊断明确使用了 **test106** 错误模式:
- memory/evolve-v2-anti-override-20261224.md 第16行: "诊断: SkillOpt P 剩余错误根因 (test106, 32K ON)"
- 第18行: "73/106 错题: Meta 35/46 错, 普通 38/60 错"
- 第20行: "12 题 Meta 完全错 (n_pass=0): 系统性模式 = 过度自信 override"

**违规性质**: R 候选在 test106 上评价 (R=56.29%), 却用 test106 的错误模式设计候选 → 评价集泄漏到设计集. 这使 R 的 test106 表现不可作为无偏泛化估计.

**处置 (按用户 Task3/Task6 要求)**:
1. 保留全部 R 实验资产 (candidate_anti_override.md, R_val53/R_test106 jsonl, evolve_v2 产物) 不删除不覆盖
2. R 标记为 **"探索性二次优化"** (用 test106 诊断, 非独立泛化结果), 不作为独立 Evolver 正式结果
3. R 不影响 Evolver-AR 推进 — Evolver-AR 阶段B诊断严格只用 train18, 杜绝此泄漏
4. Evolver-AR 诊断/修订上下文不含 R/SkillOpt 技能文本、R 新增策略、test106 题面/答案/错误轨迹

## 四、历史 select71 开发暴露

原始 Evolver 的 `collect_failures` 用 select71 (train+val) 做诊断, 候选也在 val53 上评价 → Evolver 本身存在 val 诊断→val 评价的开发暴露. Evolver-AR 阶段B已收紧为**纯 train18 诊断**, 杜绝此暴露. 此口径差异须在论文中显式标注.

相关: [[meta-label-audit-20261225]] [[task1-parent-audit-20261225]] [[evolve-v2-test106-result-20261224]] [[evolve-v2-anti-override-20261224]]

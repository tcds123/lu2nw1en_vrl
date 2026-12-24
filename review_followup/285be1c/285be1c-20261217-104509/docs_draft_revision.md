# 文稿修订建议（based on first-round offline findings, 2026-12-17）

所有建议均为**建议**，未修改 for_review 冻结快照。统一 diff 见 `README_EXPERIMENTS.diff`。

## 1. README §0 / §3.3.1（SkillOpt 选优机制）

- 旧文：隐含"SkillOpt 在各步的选优分数由 fn-call harness (D5) 产生 / 类方法题被 D5 正确调用"。
- 实测：861 条 store selection 记录全部由 **native stdin/stdout evaluator** 产生（truncate_test_code
  将列表参数 `str(list)` 化后作为 stdin 喂给程序）；jail 内 native 重放与存储 hard 一致 4059/4059。
- 建议表述：**"SkillOpt 的 selection_eval 由原生 stdin 判题器产生（而非 D5 函数调用 harness）。
  类方法/独立函数题（21 道）的 861 条记录中仅 1 条通过（GLM step 11, q4003），且该程序本身是按 stdin
  读入括号列表的 `solve()`，并非题面要求的 `Solution` 类方法；在 D5 契约 harness 下该记录为 0
  （NameError: Solution 未定义），说明该通过是 stdin 路径的巧合，不构成接口能力的证据。"**
- 适用范围：仅描述 selection_eval 数据生成路径，不改变训练过程或对测试集的结论。

## 2. README §3.3.2 / EXPERIMENTS 3.3.2（GLM 六臂）

- 现状已写 `0.6429` 与 `0.6452` 两口径差异；建议补一句："六臂交集 2667 题上，GLM SkillOpt
  在字符串题净 +266（393 救 / 127 退），列表题净 −42（4 救 / 46 退）；Pro SkillOpt 字符串题净 −24
  （155 救 / 179 退），列表题净 −25（12 救 / 37 退）。两模型相对 SkillOpt 的排序反转发生在字符串层
  （GLM Routed−SkillOpt −149；Pro Evolver−SkillOpt +38）。"
- 证据：`results/c1_strata_recompute.json`（独立从六份原始缓存 + archive test items 重算，非引用 audit.json）。

## 3. EXPERIMENTS §3.3.1 / 案例 2（Run F）

- 旧文围绕"7ee6 初评正下界却未晋升"。
- 建议补充："gate_trace 的 12 个候选均来自同一父本 0c05cbd8a8，12/12 都是 EVALUATED；11 个入档、
  1 个（7db2642902）未入档；operator_counts.facet_edit.promoted=0，其余算子 0 attempt。
  select_results.json 仅 6 个候选有汇总 mean_pass（71 题,k=3），最高为 LEAF2 0c05cbd8a8 的
  0.3192（vs S0 +9.39pp），7ee6 为 0.2535；无逐题记录。"
- 另见 `results/c2_runf_simulation.json`：在 n=71,k=3 下，若 12 候选中有 1 个真实 +3pp，独立父本
  重采的选中率仅 ~19%（共享父本 ~26%），无真实增益时 P(假晋升)>0.89——**当前 n/k 不支持继续增加
  搜索复杂度**。

## 4. README §3.5 E / P2（选择可靠性）

- 建议表述："Run F 的 12 候选/71 题/k=3 抽样只能在约 20–50% 的功率下识别 3–5pp 的真增益；在此分辨率
  下继续增加候选数量或树深度的预期收益低于先提高评估批量/共享父本。"

## 5. 未验证/范围限制

- 上述建议的证据均为离线复算或合成模拟，未新增模型调用；Stage 5 只读快照未改动；Test 未读取。

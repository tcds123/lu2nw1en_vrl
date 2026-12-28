---
name: livemath-errata-20261228
description: 数学线最终勘误——CS-Human收益修正-5.03pp/截断重建/Skill SHA修正/Test审计/Thinking DID/跨模型矩阵
metadata:
  type: project
---

# 数学线最终科研勘误 (2026-12-28)

总控两轮勘误验收。关键修正:

## CS-Human 收益修正 (核心)
- 原始回放: +7/159=+4.40pp
- 新复验: E_Normal=45/78, AR2_Normal=37/78, 增量=AR2_Normal−E_Normal=−8 → **−8/159=−5.03pp**
- 删除"0pp"表述 (此前误用E原始轮总分75做基线, 应同轮配对)
- 完整Val53未重新评价 (Meta路径仍用原始轮E)

## 截断统计彻底重建
- 脚本: scripts/flash_study/truncation_rebuild.py
- 12组从samples逐题聚合, 一致性校验全通过
- 历史参照吻合: S0=39题/66次, Evolver=32题/58次, SkillOpt=38题/56次 (≥1次口径)
- 字段口径: jsonl truncated=末次采样; samples重建=≥1次截断
- 截断收益(正确次数): Evolver S0截断题+8/非截断+27; SkillOpt +19/+35
- 总增益+11.01/+16.98pp与历史吻合; 观测分解非因果效应

## Skill SHA 修正
- Flash SkillOpt = b6e74a10/9039B (此前误标8282B=Pro)
- Pro SkillOpt = 9d22e667/8282B; V3.2 SkillOpt = 16358451/7333B
- 三模型SkillOpt独立, 预算效应无skill混淆(同臂同SHA)

## Test题号审计 (202601:26)
- 确认属Test106 (normal bundle/CP^n代数几何)
- diagnosis_input不含该题号(0次), 仅17个Train18 → 输入隔离合规
- diagnosis_output仅题号出现, 无真实题面/答案; 模型标"variation operators"错误(真实是代数几何)
- 传播到revise_AR1/AR2_input但仅题号, 无测试材料
- 标记不确定: 无法排除预训练见过, 但输入隔离合规输出无内容

## 统一pp单位 + Thinking DID
- 配对CI统一pp: Evolver−S0 +11.01pp[+4.40,+17.61], SkillOpt−S0 +16.98pp[+10.69,+23.90], SkillOpt−Evolver +5.97pp[+0.63,+11.64]
- Meta/Normal: Evolver +38/-3, SkillOpt +52/+2, Pro +66/+7; 撤回"均衡"表述, 均Meta主导
- Thinking DID(同题配对): Evolver +6.60pp CI[-2.20,+15.41]跨零, SkillOpt +4.40pp CI[-4.72,+13.84]跨零 → 交互不显著
- DID分层: Evolver Meta+14.49/Normal+0.56; SkillOpt Meta+5.07/Normal+3.89

## 成本核算
- Flash12组: 74683s/45,418,272tok (与用户一致)
- AR/CS六组: 34645s/12,284,037tok + 诊断编辑2124s/100K
- Pro两臂: 38885s/13,472,242tok (10.80h)
- 区分类别不重复统计

## 跨模型矩阵 (MATH_CROSS_MODEL_EXPERIMENT_MATRIX.md)
- 完整三臂: 仅Flash; V3.2已恢复(待核实S0口径); Pro 2臂+Evolver无晋升; GLM失败
- V3.2: S0=0.3396, SkillOpt=0.4214(+7.23pp), LEAF2=0.3962(+8.18pp)
- AIME: 24 in-sample+0.100显著(正文), 25 held-out+0.019不显著(附录), 26 held-out+0.026 per-seed CI>0(正文)

## Pro停止决策
- 总控: 不默认追加5-7天, 完成最近安全检查点后停止
- 73c794eae7: val_delta=+0.0094=paired_local, delta_global=+0.0329, CI=-0.0469(select71)
- 5候选全paired CI<0, 无晋升, 保留S0/SkillOpt, 预算受限提前停止如实标记

参见 [[livemath-archive-20261228]] [[cs-stage2-stop-20261228]].

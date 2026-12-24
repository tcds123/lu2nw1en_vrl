---
name: livemath-stage-summary-20261216
description: LiveMathBench 数学研究线全局现状与阶段性总结（2026-12-16），含已证实结论、瓶颈、论文剩余工作
metadata:
  type: project
---

# LiveMathBench 数学研究线阶段性总结 (2026-12-16)

完整报告：`/data/zhuldz/lunwen/LiveMathBench_研究现状与阶段性总结_20261216.md`

## 核心结论
- **能显著超 S₀**（强证据）：Run E +6.92 / SkillOpt +7.23 / G₃ +5.66 / LEAF1 +5.66 / LEAF2 +8.18（test106, CI>0）。G₃/LEAF1/LEAF2 cache 在包内可复算；Run A/B/D/E/SkillOpt cache 不在包内（仅周报）。
- **复杂机制无收益**（已证实）：Run F 12 候选 0 晋升 10,662 calls 打水漂；expand 0 采纳/overlay noop/crossover donor `val_ci>0` 在 n=71 结构封死/strengthen 从未启用/Global Inherit 无消融。真正有效=最小核心"局部 patch + CI/贪心接受"。
- **与 SkillOpt 无可靠优势**：SkillOpt +7.23 是最高点估计，1,725 calls（0.24 calls/pp，比 Evolver 高效 ~27×）；共享基线配对 LEAF2/G₃/G₁ CI 跨 0（k1 口径）无法区分。
- **Thinking 不可用 = 字段 bug**（已证实）：`thinking.type` vs `enable_thinking`/`reasoning_effort`，修后 V3.2/Flash 可用。⚠️ 两份文档冲突：12-14 phase3 称"根因未确认"，12-15 验收手册称四模型 PASS——12-15 手册是当前有效结论。
- **跨模型不一致**（诚实发现）：Pro: Evolver>SkillOpt(+2.79 显著)；GLM: SkillOpt≫Routed；Flash 全量: SkillOpt<S₀。
- **Meta 选项污染（关键诚实发现）**：LEAF2 增量核心是 meta-option candidate rule。**L3 分层已计算**（存于每个结果 JSON 的 `L3` 字段）：所有进化 skill 在 Meta 题(46 题)上统计显著 > S₀，但在 Non-Meta 题(60 题"真正的"推理题)上**全部 CI 跨 0、不显著**——增益几乎全部来自"学会选 meta 选项"非推理能力。数据：LEAF2 Meta +14.49% CI+7.25(显著) / NonMeta +3.33% CI−2.78(不显著)；G3 Meta +10.14% CI+4.35 / NonMeta +2.22% CI−6.11。**这不是待做任务，数据已就绪，须纳入论文主表**。
- Meta 分类器双口径：`is_meta_item`(tf_global_v2_math.py:762, 全句匹配, L3 报告用, 46/60) vs `classify_item_meta`(skill_evolver_math_original.py:264, 宽口径, subset admission 用, 89/17)——论文须统一用 46/60。

## 瓶颈排序
1. 统计分辨率不足（n=71/k=3 下 CI 门控近乎不可能通过 → 12/12 KEEP-PARENT，非 bug）
2. 候选多样性低（Run F 12 候选多为同一批要点不同措辞）
3. select 训练重叠污染（`--select_exclude_train` Run F 未传）
4. 任务边界（meta 规约）

## 当前运行状态（12-16 10:30 复核）
- **无 LiveMath 实验在跑**（仅 jupyter + gpt6 代理常驻）
- 隔夜 V3.2 S₀ 臂已完成（包外，65 题 hard 15/65≈0.231，未入 for_review 包）
- evolver_smoke2 已结束（1105 req 1026 trunc 0 晋升 best=S₀）
- GLM NB v2-full 止于 iter1 放弃（iter1 OC +23pp select71，无 test106）
- Pro evolver 未完成（仅 S₀ 缓存）

## 论文剩余最小闭环
- **P0-1（0 API，✅ 数据已就绪）**：meta/non-meta 拆解纳入主表 + 落实分类器口径(46/60)——L3 已算完，仅整理
- **P0-2（0/极少 API）**：Minimal Evolver 实现+冒烟（删 facet 树/多算子）
- **P0-3（需 API）**：Minimal vs Original vs SkillOpt 等预算三臂对照 test106 held-out → 论文核心定位
- **P0-4**：论文证据表定稿（主表含 L3 列）
- 放弃：再堆算子 / Run F 持久化树 / GLM NB / 追平 GLM SkillOpt / 大规模新 API

## 数据集与协议（已核实）
- split: 1-3-6 seed42 (train18/val53/test106)，select=train+val=71，所有历史 run 同一 split 无漂移
- 数据源 LiveMathematicianBench(HF) revision b72450f6, 177 题
- k=3 运行时值（代码默认 5 但正式 run 覆盖为 3）；bootstrap 1000 次 seed42 取 2.5th percentile(95% 双侧 CI 下界)
- 晋升门控(Evolver): delta>0 AND ci_lower>0 AND coverage>=1.0 AND COMPLETE；SkillOpt: new_delta>=best_val_delta(贪心无 CI)
- L1=运行内 select71 门控评估; L2=独立 test106 配对复评(主指标); L3=meta/non-meta 分层(已内置)

## 关键口径铁律
- test106 ≠ select71 ≠ test2765，绝不混比
- LEAF2 +8.18(test106) ≠ 0.3192(select71)；+8.18 是回顾择优非 Run F 重测
- common_paired 含 k1/k3 两组 delta：README 用 k1（全跨 0），双周报用 k3（G₁ CI>0）——引用须统一口径
- S₀ hash 68571cb2a6（for_review）vs 9af7363158（skillopt initial.md）= 内容相同仅末尾换行差
- "GLM Routed>SkillOpt"已撤回（Soft 误标）；真排序 SkillOpt>Routed>S₀≈Soft

## 证据可信度
- `for_review/verify/verify_offline.py` 27 项 PASS（统计复算+树血统+配对）
- MANIFEST.json 34 实验 + 3 撤回
- 关联 [[cross-model-summary-correction-20261214]] [[livemath-skill-evolution-ledger]] [[runF-crossmodel-20261210]]

# 2026-12-16 Codex/GPT 评审结果与处理（key node）

**来源**：`for_review/for_review_gpt_result.zip` → `incoming/20261216_codex/REVIEW.md`
（评审对象 README 指纹 `4e90193fe95b`）。隔离副本重跑 `audit.py`，核心数字全部复现（0 API，只读脚本）。
逐条回应与四周方案：`for_review/docs/review-20261216-gpt-rebuttal-and-actions.md`；
问题清单：`lunwen/docs/phase2_issues.md`（2026-12-17 条）。

## 评审结论一句话

免训练提示优化在若干任务×模型组合上确实提高相对 S₀ 的通过率（GLM Routed +4.67pp、Flash arm1 +2.68pp），
但**现有数据不能把收益归因于树搜索、某个门控规则或通用推理能力提升**；与 SkillOpt 的相对表现随设置变化。

## Q1–Q5 对照

| 问题 | 评审判断 | 我方现状 |
|---|---|---|
| Q1 能否比 S₀ 更好 | 事实：GLM +4.67 / Flash +2.68；LiveMath 净增主要在特殊选项题 | README 数字对，归因未限缩 |
| Q2 谁更省 | 推断：账本范围不同，不能给倍数 | README 已注粗估口径 ✅ |
| Q3 可复用规则 | 推断：未证 | 需补一句 |
| Q4 跨模型迁移 | 事实：2,667 共同题 GLM/Pro 排序相反 | README 已写「不一致」✅ |
| Q5 复杂搜索贡献 | 推断：无证据表明树搜索必要 | 需补 Run E expand 机制事实 |

## 6 处硬性事实错误（待改）

1. **Run E 归属**：`run_e/best_skill_evolved.md` 截掉 `## Meta-Option Literal-Text Matching` 节后与 S₀ 逐字相同；Run E 开 facet_tree+expand 且该 expand 晋升（dev +9.39pp）→ 不是「单链 patch」。
2. **meta 43→46**（85/177 含固定句式，correct-only；train/val/test=12/27/46）。
3. **普通题 60 题（180 采样）10 行 L2 区间全含 0**；特殊题净增 12–28/138；规则回放 74.21% 只是诊断。
4. **Thinking V3.2 15/65→14/65**（66 行 65 qid，`202512:25` 重复）。
5. **GLM Routed 全缓存 0.6429**（0.6452 仅共同 2,748 题）；Soft 上限 +1.45pp；`glm_soft_vs_routed_paired.json` 不可引用。
6. **P0-D 内容 md5 `94031ea359d1` 可复现**（文件 md5 `785ad8170f2a`，strip 后）；撤回「不可复现」。
7. 另：Run E v3 47 条已评 = 43 facet_edit + 4 expand + 2 overlay；`run_f.py:170` 没透传切分开关（重叠 71 题）。

## 新发现（可做实验，需批准）

- **列表输入退化**：SkillOpt 在 stdin=list 的题退步（GLM 4/46，Pro 12/37；290 题中 39/33 错误含 `NameError: name 'Solution'`），疑似文本规则与 D5 判题冲突 → 夹具三入口 + 228 次单样本对照。
- **Run F 两批配对**：初评 vs 晋升证据分属不同采样，第二批未落盘 → 应两批都落盘 + 预注册复核。
- **H-sel 验证集**：12 候选验证 53 题区间全含 0（7ee6 +5.03 [−0.63,+11.32]）。
- **预算**：E 44,917 / P0-D 1,481（下限）；GLM/Pro 官方 SkillOpt 3,055/2,955 次，19.9M/12.5M tokens。

## 下一步（四周方案，采纳）

1. 第 1 周：只改文稿（上述 1–7 条 + 共同集率 0.8050/0.7972/0.7784）。
2. 第 2 周：离线模拟四类边界（重叠、重采样、覆盖、入档≠晋升）。
3. 第 3 周：等预算对照（简化版 / 原版 / 原生 SkillOpt + 共享 S₀）。
4. 第 4 周：特殊选项改写反例 + 普通新题复核；APPS-Plus 接口规则。

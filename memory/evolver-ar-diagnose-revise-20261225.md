---
name: evolver-ar-diagnose-revise-20261225
description: Evolver-AR阶段B+C — 自主诊断(20817字,6维度)+自主修订AR1(hash=2071eb06,6934B,全文重写); 数据隔离验证通过(仅train18,无val/test/SkillOpt/R泄漏)
metadata: type: project
---

# Evolver-AR 阶段 B+C: 自主诊断 + 自主修订 (2026-12-25)

## 父本
Evolver 真实最终技能 `a650639fd7.md` (1823B, sha256=37d2bfcc). 从 S₀ + iter1 facet_edit(Option Comparison) 演化而来.

## 阶段 B-1: Train18 轨迹收集 (1840.7s, 99726 tokens)
在 train18 上跑父本 skill (k=3, EVAL_TEMP=0.3, 32K ON):
- **10 失败** (全 3 样本错): 202511:14, 202602:7, 202511:16, 202511:3, 202512:14, 202602:30, 202601:22, 202601:23, 202602:31, 202601:41
- **7 成功** (≥1 样本对): 202511:26(1.0), 202602:22(0.67), 202602:27(1.0), 202601:44(1.0), 202601:33(0.33), 202511:20(1.0), 202512:8(0.33)
- **0 截断** (train18 无超 32K)
- 第 18 题 202602:2 因 API 失败被跳过 (agent_ok=False), 不影响诊断 (仍有 17 题轨迹)

轨迹存 `evolver_ar/train18_trajectories.json`.

## 阶段 B-2: 自主诊断 (266.7s, 20817 字符)
用自主诊断 prompt (非 Evolver 固定模板), 不预设方向. 模型从 train18 轨迹自主发现 6 类问题:

1. **元选项规则方向反转**: 父本把 meta-option 当"警告", 但 meta-option 是 5/18 题的正确答案. 父本规则导致模型在 meta 该选时反选了显式选项.
2. **"最强陈述"题系统性选错**: 选了字面定理/中等选项, 而非最尖锐可证结果 (指数/参数排序未执行).
3. **Converse/iff 通胀**: 等价题中系统偏好加 converse 的选项 (最强), 但 converse 未证. 最常见干扰项.
4. **量词/范围/正则性检查未触发**: "every" vs "exists", global vs local, 正则性升级 — 父本有规则但未执行.
5. **过早提交 + 长推理偏向最详选项**: 短轨迹无论证即提交; 长轨迹偏向最详选项 (非最尖锐).
6. **标签映射错误**: 分析正确但选错标签 (如识别出 intrinsic scaling 却选了 plain Hölder 选项).

**成功轨迹归纳的决策程序**: Procedure M (元检测: 写定理→找尖锐版→逐选项比对→无尖锐版则选 meta), converse 检查, trivially-weak 检测.

诊断全文存 `evolver_ar/diagnosis_output.txt`.

## 阶段 C: 自主修订 AR1 (15.6s, 6934B)
用独立自主编辑 prompt (解除"只能追加条款"限制), 允许全文重写. AR1 候选:
- 文件: `evolver_ar/candidate_AR1.md`
- **hash=2071eb06**, 6934B (父本 1791B → 6934B, 显著扩展)
- diff: 74 行 (全文重组, 非局部追加)

AR1 关键修订 (均锚定诊断发现):
1. "Meta-Option Is a Candidate Answer, Not a Warning" — 修正父本方向错误
2. Procedure M (4 步显式元检测流程) — 从成功轨迹归纳
3. "Converse/iff Inflation Is the Most Common Distractor" — 针对最常见干扰项
4. Exponent/Parameter Ranking — 针对指数排序失败
5. Label-Mapping Discipline — 针对分析对但选错标签
6. Required Comparison Before Committing — 针对过早提交

## 数据隔离验证 (通过)
诊断输入只含 17 个 train18 题 ID, **不含** SkillOpt/anti-override/fallback/R candidate/test106/val53/73/106/52.52/0.5252/正确选项规律 等任何泄漏关键词. 诊断 prompt 34824 字符. 隔离红线完全满足.

## 资源消耗
- train18 轨迹: 1840.7s, 99726 completion tokens
- 诊断 LLM: 266.7s
- 修订 LLM: 15.6s
- **总计 2123.0s (35.4 分钟)**

## 下一步
阶段 D: AR1 Val53×3 评价 (PID 25819, workers=8, 与阶段A父本Val53并行). 完成后配对比较 + 晋升判定.

相关: [[task1-parent-audit-20261225]] [[meta-perq-audit-and-r-isolation-20261225]] [[evolve-v2-anti-override-20261224]]

## 2026-12-25 17:1x 协议恢复（落档）
- `scripts/flash_study/evolver_ar_stageD_eval.py` 原实现 `promoted = mean>parent AND ci_lower>0` 加了未授权硬门控 → 已改为仅 `mean>parent`（点估计严格改善），CI 仅记录。落档: `outputs/flash_thinking_study_20261216/evolve_v2/PROMOTION_RULE.md`。
- 本周状态同步: `outputs/stage5_agent_a/WEEKEND_HANDOFF.md`。
- 后台链: PID 14699 `scripts/flash_study/run_evolver_ar_stageDE_chain.sh` → 等 AR1 Val53 53 行 → stageD_eval → 若晋升自动 `run_evolver_ar_stageE.sh candidate_AR1.md AR1` (Test106×3)。日志 `evolve_v2/AR1_val53_chain.log`。

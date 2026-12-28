# Revision Notes — 2026-12-28 复核修订 (v2, 0 API)

指令: APPS-Plus 离线报告复核与补充指令 (2026-12-28)。零新增 API 调用; 不改冻结 skill/成绩; 不碰数学线。

## 一、P0: 技能身份与统计修正
1. P 身份: `dafd3d69779d` = `parse_skill` clause 摘要 (7 clauses), `e532394be865` = `outputs/stage5_a2_main_v1/skills/A0fix_final.md` 文件 SHA-256 (3555 chars/3559B); 同一文本两摘要。所有 P 评价 journal 的 request system prompt 逐条等于 `dd3cbf09fb17…` (3,324/3,324); AR1 等于 `38f485d8d154…` (3,661/3,661)。证据 `identity_check.json`。
2. phi: 旧公式错误 (分子/分母写错), 旧值 −0.089/−0.129 作废。标准 phi = (n11·n00−n10·n01)/√(n1·n0·n·1·n·0): AR1 两次 **+0.636** (κ 0.648), P 两次 **+0.671** (κ 0.657)。条件 phi: S0-pass 0.13 / S0-fail 0.89。`analysis_glm.py` 已修, `results_glm.json` 已更新。
3. AR1 正式 352 vs P 正式 351: 净差 **+1** (49/48), 旧表 −1 方向写反已改。
4. Test2206 (=2765−Mini559=241+1965): AR1−P +1.00pp [−0.77,+2.81] p=.30; Test1965 +0.56pp [−1.37,+2.44] p=.60; 暴露审计: train/gate/evidence 0 交集; mini 设计候选并集∩2206=1062 (未用于选择); SkillOpt 用 Train785。`results_test2206_1965.json`。
5. 保护 vs 新增收益: Test2765 AR1−P +23 = AR1-only 266 − P-only 243; 以 S0 分区: AR1 救回 S0-fail 331 / 回退 S0-pass 210, P 为 325/227 → AR1 比 P 少回退 17 题、多救回 6 题 (17+6=23)。`out/q1_decomposition.json`。

## 二、P0: 等预算互补性 (Mini559, 559 题, 两轮 K=1)
PP 394, AA 402, P1A1 401, P1A2 396, P2A1 405, P2A2 400, 混合平均 400.5; 所有两两配对 CI 跨零。
3×3 状态矩阵 [[125,27,6],[27,31,36],[7,39,261]]; 优势状态转移 (P-only 40 / A-only 54 / both 307 / none 158)；
第一轮优势回放 353–355 (ties→P/A 均 354) vs 同技能全 P 351 / 全 A 352; 随机等 AR1 比例 10000 次 351.6±4.7 (p=.43), 等数量 351.1±2.9 (p=.20)。→ 无互补性优势。`analysis_oracle559.py` / `results_oracle559.json` / `tables/table_oracle559.tex`。
**Oracle 与历史标签条件选择均为后验分析, 不可部署, 报告中已明确标注。**

## 三、P0: C0 判题协议验证 (harness_v2, D5 语义)
第一版 harness 有缺陷 (依赖注入缺失 NameError、期望值解码与 D5 不一致) → 重建 `harness_v2.py`:
- 参考解 class 249/260, fn_style 29/31 (13 题失败: 10 参考解 vs expected 不一致, 3 依赖 numpy/scipy)。
- 正/负对照: 手写正确解 1626/6489 pass, 错误解 fail, 空 fail。
- 4 臂已存 GLM 回复重评: class AR1 27, S0 5, P 3, SkillOpt 0; fn_style S0 16, P 17, AR1 16, SkillOpt 6 (官方全 0/31)。
- 官方 class 2–3/260 中 AR1 的 3 题是 docstring 偶然; 不算真实解法。
- "65% 协议 / 35% 能力" 精确归因删除。
- Flash/Pro 历史评价确认用 D5 (`_evaluate_d5`, `_evaluate_fn_call`, fncall 路由 291 题 = 260 class + 31 fn_style) — 与 GLM stdin harness 不同接口逻辑。

## 四、P0: 报告 2 重写为 APPS-Plus 版
- Flash: S0 2003 / Arm1 2077 / SkillOpt 1956 (Test2765, D5)。Arm1−S0 +2.68pp (p=8.0e-4) = class +87 / stdin −13; Arm1−SkillOpt +4.38pp (class +104); S0−SkillOpt +1.70pp (p=.019)。
- Pro (_recover_20261214): 三臂共同 2672 — S0 2130 / Evolved 2151 / SkillOpt 2080; Evolved−SkillOpt +2.66pp (两两 2689 +2.79, p=1.5e-4); class 149 vs 119。
- 六臂共同 2667: GLM s0 1632 / skillopt 1856 / routed 1754; Pro s0 2128 / evolved 2149 / skillopt 2079。
- 键结论: Flash/Pro 领先 SkillOpt 主要来自 D5 fn-call 下 class-Solution 的接口规则 (Flash Arm1 的 "class Solution -> return 不 print"); GLM 用 stdin harness → class 0/260 参考解。
- 数学线 LiveMathBench 分析移到附录 A, 不作正式证据。

## 五、停止规则
Unified v1 未采用; 未启动 C1 / GLM K=3 / AR2; 无新 API。

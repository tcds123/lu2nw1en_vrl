---
name: appsplus-offline-mechanism-complementarity-20261228
description: 2026-12-28 APPS-Plus 离线机制/互补性/跨模型获胜机制研究 (0 API) — 两份报告 + 论文表 + 证据索引；AR1 净 +23 p=.33；class-Solution 协议审计 fn-harness 19/260；K=1 两次采样翻转 16.3%
metadata:
  type: project
---

# APPS-Plus 离线机制 & 互补性研究 (2026-12-28, 0 新 API 调用)

任务书 `Agent-A_APPS-Plus_Offline_20261227.md` **磁盘上不存在** (E1，已记入证据缺口)；按用户 12-28 指令中的六个问题与交付要求执行。总目录 `outputs/offline_20261228_appsplus/`。

## 交付
- `APPSPLUS_FINAL_MECHANISM_AND_COMPLEMENTARITY.md`（Q1–Q4 + 统一算法草案 + 下一步）
- `APPSPLUS_CROSS_MODEL_WINNING_MECHANISM.md`（Q5 + 统一 Skill-Evolver v1 + Q6）
- `EVIDENCE_INDEX.md`；`data/*.csv`；`out/*.json + *.tex`；`tables/*.tex`；`harness_audit/`；`reproduce_all.sh`（无网络，~4 分钟）
- 脚本: `build_datasets.py`, `tokens.py`, `analysis_glm.py`, `analysis_q1.py`, `analysis_crossmodel.py`, `analysis_harness.py`, `crossmodel_data.py`, `../../scripts/offline_harness_audit.py`

## 关键新发现 (均 0 API 重算)
1. **AR1 vs P**: Test2765 AR1 1728 (62.50%) vs P 1705 (61.66%)：+23, +0.83pp, CI[−0.80,+2.46], p=0.33。AR1−S0 +4.38pp (p=2.2e-7)，AR1−SkillOpt −5.82pp (p=1.9e-12)。交换性检验：AR1 通过且 S0 失败的 331 题上 P 通过 59.2%（≈全局 61.7%），S0 通过且 AR1 失败的 210 题上 P 通过 64.8% → 同一难度轴，净 +23 是救回/回退之差而非新能力维度。规则不可逐条归因（Direct 未触发）。
2. **AR1 的 P0 (class-Solution)**: 官方协议下 260 题全部近零（AR1 3 / P 2 / S0 2 / SkillOpt 3；官方通过的 3 题实为 extract_code 抓 docstring 代码偶然）。诊断所用的 4 个 train 案例 (1348/1430/1537/5729) 参考解在官方协议下 0/4。离线函数调用 harness 重评已存回复：**AR1 19/260, S0 5/260, P 2/260, SkillOpt 0/260**（参考解 196/260），fn_style 31 题 官方 0/31. → 约 65% 的失败来自评测协议，修协议后绝对通过率仍仅 7% 量级。fn-harness 的 19 是下界（26 个 reference 有注入面 NameError）。
3. **重复采样 vs 技能互补 (K=1 两次)**: 559 formal-dev 集上 AR1 dev(361) vs AR1 正式(352)：一致 83.7%，翻转 91/559 (16.3%)，phi −0.089；P hist(347) vs P 正式(351)：83.9%，phi −0.129；AR1 vs P 一致 82.5–83.4%。AR1 dev 的 54 个救回只复现 10 个（18.5%）；+14 缩为 +1。**≤2pp 的单次 K=1 差异在噪声带内**。oracle union: P∪AR1 71.3% vs 单技能 62.5%（+8.8pp，与重复采样增量同量级）；Flash SkillOpt 失败题上 Evolver 只救回 3/31（独立预期 13）。→ 不支持“技能互补显著超过同技能重复采样多样性”。
4. **Flash/Pro 机制**: Flash 32K SkillOpt−S0 +16.98pp 中 96% 来自 Meta 46 题（+52.2pp）；Evolver 也 100% Meta、Normal −5pp。截断仅贡献 ~1.7pp；16/32/64K 下 SkillOpt−S0 = +10.1/+17.0/+15.7（非截断伪影）。Pro SkillOpt Meta +47.8pp（88%）。GLM SkillOpt 17.6KB/20 小节/10 段代码模板 (SkillOpt 20 步/785 train/6 accept)，Evolver 0 代码段；A2 (14.5KB 算法模式) 306/559 最差。
5. **统一 Skill-Evolver v1**: M1 协议可行性预检 → M2 证据选择 → M3 诊断(按规则类型打标) → M4 修订(规则/可判定task-specific规则/算法模板分流；模板需≥2 证据) → M5 统计门控(两次评测同号 / K=3 多数) → M6 消融+成本。
6. **唯一推荐下一步**: C1 — GLM APPS-Plus 291 题(class260+fn31)×4 臂 fn-harness 正式重评 (~1164 次 GLM K=1 调用，约 1.5h)，预期 AR1 62.50→~63.1%；备选：stdin 2474 题 AR1 vs P K=3 多数 (~16.6k 调用)。

## 证据缺口
E1 任务书缺失；E2 Flash/Pro 数学技能无 GLM APPS-Plus 逐题分（需 API，未做）；E3 SkillOpt GLM 无 per-call journal（有 summary.json）；E4 Pro 3-arm LiveMath 只有 S0+SkillOpt（Evolver 空跑）；E5 Direct 消融未触发；E6 GLM 3arm LiveMath S0 崩溃/Enorm26 由 B 处理。另记：A1 journal 首条 system (3987 chars) 与冻结 A1 文件不一致，待核。

关联: [[appsplus-weekend-a0fix-ar1-20261225]] [[evolve-v2-test106-result-20261224]] [[meta-perq-audit-and-r-isolation-20261225]] [[evolver-ar-final-result-20261225]]

## 2026-12-28 复核修订 (v2, 0 API)
- phi 公式修正: 标准 phi AR1 两次 +0.636 / P 两次 +0.671 (kappa 0.648/0.657); 旧值 −0.089/−0.129 是错的。AR1 正式 352 vs P 正式 351 净 +1 (49/48) 方向修正。条件 phi: S0-pass 内 0.13, S0-fail 内 0.89。
- 技能身份: P 的 dafd3d69779d 是 clause sha、e532394be865 是文件 sha, 同一文本 (3555 chars); 所有 P journal 的 system prompt == dd3cbf09fb17 (3324/3324), AR1 == 38f485d8d154 (3661/3661)。identity_check.json。
- Test2206 (=2765−559=241+1965): AR1−P +1.00pp [−0.77,+2.81] p=.30; Test1965 +0.56pp p=.60; Test2765 +0.83pp p=.33。暴露: train/gate/evidence 0 交集; mini 候选池并集 ∩2206=1062; 无证据显示 2206 用于选择。
- 等预算 Oracle Pass@2 (analysis_oracle559.py): PP 394, AA 402, 混合 P1A1 401/P1A2 396/P2A1 405/P2A2 400 (均 400.5); 混合 vs 同技能 CI 全跨零; 3×3 状态矩阵; 第一轮优势回放 354 (P-only->P, A-only->A, ties->P/A) vs 随机等比例 351.6±4.7 / 等数量 351.1±2.9 (p=.43/.20) → 无互补性优势。Oracle 是后验, 非可部署算法。
- C0 harness_v2 (D5 语义, chroot, 正负对照): 参考解 class 249/260, fn_style 29/31 (13 题失败: 11 参考解不满足 expected + 2 缺 scipy/numpy; 例 1213 wordBreak 参考解 True 但 expected False)。GLM 已存回复重评: class AR1 27, S0 5, P 3, SkillOpt 0; fn_style S0 16/P 17/AR1 16/SkillOpt 6 (官方全 0/31)。官方 class 2–3/260 其中 AR1 3 题为 docstring 偶然。不再用 65/35 归因。v1 harness (19/260) 作废。
- 报告 2 重写为 APPS-Plus 版 (旧数学版 APPSPLUS_CROSS_MODEL_WINNING_MECHANISM_v1_superseded.md): Flash S0 2003 / Arm1 2077 / SkillOpt 1956 (Test2765; Arm1-S0 +2.68pp p=8e-4, 其中 class +87 / stdin −13; Arm1−SkillOpt +4.38pp class +104; S0−SkillOpt +1.70 p=.019)。Pro _recover 三臂共同 2672: S0 2130 / Evolved 2151 / SkillOpt 2080 (Evolved−SkillOpt +2.66; 两两 2689 +2.79 p=1.5e-4; class 149 vs 119)。六臂共同 2667: GLM s0 1632/skillopt 1856/routed 1754; Pro s0 2128/evolved 2149/skillopt 2079。**关键: Flash/Pro 用 D5 fn-call 路由 (class Solution 题走 fn harness), GLM formal 用 stdin harness → class-Solution 分数不可跨模型比较; Flash Arm1 的 I/O Contract 规则 (class Solution 时 return 不 print) 是 D5 下的杠杆。**
- 停止规则: Unified v1 不作正式算法; 不启动 C1/K=3/AR2。
- 数学线 LiveMathBench 分析移到报告 2 附录 A (非 APPS-Plus 证据)。

## 2026-12-28 总控复核后 v3（0 API；决策：验收 AR1 冻结 39bfe7c19d2e、结束 GLM 开放式算法搜索、互补性收官、C0 作论文补充、Flash 统一算法验证预立项）
- 总控反算验收: C0 总 = 官方 stdin 结果(2474) + harness_v2(291 非 stdin)。S0 1626, A0fix(P) 1723, AR1 1768 (/2765), SkillOpt 1891 (/2764); 补充 A0 1670, A1 1611。`results_c0_final.json`, `tables/table_c0.tex`。
- C0 配对: AR1−S0 +142 (+5.14pp, CI[+3.44,+6.80], p=3.6e-9); −A0 +98 (p=5.1e-5); −A0fix +45 (+1.63pp, CI[−0.04,+3.29], p=0.060 不显著); −SkillOpt −124 (−4.49pp, p=2.1e-7); −A1 +157. 原协议: +121/+71/+23(p=.33)/−161(p=2e-12)。C0 Test2206 AR1−P +40 (p=.064), Test1965 +27 (p=.19)。
- C0 净增 +22 (vs 原协议 +23→+45) 来源: class-Solution +24 (27 vs 3, p=8.4e-6) + fn −1 + stdin 不变 +22 (p=.35)。stdin 上 AR1−P 仍只有 +22 (+0.89pp)。
- 敏感性 (排除 13 参考失败题 n=2752): AR1−S0 +141, −A0fix +43 (p=.072), −SkillOpt −126。排除 260 class: +120/+21/−151。
- 13 题审计 (results_ref_audit.json): 8 expected 错 (1213/3424/529/562/6939/6539/1123/3131), 1 参考解类型错 (4730 int 1 vs True), 1 harness str→int 强制转换 (5611, AR1 2/2 通过), 3 缺 numpy/scipy (2473/2063/6341)。未改程序计分、未定制规则。
- Flash 分解 (results_flash_decomp.json): Evolved−S0 class +87 / fn 0 / stdin −13 = +74; Evolved−SkillOpt class +104 / fn +4 / stdin +13 = +121; SkillOpt−S0 class −17 / fn −4 / stdin −26 = −47。Pro 2672 三臂 (Evolved−SkillOpt +2.66; 题型 class +30+fn+2+stdin+39=+71 三臂共同) 与 2667 六臂 (Pro 2128/2149/2079) 分列。未从 Test 失败记录生成技能。
- Flash 预检 `outputs/offline_20261228_appsplus/FLASH_UNIFIED_APPSPLUS_PREFLIGHT.md`: 首页 7 问。建议冻结 C0 混合口径 (不冻结纯官方 stdin: 参考解 0/291); 最小 Flash 实验 ≈5.2k 调用+2 编辑/12–25M completion tokens/12–18h (GLM AR1 全程 16.5h); 四臂新口径 ≈9.3k–12k 调用; 建议启动但阻塞项: B1 预算+网关 (专有 aimp-deepseek-v4-flash/v1 wire model deepseek_v4 reasoning_effort=none stream=True, 或 llm-openai-api thinking disabled), B2 C0 下 291 题的 solver 模板怎么提示 class Solution (GLM 模板写死 stdin/stdout), B3 weekend_appsplus.py 参数化 (MODEL/L.load_credentials/judge→C0), B4 Flash 自己的 S0/gate337/mini 参照与 P 是否存在 (Flash 无 A0fix 父本 → 需先跑 A0fix 或预注册改 AR 规则), B5 13 题敏感性双报。未启动真实实验、未改生产脚本。
- 新增脚本: analysis_ref_audit.py, analysis_c0_final.py, analysis_c0_sensitivity.py, analysis_flash_decomp.py, preflight_fixtures.py。报告 1 §8–§11; 报告 2 §8。

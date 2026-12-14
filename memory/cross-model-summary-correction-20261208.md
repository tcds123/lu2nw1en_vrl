# 跨模型三方法汇总修正 + 撤回"Evolver 仅适合中等能力模型" (2026-12-08, 0 API)

用户裁决 (4/5): 立即修正跨模型汇总, 撤回过早定性。本文件为修正后的**唯一跨模型数字来源**, 旧会话中任何"Evolver 仅适合中等能力模型"定性作废。

## 撤回声明

> **撤回**: 此前"Evolver 仅适合中等能力模型 (Flash 不行/GLM 不行/Pro 行)"的定性**不成立**, 依据不足, 不进入论文。原因: (1) 三模型 Evolver 评测的**净收益分母口径不一致** (Flash 用全 2765 含历史旧臂, GLM 用 2752 配对, Pro 有效配对 2676); (2) Flash 的 "Arm1" 是**历史旧进化臂**, 非当前 `--net_gate` 新引擎产物, 不能与 GLM/Pro 的新 net_gate 直接比较; (3) GLM Evolver 的 net≈0 已定位为**经验合成层 merge 不动点** (见 `memory/glm-3round-keepprev-rootcause-20261208.md`), 属机制问题而非"能力档位"问题。

## 修正后跨模型汇总 (统一以"有效配对 + McNemar"呈现)

| 模型 | 方法 | 分子/分母 | 率 | 净收益 vs S₀ | CI / p | 状态 |
|---|---|---|---|---|---|---|
| Flash | S₀ | 2003/2765 | 0.7244 | — | — | 全量 |
| Flash | SkillOpt | 1956/2765 | 0.7074 | **−47 题 / −1.70pp** | mcnemar_p≈(Sopt<S₀ 显著) | SkillOpt< S₀ |
| Flash | Arm1 (**历史旧臂**) | 2077/2765 | 0.7512 | **+74 题 / +2.68pp** | p=8.0e-4 | 旧引擎, ≠新 net_gate |
| Flash | Arm1 vs SkillOpt | 2077 vs 1956 | — | +121 / +4.38pp | p=3.3e-8 | 旧臂 > SkillOpt |
| Pro | S₀ (val 口径) | — | 0.7982 (val 2676) | — | — | Test 缺 71 (#52) |
| Pro | 旧 Evolver arm1 vs S₀ (test 2694 共同) | 0.7911 vs 0.7982 | — | **−19 / −0.71pp** | p=0.337, CI 跨 0 | 旧 Evolver, 无确认收益 |
| Pro | 新 net_gate Iter1/2/3 | — | — | KEEP PREV (infra 污染, net_matched +2/+3) | — | 真实口径待 #190 恢复 |
| GLM | S₀ | 1636/2752 (配对) | — | — | — | n_common=2752 |
| GLM | SkillOpt | 配对 2752 | 0.6864 | **+243 / +8.83pp** | CI[0.0717,0.104], p=6.55e-24 | 显著 |
| GLM | Evolver | — | = S₀ | 3 iter 全 KEEP PREV (net −7/−1/0) | — | merge 不动点, ≡S₀ |
| Pro | SkillOpt | 测试中 (PID 115612, 15:54, in_progress) | — | 早先 n=36 切片 −0.19 (p=0.016, 非可采信) | — | 完整 Test 未完成 |

## 关键口径核对

- **Flash 分子/分母**: 2077 (Arm1) / 2003 (S₀) / 1956 (SkillOpt) 均 /2765, 三臂同 2765 全量、0 infra。源 `outputs/rq3/p0_1_flash/flash_audit.json` → `CD_test2765.sensitivity.*|none`。
- **Flash 历史 Arm1 ≠ 新 net_gate**: Arm1 为旧进化臂产物; 不可据其推断新 net_gate 在 Flash 上"有效"。新 net_gate 在 Flash 上**尚未评测**, 不下结论。
- **Pro**: Test S₀ 仅 2694/2765 (#52 HTTP500 缺 71)。共同 2694 题里有效配对 2676 (arm1 infra 18), 旧 Evolver net=−19 (p=0.337, CI 跨 0) → **无确认正收益, 非"仅适合某档"**。新 net_gate 结果被 #186 infra 污染, 真实结论待 #190 修复后恢复。
- **GLM +243 / +8.83pp 的最终有效配对分母 = 2752** (`n_common=n_valid_paired=2752`; 13 题 arm1 缺失; common 内两侧 infra 均 0)。418 rescue − 175 regress = +243; 243/2752 = 0.0883。主报告 BLOCKED (Issue #122 部分交集), strict 不出显著性。

## 正确的跨模型结论 (供论文用)

- 三方法排序在**每个模型内部一致**: 存在一个**收益方法 (SkillOpt)** 与一个**近零/负收益方法 (Evolver)** —— 但这是**方法层面**的差异, 不是"模型能力档位"差异。
- Evolver 在当前三模型上均未超越 S₀ (Flash: 历史臂 +2.68pp 但属旧引擎; Pro: 旧臂 −0.71pp 不显著; GLM: 严格 ≡S₀)。根因指向**经验合成层 (merge 不动点)**, 与模型规模/能力无因果证据。
- 待 #190 修复后用统一新引擎在 Flash/Pro 上重评, 才能对"net_gate 是否跨模型有效"下结论。**在此之前不得做模型能力分档的定性。**

## 待补 (不阻塞本条撤回)

- **Pro SkillOpt Test 完成前不进汇总**: 现有 `arm_skillopt_test_cache.json` 仅 36 题切片 (SkillOpt 23/36, 与 S₀ 配对 net=−7, p=0.016), 来自 PID 115612 进行中的 Test (15:54 elapsed), 样本过小且未完成, 暂不用于任何排序结论。Test 完成后补算。

## 关联

- [[glm-3round-keepprev-rootcause-20261208]] merge 不动点 (GLM 近零根因)
- [[thinking-state-3layer-forensics-20261208]] 三模型 thinking 均 OFF (排除 thinking 作为能力档位解释)

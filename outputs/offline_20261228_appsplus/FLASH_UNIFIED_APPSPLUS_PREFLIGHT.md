# FLASH_UNIFIED_APPSPLUS_PREFLIGHT — Flash 完整 A0fix-AR 统一算法验证预检（2026-12-28，0 新 API 调用）

> 状态：**预检完成，未启动任何真实模型实验、未改任何冻结技能/分数、未触碰数学线（Agent B 及其 Flash/Pro/GLM 任务）**。本文只回答总控 7 个问题；详细证据见 `APPSPLUS_FINAL_MECHANISM_AND_COMPLEMENTARITY.md`（§8 C0 最终统计、§9 13 题审计、§10 Flash/Pro 收益分解）、`APPSPLUS_CROSS_MODEL_WINNING_MECHANISM.md`（§8 补充）、`EVIDENCE_INDEX.md`。
> 本轮新增离线产物：`analysis_c0_final.py`（→ `results_c0_final.json`、`tables/table_c0.tex`）、`analysis_ref_audit.py`（→ `results_ref_audit.json`、`out/ref_audit.log`）、`analysis_c0_sensitivity.py`（→ `results_c0_sensitivity.json`、`tables/table_c0_sensitivity.tex`）、`analysis_flash_decomp.py`（→ `results_flash_decomp.json`、`tables/table_flash_decomp.tex`）、`preflight_fixtures.py`（→ `results_preflight_fixtures.json`）。全部 0 API、可重跑。

---

## 0. 首页：七个问题的直接回答

| # | 问题 | 回答（一句话） |
|---|---|---|
| 1 | **C0 最终配对统计及可信结论** | 已复算全部 4 对照 × 2 协议。C0 下（官方 stdin 判 2474 题 + harness_v2 判 291 道非 stdin 题）：S0 **1626**、A0 **1670**、A0fix(P) **1723**、AR1 **1768**（/2765）、SkillOpt **1891**（/2764）——与总控反算 **完全一致**。C0 配对：AR1−S0 **+142**（+5.14pp，CI [+3.44,+6.80]，p=3.6e-9）；AR1−A0 **+98**（+3.54pp，CI [+1.84,+5.24]，p=5.1e-5）；AR1−A0fix **+45**（+1.63pp，CI [−0.04,+3.29]，p=0.060，**不显著**）；AR1−SkillOpt **−124**（−4.49pp，CI [−6.15,−2.82]，p=2.1e-7）。原协议下对应 +121 / +71 / +23（p=.33）/ −161（p≈2e-12）。**可信结论**：(a) 相对 S0/A0 的大幅领先在两种协议下都稳健显著；(b) 相对父本 A0fix 的边际增益在官方协议 +23（p=.33）与 C0 +45（p=.060）下**都未达显著**，且 C0 下其中 +24 全在 class-Solution、stdin 仅 +22（p=.35）；(c) 相对 SkillOpt 的 −5 to −6.5pp 差距在两种协议下都显著，C0 只是把差距从 class（+27，AR1 靠“写 class Solution”的 27 题）抵消了一部分。 |
| 2 | **当前判题协议是否具备冻结条件** | **具备——冻结“混合口径 C0（官方 stdin + 对 291 道非 stdin 题采用 harness_v2/D5 fn-call 语义）”，不建议冻结“纯官方 stdin 协议”。** 理由：官方 stdin harness 对 260 道 class + 31 道 fn 题参考解 **0/291** 可过（协议上不可解），C0 下参考解 **249/260 + 29/31 = 278/291** 可过，且 13 道仍失败的题已逐题定位（8 道 expected 错、1 道参考解返回 int 1 而非 bool True（4730，逻辑正确仅类型不符）、1 道 D5 强制转换 str→int 与参考解的 `row[i]=='1'` 不兼容（5611，1/2 对）、3 道依赖缺席的 numpy/scipy）。**冻结条件**：以 C0 为正式口径时必须 (a) 固定 harness_v2 版本与哈希；(b) 对 13 题做敏感性双报（排除 13 题后 AR1−S0 +141、AR1−A0fix +43、AR1−SkillOpt −126，结论不变）；(c) 若换新模型/新臂必须对新臂重跑 harness_v2（不能沿用 GLM 的 rescore）。 |
| 3 | **Flash 与 GLM 能统一到什么程度** | **算法层可完全统一（Evolver A0fix-AR 的证据→诊断→修订→Gate→选择→冻结流程与代码同一份，只换模型）；判题接口层须统一到 C0（stdin 2474 题 + D5 语义 fn-call 291 题）**——Flash 历史是纯 D5 路由（291 题全部 fn-call），GLM 历史正式是纯 stdin（那 291 题官方 0/291），两者不可直接比较；新 Flash 实验必须**明确选一种正式协议**并对所有臂同一口径。推荐新 Flash 实验用 **C0（与 GLM AR1 的 C0 口径可直接对比）**；Flash 历史 Arm1 技能文本不能直接搬用时只作补充对照。Flash 历史 Arm1（2077）是 D5 口径，只能作为“旧口径补充对照”，不能和新 Flash 的 C0 混淆。 |
| 4 | **哪些现有实验可复用** | 复用（只读）：① GLM A0fix-AR1 全套代码（`scripts/weekend_appsplus.py` + `weekend_appsplus_lib/prompting.py` + `weekend_appsplus_text.py`，证据→诊断→修订→Gate337→Mini559→选择→冻结）；② 判题器 `harness_v2.py`（D5 语义、chroot、正负对照已验证）+ `scripts/stage5_os_sandbox.py`（官方 stdin）；③ 数据集 `data/appsplus_seed42_boltonsplit/test/items.json`（2765）与 `outputs/stage5_mini_benchmark/{mini_dev,mini_verify}.json`（559/241）、gate337 行表；④ Flash 历史 SkillOpt 训练产物 `appsplus-skillopt-flash-20261111-v2/train/{best_skill.md,summary.json,config.json}`（best_skill sha a4f8518c…，3.0KB）+ 历史 S0（initial.md 40c8886c…）+ 历史 Arm1 技能（3683B md5 9cd6d602e4e6）；⑤ DeepSeek-V4-Flash 传输层已有 `scripts/skill_nonempty_flash.py`（专有网关 `aimp-deepseek-v4-flash/v1`，wire model `deepseek_v4`，`reasoning_effort=none`、`stream=True`、SSE 校验）与 `scripts/diag_flash_native_thinking.py`。**不可复用**：GLM 的 5 个技能文本（不得迁移/注入 Flash 实验）；Flash 历史 2077/2003/1956 分数（D5 口径且不可重判——逐题回复未落盘）；GLM 的 harness_v2 rescore（只对 GLM 回复有效）。 |
| 5 | **下一次 Flash 实验的最小必要成本** | 若只做 **“Flash 新独立进化 = 1 条臂（A0fix-AR，一个 seed）+ 复用历史 S0/SkillOpt/Arm1 作对照”**：≈ **5.2k 次求解调用 + 2 次编辑调用**（方案 A：train 2×70×4 + Gate337 + Mini559 + 2765 正式 + 父本对照 559；若另加 Flash S0 在 train785 上 1 次 ≈ +785），约 **12–25M completion tokens**。若做**四臂新口径完整对照**（Flash S0 / SkillOpt / A0fix / A0fix-AR 各新跑 2765 正式）：≈ **9.3k–12k 次求解调用**、约 **25–45M completion tokens**（见 §4.1 表）。全部是单次 K=1、T=0；无 K=3、无重复评测。 |
| 6 | **预计能否在 24h 或 48h 内完成** | **可行（24h 偏紧，48h 稳妥）**：GLM A0fix-AR1 从 T0 到冻结+全量评测完成共用 **16.5 小时**（2026-12-25 10:17Z → 2026-12-26 02:49Z，Gate337 1.3h、Mini559 1.5h、其余 2765 题 4.2h、P 对照 3.9h）；本预检的 Flash 流程设计为不依赖新机制、单进程、8 并发，仅需把 `weekend_appsplus.py` 的 `MODEL`/路由参数化 + Flash 传输（专有网关 SSE 客户端或 `llm-openai-api`）、判题改 C0 判决器即可跑。**24h 内的条件**：路由稳定（Flash 专有网关；若同一网关限流或长尾超时多，需按 GLM 的 48h 预算）。**48h 内有较大余量**（含一次重启/补齐）。 |
| 7 | **是否建议启动及剩余阻塞项** | **建议启动（有条件）**：核心代码/接口/判题器/数据都已就绪且本轮 0 API 完成了所有可离线验证；但**仍有 5 个具体阻塞项必须先解决或由总控裁决**（见 §5）：① 需总控书面批准预算与网关选择（专有网关 vs 共享 `llm-openai-api`——Flash 历史两条路径都用过，新实验必须固定一条并在 manifest 记录路由/模型回显）；② 新 Flash 实验的 solver system/user 模板须预注册（C0 下 291 道非 stdin 题若沿用 GLM 写死 “stdin/stdout” 的模板，模型多数仍写 stdin 程序 → `no Solution class`，class 题重新大半不可解）；③ `weekend_appsplus.py` 目前硬编码 `MODEL='glm-5.2'`、`L.load_credentials()` 与纯 stdin 的 `judge()`，需最小改动（预计 ~10 行 + 1 个 Flash transport 函数 + 判题换 C0 判决器）；④ Flash 无 A0fix 父本：AR 的接受规则 `net > P_net` 需要 Flash 自己的父本 gate/Mini 参照（须先跑 Flash A0fix，或预注册改为相对 S0/上一轮）；⑤ 训练证据隔离：新实验只读 Flash 自己的训练证据（train 785），**不得**读 GLM 的 evidence/case 文件；且 Flash S0 在 train 上的 baseline 需现场跑（约 785 次求解调用）。 |

---

## 1. C0 最终统计（任务一）

### 1.1 总表（原协议 vs C0；hard pass@1；N=2765；SkillOpt n=2764，1 题无有效回执）

| 协议 | Arm | N | Hard | Rate | 说明 |
|---|---|---:|---:|---:|---|
| 原协议（官方 stdin） | S0 | 2765 | 1607 | 58.12% | 冻结原分 |
| | A0 | 2765 | 1657 | 59.93% | |
| | A1 | 2765 | 1591 | 57.54% | |
| | **A0fix (P)** | 2765 | 1705 | 61.66% | |
| | **AR1** | 2765 | **1728** | **62.50%** | 冻结 sha 39bfe7c19d2e |
| | SkillOpt | 2764 | 1888 | 68.31% | |
| **C0**（stdin 2474 题 = 官方；291 道非 stdin = `harness_v2` fn-call） | S0 | 2765 | **1626** | 58.81% | = 1607 − 2 − 0 + 5 + 16 |
| | A0 | 2765 | **1670** | 60.40% | |
| | A1 | 2765 | **1611** | 58.26% | |
| | A0fix (P) | 2765 | **1723** | 62.31% | = 1705 − 2 + 3 + 17 |
| | **AR1** | 2765 | **1768** | **63.94%** | = 1728 − 3 + 27 + 16 |
| | SkillOpt | 2764 | **1891** | 68.42% | = 1888 − 3 + 0 + 6 |

（4 个总控反算值 1626 / 1723 / 1768 / 1891 与复算**逐一相等**；A0 1670、A1 1611 为补充。）

### 1.2 配对表（共同有效 qids；4 格 = both / AR1-only / baseline-only / neither）

**原协议（冻结分数，不改）**

| 对照 | n | AR1 | Base | both | a_only | b_only | neither | Net | Δpp | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| AR1−S0 | 2765 | 1728 | 1607 | 1397 | 331 | 210 | 827 | **+121** | +4.38 | [+2.75,+5.97] | 2.2e-7 |
| AR1−A0 | 2765 | 1728 | 1657 | 1421 | 307 | 236 | 801 | **+71** | +2.57 | [+0.94,+4.27] | 0.0026 |
| AR1−A0fix | 2765 | 1728 | 1705 | 1462 | 266 | 243 | 794 | **+23** | +0.83 | [−0.80,+2.46] | 0.33 |
| AR1−SkillOpt | 2764 | 1727 | 1888 | 1545 | 182 | 343 | 694 | **−161** | −5.82 | [−7.45,−4.23] | 2.0e-12 |

**C0（本轮新增，作为协议敏感性）**

| 对照 | n | AR1 | Base | both | a_only | b_only | neither | Net | Δpp | 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| AR1−S0 | 2765 | 1768 | 1626 | 1409 | 359 | 217 | 780 | **+142** | +5.14 | [+3.44,+6.80] | 3.6e-9 |
| AR1−A0 | 2765 | 1768 | 1670 | 1431 | 337 | 239 | 758 | **+98** | +3.54 | [+1.84,+5.24] | 5.1e-5 |
| AR1−A0fix | 2765 | 1768 | 1723 | 1472 | 296 | 251 | 746 | **+45** | +1.63 | [−0.04,+3.29] | 0.060 |
| AR1−SkillOpt | 2764 | 1767 | 1891 | 1546 | 221 | 345 | 652 | **−124** | −4.49 | [−6.15,−2.82] | 2.1e-7 |

### 1.3 C0 下 Test2206 / Test1965 与按题型分解

| 协议·子集 | AR1−S0 | AR1−A0 | AR1−A0fix | AR1−SkillOpt |
|---|---|---|---|---|
| 原·Test2206 (n=2206) | +94 (+4.26pp) p=6.4e-6 | +48 (+2.18pp) p=.023 | +22 (+1.00pp) p=.30 | −125 (−5.67pp) p=1.3e-9 |
| 原·Test1965 (n=1965) | +80 (+4.07pp) p=4.3e-5 | +26 (+1.32pp) p=.20 | +11 (+0.56pp) p=.60 | −116 (−5.91pp) p=2.5e-9 |
| **C0·Test2206** | **+112 (+5.08pp) p=1.7e-7** | +69 (+3.13pp) p=.0014 | +40 (+1.81pp) p=.064 | −97 (−4.40pp) p=6.3e-6 |
| **C0·Test1965** | **+97 (+4.94pp) p=1.4e-6** | +45 (+2.29pp) p=.030 | +27 (+1.37pp) p=.19 | −91 (−4.63pp) p=7.5e-6 |

| C0·题型 | n | AR1−S0 | AR1−A0 | AR1−A0fix | AR1−SkillOpt |
|---|---:|---|---|---|---|
| **stdin** | 2474 | 1725 vs 1605 → +120 (+4.85pp) p=2.7e-7 | +70 (+2.83pp) p=.003 | 1725 vs 1703 → **+22 (+0.89pp)** CI[−0.89,+2.63] p=.35 | 1724 vs 1885 → −161 (−6.51pp) p=2.0e-12 |
| **class-Solution** | 260 | 27 vs 5 → **+22 (+8.46pp)** p=2.7e-5 | 27 vs 1 → +26 p=3.0e-8 | 27 vs 3 → **+24 (+9.23pp)** CI[+5.38,+13.46] p=8.4e-6 | 27 vs 0 → +27 p=1.5e-8 |
| **fn_style** | 31 | 16 vs 16 → 0 | 16 vs 14 → +2 p=.73 | 16 vs 17 → **−1** p=1 | 16 vs 6 → +10 (+32.3pp) p=.013 |
| 合计 | 2765 | +142 | +98 | **+45** | −124 |

**C0 新增净增 +22（相对原协议的 AR1−A0fix +23 → +45）来自哪里**：全部来自 **class-Solution +24**（AR1 27 vs P 3；原协议下该题型是 +1），fn_style −1，stdin 不变（+22）。也就是说 C0 下 AR1 相对父本的增量是 `class +24 − fn −1`；**stdin 题上 AR1−P 仍只有 +22（+0.89pp，p=.35）**——与 Q1 原结论一致。AR1 相对 S0 的 C0 +142（原 +121）中 class 贡献 +22、stdin +120（不变）。

**敏感性（排除确认存在协议问题的题目）**：排除 13 道参考解不通过题（n=2752）：C0 AR1−S0 **+141**（+5.12pp p=4.2e-9）、AR1−A0fix **+43**（+1.56pp p=.072）、AR1−SkillOpt **−126**（−4.58pp p=1.3e-7）；仅排除 3 道缺库题（n=2762）：+142 / +43 / −125；排除全部 260 道 class（n=2505）：AR1−S0 +120、AR1−A0fix +21（p=.38）、AR1−SkillOpt −151。**结论对协议问题题目的处理不敏感**（`results_c0_sensitivity.json`、`tables/table_c0_sensitivity.tex`）。

---

## 2. 13 道参考解失败题审计（任务二；`results_ref_audit.json`）

| qid | 名称 | 题型 | 分类 | 证据 |
|---|---|---|---|---|
| 1213 | wordBreak | class | expected 错 | 参考解 True（`"leetcode"` = `"leet"+"code"`），expected false |
| 3424 | maxLength | class | expected 错 | 参考解 4（`["un","iq","ue"]`→"uniq"），expected 0 |
| 529 | minDeletionSize | class | expected 错 | 参考解 3（= 题面 Example 1 的 Output 3），expected 4 |
| 562 | atMostNGivenDigitSet | class | expected 错 | 参考解 20（LeetCode 902 样例），expected 84 |
| 6939 | isSolvable | class | expected 错 | 参考解 True（9567+1085=10652），expected false |
| 6539 | maxScoreWords | class | expected 错 | 参考解 23（独立暴力一致），expected 0 |
| 1123 | findReplaceString | class | expected 错 | 参考解 'eeebffff'（按题意），expected 'abcd' |
| 3131 | countBattleships | class | expected 错（数据还含尾部超维空行） | 参考解 2（棋盘上两艘船），expected 0 |
| 4730 | winnerSquareGame | class | 参考解类型错误 | 参考解返回 int 1，expected bool True（返回值语义正确、类型不符） |
| 5611 | maximalRectangle | class | harness 语义（D5 强制转换） | 参考解 `row[i]=='1'` 与 D5 把 `"1"` 转成 int 1 不兼容（无强制转换的环境下 1/2 对）；D5 本身同样如此 |
| 2473 | smallestDivisor | class | 环境缺失 | 参考解 `import numpy`（沙箱无） |
| 2063 | multiply | fn_style | 环境缺失 | 参考解 `import scipy`（沙箱无） |
| 6341 | almost_everywhere_zero | fn_style | 环境缺失 | 参考解 `import scipy`（沙箱无） |

- 8 道 expected 错（独立对照程序在 harness_v2 下返回与参考解相同、存储 expected 不同）、1 道参考解类型错、1 道 D5 语义对参考解（以及任何用字符串比较格子的解）不利、3 道缺 numpy/scipy 库。
- **未做任何人工修改模型程序计分为通过**；**未按个别模型输出定制规则**；291 题完整口径保留。敏感性口径见 §1.3。注意 5611 在 AR1 是 **2/2 通过**（AR1 写了 `str(row[i])` 兼容写法）——说明“模型比参考解更健壮”，不是规则滴水不漏。
- 官方 stdin 协议下这 13 题在 GLM 全臂均 0 通过（只看不判）；保留为“官方口径”的一部分，不改冻结分数。

---

## 3. 历史 Flash / Pro 收益精确分解（任务三；`results_flash_decomp.json`）

**Flash（D5 判题，Test2765，0 改动复算）**：

| 对比 | class-Solution (260) | fn_style (31) | stdin (2474) | 合计 (2765) |
|---|---:|---:|---:|---:|
| **Evolved(Arm1) − S0** | **+87**（132 vs 45，a_only 88 / b_only 1，p=2.9e-25） | **0**（26 vs 26） | **−13**（1919 vs 1932，p=.54） | **+74**（+2.68pp，p=8.0e-4） ✓ |
| **Evolved − SkillOpt** | **+104**（132 vs 28，p=2.6e-30） | **+4**（26 vs 22，p=.22） | **+13**（1919 vs 1906，p=.53） | **+121**（+4.38pp，p=3.3e-8） ✓ |
| **SkillOpt − S0**（反算） | **−17**（28 vs 45） | **−4**（22 vs 26） | **−26**（1906 vs 1932） | **−47**（−1.70pp，p=.019） ✓ |

（“others −13” = fn_style 0 + stdin −13；“others +17” = fn_style +4 + stdin +13；“others −30” = fn_style −4 + stdin −26。全部与 `data/flash2765_arms.csv` 逐题复算一致。）

**Pro**（两种口径各自独立报告，不混用）：
- **2672 三臂共同**（_recover_20261214）：S0 2130 / Evolved 2151 / SkillOpt 2080 → Evolved−SkillOpt +2.66pp；Evolved−S0 +0.79pp（p=.28）；S0−SkillOpt +1.87pp。按题型（三臂共同 qids）：Evolved−SkillOpt = class **+30**（149 vs 119）+ fn_style **+2**（23 vs 21）+ stdin **+39**（1979 vs 1940）= +71（两两 2689 口径 +75）；Evolved−S0 = class +7 + fn 0 + stdin +14 = +21。
- **2667 六臂共同**：GLM s0 1632 / GLM skillopt 1856 / GLM routed 1754 / Pro s0 2128 / Pro evolved 2149 / Pro skillopt 2079（GLM 三臂是 12-06 crossmodel 批次，不是 12-19 formal，不能与 formal 混用）。六臂下 Pro Evolved−S0 = +21、Pro Evolved−Pro SkillOpt = +70、Pro SkillOpt−Pro S0 = −49；与 2672 三臂方向一致。

**关于“不得根据历史 Test 失败记录反向生成技能知识”**：本轮全程只读历史分数/日志做统计，未从任何 Test 失败记录生成 skill/经验文本，也未修改任何冻结 skill 文件（`S0.md` 40c8886c…、`A0fix_final.md` e532394b…、`final_skill.md` 39bfe7c1… 哈希未变）。

---

## 4. Flash 统一算法实验预检（任务四；10 点核验）

### 4.1 规模与代价估算（按 GLM AR1 的同构流程与已有 token 账单推算）

GLM AR1 实测（`outputs/weekend_20261226/appsplus/cost.csv` 与 journals）：诊断 1 次（prompt 47.9k / comp 4.4k tokens，275s）、修订 1 次（52.3k / 1.3k，88s）、Gate337 337 次（633k / 330k，6.2h 墙钟）、Mini559 559 次（1.03M / 0.44M，7.6h）、正式 2765 题分两批（1965 次 + 559 次：4.69M / 2.15M，约 9.5h 墙钟）、P 对照 2765 次（约 4.97M / 2.87M）；合计约 **7.5k 次求解调用 + 2 次编辑调用**，全程 16.5h。

**Flash 新实验的成本选项**（T=0、K=1、max_tokens=16384，按 GLM 的 prompt 大小 ~2.5–4k token/题；Flash 的 completion 参照历史 DeepSeek-V4-Flash 在 LiveMath 上 ~15k tokens/题，但那是 k=3 的长输出；APPS-Plus 答题 mean ~800–1200 tokens 按 GLM 参照——建议按 2× 预留）：

| 方案 | 求解调用 | 编辑调用 | completion tokens（估） | prompt tokens（估） | 墙钟（8 并发，按 GLM 吞吐） |
|---|---:|---:|---:|---:|---|
| **A. 最小（推荐）：1 条新臂（A0fix-AR）** | ~5,200（train 2×70×4 + Gate337 + Mini559 + 2765 正式 + 父本对照 559） | 2 | ~12–25M | ~15–35M | **~12–18h**（T0→冻结+全量） |
| B. 四臂全跑（S0 / SkillOpt 复用历史、A0fix、AR 各新跑 2765 正式） | ~9,300（+2765 +2765，A0fix 生成可复用 GLM 审计代码 0 API） | ~2–6 | ~25–45M | ~30–70M | **~18–30h** |
| C. 完全重训四臂（最贵，不建议） | ~12,000+ | ~10+ | ~50–80M | ~60–100M | ~36–48h |

（Flash 历史 S0/SkillOpt/Arm1 的 D5 分数只能作“旧口径补充对照”，**不能**直接作新 C0 口径的 S0 基线；若新实验统一用 C0 协议，S0/SkillOpt 需在新口径下重跑 2765 各 1 次——约 5,530 次调用。故严格讲“四臂”= 新跑 S0 + SkillOpt + A0fix + AR，见方案 B。）

### 4.2 十项核验

1. **A0fix/AR 代码对 Flash 的最小改动范围**：`scripts/weekend_appsplus.py` + `weekend_appsplus_lib/prompting.py` + `weekend_appsplus_text.py` 是 GLM-5.2 专用（`MODEL = 'glm-5.2'`、`L.BASE_URL = aimp-glm/v1`、`L.load_credentials()` 读 `models_aimp.local.yaml`、`enable_thinking=False`、8 RPM 桶、故障退避由 `weekend_appsplus_controller.py` 管）。最小改动 = ① 把 `MODEL`/`BASE_URL`/transport 参数化（用 `scripts/skill_nonempty_flash.py` 的 `build()`/`make_transport()` 作为 Flash 传输（其 `route/body` 固定为专有网关 `aimpapi.midea.com/t-aigc/aimp-deepseek-v4-flash/v1`、wire model `deepseek_v4`、`temperature=0.0`、`stream=True`、`reasoning_effort='none'`，并拒绝 SSE 中出现 reasoning 内容；或改用 `llm-openai-api` + `thinking disabled`，二选一后写入 manifest）；或改用 `llm-openai-api` + `thinking disabled`，二选一后写入 manifest）；② 把 `judge()` 从 `S.evaluate_isolated`（纯 stdin）改成 **C0 判决器**（stdin 题：官方；291 道非 stdin 题：`harness_v2.eval_program` 语义）；③ 把 `read_skill(P_SKILL)` 等 GLM 资产指向 Flash 自己的父本/证据目录（新目录 `outputs/flash_.../`），任何 GLM skill 文本不得进入；④ 无其他机制改动（证据选取、诊断/修订提示词、Gate337、Mini559、冻结按 GLM 原样）。
2. **统一接口契约（train/generation/execution feedback/Gate/candidate selection/formal eval）**：
   - *generation*：`solver_payload(skill_text, item, role)` 输出 `{route, model, temperature=0, max_tokens=16384, thinking=off/`reasoning_effort=none`, messages:[system+skill_section, user=question+instruction]}`（Flash 的 system/user 模板需固定；GLM 版 `SOLVER_SYSTEM_TEMPLATE` 含“stdin/stdout”措辞，Flash 版必须中性化或明确支持 D5 题，见阻塞项②）。
   - *execution feedback*：`judge(item, content) → {hard, soft, pass_rate, reason, error_type, agent_ok, infra}`；C0 下对 291 道非 stdin 题先做 `harness_v2` 分类判决（`shape` → `class/fn` → fn-call），stdin 题走 `S.evaluate_isolated`；失败的明细（reason）进入训练证据的正规格式（只用来自 train 的证据）。
   - *Gate*：337 行（val 337 中 S0 参照）`net = rescues − regressions − uncertain`，`promoted = net > P_net or (net == P_net and len < P_len)`——Flash 实验必须有 **Flash 自己的父本 P_net 记录**（不能沿用 GLM P 的 +16）。
   - *candidate selection*：Gate promoted 且 Mini559 > P 的 Mini559（Flash 的 P 必须在新 C0 口径下新测一次，才能有比较基准）。
   - *formal eval*：冻结后先 Mini241（mini_verify）再 2765 的其余 2524（1965 先、559 正式 K=1 复测后），`test559rt` 是历史 dev 题不复用。
   - *隔离*：train 证据只来自 Flash 自己的训练轨迹；Test/Mini 题面不进入诊断/修订输入；候选文本哈希冻结后才读新分数。
3. **当前 C0 与历史 D5 的真实差异**：
   - **历史 D5 路由**（`tf_skill_optimizer_appsplus.py::_evaluate_d5`）：`stdin[0]` 经 `ast.literal_eval` 为 list 的题 → `_evaluate_fn_call`（**291 题**：260 class + 31 fn）；其余 2474 题走原生 stdin evaluator。D5 没有 chroot，prelude 只有 `typing(List, Dict, Set, Tuple, Optional) + heapq + collections` 少数名字，逐对子进程 6s。
   - **C0 = 官方 stdin（2474）+ harness_v2（291）**：harness_v2 复刻 D5 的参数/期望解码（`coerce_arg` / `expected_value` / `values_equal`），但注入更多标准名（collections/heapq/math/itertools/functools/bisect/json/...），chroot + nobody + seccomp 无网，逐对子进程 8s 超时。
   - 离散吻合度：`harness_v2` 对 GLM 官方 0/291 的 201 条重评中 class 27/260、fn 16/31；Flash 的 D5 是 `test_independent_results.json` 记录的 2077。**C0 与 D5 在“291 题是否走 fn-call”上完全一致**（`d5_route_n == 291` 校验通过，`results_preflight_fixtures.json`）；差异只在 harness 实现级（注入名字更多、超时 6s→8s、隔离更严、prelude 不同）。
4. **原生 SkillOpt 训练反馈协议 与 统一评测协议 的兼容性**：原生 SkillOpt（`skillopt/envs/appsplus`）的 rollout `_build_system/_build_user` 是 stdin/stdout 模板，evaluator `evaluate()` 纯 stdin——在 C0 下它的 291 题分数（class 0/260、fn 0/31）与旧 D5 的 28/22 不可比；**若新 Flash 实验把 SkillOpt 作为对照臂在 C0 口径下重跑**：只改判题器（把 291 题路由到 fn-call），不改 SkillOpt 的优化算法、提示词或 skill 文本（历史 best_skill 保持 sha a4f8518c…）——这属于“任务适配（judge harness）”，**不属于改变 SkillOpt 算法定义**；它的训练阶段（analyzer/merge 等）用 D5 还是 C0 是另一个问题：**建议 SkillOpt 臂的训练保持历史原始配置（D5）不复现训练，只把最终 best_skill 在新 C0 口径下重评**，避免 “SkillOpt 训练协议被改” 被误读。
5. **历史 Flash S0 / SkillOpt / Arm1 是否可复用及其依据**：
   - **S0（initial.md 40c8886c…，2003/2765 D5）**：技能文件仍在，可作“笛卡尔积之外的旧口径补充对照”，但**不可作 C0 主基线**（C0 下它的 291 题需重判；没有逐题回复文本→只能重跑）。
   - **SkillOpt best_skill（a4f8518c…，1956/2765 D5）**：同上；**可**在 C0 下重评（1 次 2765 调用），但“重评”= 新调用（0 调用不可行）。
   - **Arm1 技能（3683B md5 9cd6d602e4e6，2077/2765 D5）**：**可作为“历史强技能”在 C0 下重评一次的参照**（出现“历史 D5 强技能在新 C0 口径下是否仍强”的对照），但不可直接与新 A0fix-AR 臂混为一谈。
   - **不可复用**：2077/2003/1956 这些分数本身（D5 口径且无回复文本）；GLM 的任何 skill/evidence。
6. **模型版本、Thinking、推理预算、采样、判题、数据集**（必须写进预注册 manifest）：模型 `deepseek-v4-flash`（专有网关 wire model `deepseek_v4`，或共享网关 `llm-openai-api` 的 `deepseek-v4-flash`，**二者选一固定**）；Thinking **OFF**（`reasoning_effort='none'` / `thinking: disabled`；若走专有网关须校验 SSE 无 `reasoning_content`——`skill_nonempty_flash.py::receipt` 已做此检查）；求解 `temperature=0.0`、`max_tokens=16384`、K=1、stream=True；编辑（诊断/修订）`temperature=0.3`、max_tokens 8192–16384、一次调用、`finish_reason != length`；判题 = **C0**（stdin 2474 官方 + 291 harness_v2 语义），同一 evaluator 对所有臂；数据集 = `data/appsplus_seed42_boltonsplit/{train(785), val(395), test(2765)}` 与 `outputs/stage5_mini_benchmark/{mini_dev 559, mini_verify 241}`，gate337 用 GLM 那 337 行 qid（S0 参照改为 Flash S0 的同题 hard？——注意：Gate 的 S0 参照是 GLM S0 还是 Flash S0 必须事先定：AR 规则 `net = rescues_vs_S0 − regressions_vs_S0 − uncertain` 里的 S0 应为 **Flash 自己的 S0**（否则跨模型 S0 参照会混入模型差），这需要 Flash S0 在 gate337 上先测一次）。
7. **训练证据 / 候选选择 / 正式评测的隔离**：train 证据只取 Flash 自己在 train785 上的 parent/variant 执行记录（parent = Flash 自己的父本 skill），不含 GLM 证据/文本，不含 val/test/mini 的题目与分数；诊断/修订是两次独立 LLM 调用（与 GLM AR 同构）；Gate337 和 Mini559 只做接受/选择，不进入编辑输入；正式评测在冻结哈希写入 freeze 文件后才读。**不得**用历史 Test 失败记录生成技能。
8. **模型调用量 / tokens / 墙钟 / 共享资源**：见 §4.1；共享资源 = 8 并发（`APPS_WORKERS=8`，GLM 经验是 8 workers 限流下稳定）、一个专有网关（与 GLM 路由不同 endpoint 且按历史经验不共享配额；若走共享 `llm-openai-api` 则与 Pro 共用，需总控确认不撞数学线任务）、磁盘（journal sqlite 若干 GB）；**不需要 GPU**。
9. **若 Flash 历史胜出技能不能直接复用，最小必要重跑计划**：① 预注册 + manifest（模型/路由/协议/数据/预算上限）；② Flash S0 在 train785 上跑 1 次（≈785 调用）得到 Flash 的 S0 fail pool 与 gate337/mini 的 S0 参照；③ Flash A0fix（父本 P）在新 C0 口径下需要在 Flash 自身证据上训练得到——**若不做 A0fix 训练而直接让 A0fix-AR 从 S0 起步 2 轮演化**，则没有父本 P 的 gate/Mini 参照，AR 的接受规则（net > P_net）需预注册改为“相对 S0 参照”或“相对上一轮”；这是最省（~5.2k 调用）但改变 AR 定义的风险点，须总控明确；**保守做法**：先跑 Flash A0fix（≈3k 调用：train 2×70×4 + gate337 + mini559 + 含证据抽取）+ Flash A0fix-AR（≈5.2k 调用），共 ≈8.2k 调用/18–26h；④ 复用 Flash S0 的 2765 结果（新 C0 口径下 2765 调用）作基线，SkillOpt 臂在新 C0 口径下评 1 次 best_skill（2765 调用）作对照；⑤ 全部同一 C0 判决器、同一 Flash 路由/模型。
10. **历史 Test 暴露对论文结论的限制**：(a) Flash 历史 2077/2003/1956 与 GLM 的 12-19 formal 是**不同判题协议**（D5 vs official stdin）下的分数，不能放在同一张表里做“Flash 比 GLM 好”的结论——只能各自声明口径；(b) Flash Arm1 的技能是在 D5 口径下对 2765 题优化出来的（训练与评测都见过 Test 的接口特性），而 GLM AR1 是在 official stdin 下选的——**跨模型比较存在“协议-技能共适应”的混杂**，新 Flash 实验必须用统一 C0 口径重新训练和评测；(c) GLM 的 Mini559（AR1 dev 361）是历史 dev 题，新实验的 K=1 复测必须另起 arm 名（`AR1r` 式）且报告“开发/隐藏”分开；(d) 任何在 2765 上做过 gate/selection 的技能（包括旧的 2077）在论文中都标注为“选择后分数”或将隐藏集单独报告；(e) 历史 Test 题面/失败记录不得再用于任何 skill 生成。

### 4.3 建议的最小预注册要点（待总控批准后写定，这里只列，不执行）

- **臂**：新实验主臂 = `Flash-A0fix-AR`（1 条，Flash 自己从 S0→A0fix→AR，或直接 AR 的单轮变体——**必须二选一并写死**）；对照 = Flash S0（新 C0 口径）、Flash SkillOpt best_skill（新 C0 口径）、历史 Flash Arm1 技能（新 C0 口径，仅作补充）；GLM AR1 的 C0 分数（1768/2765）作为跨模型参照单独列。
- **协议**：C0（stdin 2474 官方 + 291 harness_v2）；冻结 harness_v2 文件 sha 与 13 题敏感性。
- **主表**：hard pass@1 配对 bootstrap 95% CI（10000 次 seed 42）+ 双侧精确 McNemar；分题型（stdin / class / fn）。
- **停止规则**：新实验不触发 C1/K=3/AR2；只做 K=1 单次全量；48h 截止（或 24h 硬截止）；执行顺序的降级承诺在预注册写定。
- **隔离**：不得读 GLM 的 `outputs/weekend_20261226/**/evidence|candidate*|final_skill.md` 作为输入；Flash 的证据输出目录独立。

---

## 5. 剩余阻塞项（建议启动前逐项关闭）

| # | 阻塞项 | 现状 | 最小动作 | 谁决定 |
|---|---|---|---|---|
| B1 | 预算与网关批准 | 0 新调用；本次预检未触碰任何 API | 批复 §4.1 方案 A/B 的调用量与 token 上限；确定专有网关 vs 共享网关（两者历史都用过） | 总控 |
| B2 | D5 题在 Flash 新 solver 模板下的呈现 | GLM 的 `SOLVER_SYSTEM_TEMPLATE` 写死 “stdin/stdout”。C0 下 291 道非 stdin 题若继续如此，模型多数写 stdin 程序 → `no Solution class`（GLM 的 AR1 27/260 已是上限参照） | 预注册里固定 Flash 的 system/user 模板：对 291 题显式给 `class Solution` 签名提示，或接受“与 GLM 相同的模板”——**这是实验定义的一部分，不是小改动** | 总控（本预检只列出选项） |
| B3 | `weekend_appsplus.py` 参数化 + Flash 传输 | 现文件 `MODEL='glm-5.2'` 硬编码、`judge=S.evaluate_isolated` 纯 stdin、`read_skill(P_SKILL)` 指向 GLM 资产 | ~10 行参数化 + 1 个 Flash transport（复用 `skill_nonempty_flash.py::make_transport`（其断言 temperature=0.0 与 GLM 编辑 temp 0.3 冲突，需为编辑调用单独的参数化，或走 `llm-openai-api` 路径）+ `judge` 换 C0 判决器；离线单测用 `preflight_fixtures.py` 的合成 fixture（已有 3 个通过样例） | 执行（本轮未改任何生产脚本） |
| B4 | Flash 父本（P）与 S0 的参照数值 | GLM 的 Gate337 参照（P 223/337、net +16；S0 207/337）不适用 Flash | 新实验第一步：Flash S0 跑 train785（~785 调用）得到自己的 fail pool 及 gate337/mini 的 S0 参照；Flash A0fix 父本的 gate/net 需 Flash 自己训练得到（或预注册采用“AR 直接从 S0 起 2 轮”） | 总控定臂 |
| B5 | 13 题协议问题题目的处置 | 已在报告中单列并做了敏感性（结论不变）；未改数据 | 预注册里写死“保留 2765 全量 + 排除 13 题敏感性双报”；数据层修复留待后续版本（不在本次实验改） | 总控确认 |

**是否建议启动**：**建议启动（方案 A，Flash 单臂 A0fix-AR + 新口径基线的 1-arm 最小预检）**。它是 0 新机制、代码 90% 可复用、判题器已验证、成本 5.2k–8k 次调用/12–18h 墙钟的实验；**在 B1–B4 关闭之前不启动**（B2 尤其影响 291 题是否重新不可解的结构性结果）。若总控只批“0 阻塞项中的 B1 草案”，则本轮就此停止，等待正式启动方案。

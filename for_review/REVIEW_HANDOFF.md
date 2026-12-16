# REVIEW_HANDOFF.md — for_review 交付包二审交接书

> 读者：ChatGPT（第二轮独立审阅）。写出者：Claude Code（本次会话）。日期：2026-12-16。
> **本文件是二审的唯一入口。** 它自包含地复述全部关键事实；细节文件路径均已给出，可对照核验。
> **状态声明：本次形成的是"候选冻结快照"，不宣布最终验收通过——是否宣布打包完成由 ChatGPT 二轮审阅后决定。**
> 本次会话 **0 次真实 API 调用**、未启动/未中断任何实验、未改核心算法或冻结协议、未删除任何原始历史证据、未用最新源码冒充历史运行代码。

---

## 1. 交付快照

| 项 | 值 |
|---|---|
| 仓库 | `/data/zhuldz/lunwen`（git） |
| 分支 | `evolver-v2-evidence-anchored` |
| 基点 commit | `accf3c3`（"chore: 移除 for_review_aime_standalone 包 + 归档旧版 for_review；补 thinking 四模型核验记录"） |
| 包目录 | `for_review/` |
| README 快照时刻 | 2026-12-16 **10:03 CST** |
| 本次审计时刻 | 2026-12-16 **11:30 CST** |
| 规模 | 147 MB，7022 文件，185 个 `.py`（其中 `code/` 下 161 个） |
| 基点工作树 | 相对 `accf3c3` 有未提交改动；候选冻结 commit 记录于 §12 |
| 语言/环境 | Python 3，`-I` 隔离模式运行离线核验；无需 API/权重 |

### 1.1 顶层结构

```
for_review/
├── README.md                 ← 主入口（研究章程 §3.1–§3.6）
├── RESEARCH_STATUS.md        ← 按 RQ1–RQ8 组织的问题状态
├── OPEN_QUESTIONS.md         ← 算法反思/冗余机制/成本/新假设
├── ONE_MONTH_PLAN.md         ← 一个月研究规划（Day1–30）
├── CASE_STUDIES.md           ← 4 个单 run 深挖案例
├── MANIFEST.json             ← 34 实验清单（31 in-scope + 3 AIME excluded）+ 3 撤回 + skill 哈希
├── SECURITY_NOTES.md         ← 凭据/路径审计
├── REVIEW_HANDOFF.md         ← 本文件
├── ALGORITHM_MATH.md         ← 数学线算法逐行（file:line）
├── ALGORITHM_APPSPLUS.md     ← 代码线算法逐行
├── code/                     ← 最新源码副本（161 py）
├── results/                  ← 正式实验原始产物（逐题 cache/配对报告）
├── paper_results/            ← 论文精选 skill 全文 + 旧证据总表（含更正记录）
├── skills/                   ← S₀/G₁/G₃/G₄/LEAF1/LEAF2 + 38 blobs + SkillOpt skill
├── verify/                   ← 两个离线核验脚本 + 构建脚本
├── process_evidence/         ← 根因分析/issue 原文
├── configs/ archive/ versions/ running_experiments/ docs/
```

### 1.2 完整性范围（实测，非声称）

| 核验 | 命令 | 实测结果 |
|---|---|---|
| 统计复算 + 树血统 + 配对 | `python3 verify/verify_offline.py` | **28 passed / 0 failed** |
| 完整性/符号链接/绝对路径/敏感信息 | `python3 -I verify/offline_check.py` | **29 PASS / 0 FAIL / 1 SKIP**（SKIP=SEC3：63 处 `/data/zhuldz` 硬编码需运行时调整） |

- 两脚本均 `PKG = Path(__file__).resolve().parent.parent`，纯包内相对路径，不读原仓库。
- **能力边界（诚实）**：源码可读 ✅ / 统计可复算 ✅ / 完整算法可运行 ❌（需 API+权重）/ 端到端复现 ❌（本轮 0 API）。→ `SECURITY_NOTES.md`

### 1.3 工作树状态（见 §10 交付风险）

- 提交的 `accf3c3` 之上，`for_review/` 有大量**未提交**改动与新增文件（这正是本次候选快照的内容）。
- 同时工作树含**不属于本任务的并发产物**（用户同日 Stage 5 离线准备，见 §10.2）；其**文档级稳定部分**已只读快照到 `progress/stage5_appsplus_20261216/`，**在途脚本/外部 memory 不并入、不进实验索引**。

---

## 2. 本次会话实际做了什么

### 2.1 读取/核对（只读，不出结论）
逐文件读取并交叉核对：README、RESEARCH_STATUS、OPEN_QUESTIONS、ONE_MONTH_PLAN、CASE_STUDIES、ALGORITHM_MATH、ALGORITHM_APPSPLUS、MANIFEST、SECURITY_NOTES、sessions 更正表、两份 verify 脚本，以及 `results/` 下全部逐题 cache 与配对报告，并对以下数字**从原始 cache 现场复算**（不是抄表）：

| 复算项 | 原始文件 | 实测 |
|---|---|---|
| GLM S₀ | `glm-5.2/test_s0_cache.json` | 1647/2765 = 0.5957 |
| GLM Soft | `glm-5.2/soft_test_cache.json` | 1640/2765 = 0.5931 |
| GLM Routed | `glm-5.2/routed/arm_skillopt_test_cache.json` | 1775/2761 = 0.6429（旧交接书笔误 1745，已改正；见 README §3.3.2 计数复核） |
| GLM SkillOpt(真) | `glm-5.2/skillopt_test/arm_skillopt_test_cache.json` | 1889/2752 = 0.6864 |
| Pro S₀ / SkillOpt / Evolver | `deepseek-v4-pro/formal_test/_recover_20261214/*` | 0.7952 / 0.7707 / 0.8028（Evolver arm 实际 skill = `skill_iter3.md` 3525B，源码 `deepseek-v4-pro/formal_test/evolved_arm_skill/skill_iter3.md`） |
| Flash Evolver vs S₀ | `flash/flash_baseline/flash_audit.json` | 2003→2077 = **+2.676pp**, p=8.0e-4 |
| Flash Evolver vs SkillOpt | 同上 | 1956→2077 = **+4.376pp**, p=3.3e-8 |
| Flash 静态 SkillOpt vs S₀ | `flash/appsplus_static_s0_2765/run_summary.json` | S₀ 0.7244 vs SkillOpt 0.7074（**SkillOpt 更低**） |
| LiveMath 共享基线 | `livemath_v32/common_paired/SUMMARY.json` | S₀ k3=0.3396；各 skill k3 CI 见 §5 |

### 2.2 修改（及其理由）
| 文件 | 改动 | 理由 |
|---|---|---|
| `README.md` | 全量重写为研究章程（§3.1–§3.6，485 行） | 原 README 是流水账式旧总表，无法作为二审入口；内容按用户 §III 规格组织 |
| `README.md` L406 | `23 PASS + 1 known-skip` → **`29 PASS / 0 FAIL / 1 SKIP`** | 旧计数来自脚本早期版本，**本次实跑为 29**；已核实 |
| `RESEARCH_STATUS.md` | GLM 四臂拆分（注①）、Flash/Pro 口径更正 | 旧"Routed>SkillOpt"源于 Soft 误标，撤销 |
| `OPEN_QUESTIONS.md` | 机制是否有效逐一标证据等级 | 明确"未证"机制 |
| `MANIFEST.json` | 34 实验（31 in-scope + 3 AIME excluded）+ 3 撤回 + skill 哈希 | 可机器核对的清单 |
| `paper_results/README.md` | 顶部加"旧快照/已更正"标注并逐项列前后差异 | 保留历史证据、不删原始 |
| `skills/skillopt_p0d_785ad8170f2a.md` | 复制 `best_skill.md` 全文（md5 785ad8170f2a） | 原仅存不可复现的 `cand_md5 94031ea359d` |
| `verify/` | `verify_offline.py`、`offline_check.py`、`make_glm_paired.py`、`build_manifest.py` | 给二审一套可复算的工具 |
| `docs/session_20261216_corrections_and_handoff.md` | 9 行前后更正表 | 留痕 |

### 2.3 验证性 vs 读现存（区分）
- **本次亲自复算并 PASS**：§2.1 全部 rep。§1.2 两脚本（27/27、29/0/1）。
- **本次仅读取、未重跑**（因需 API/权重或原始 response 不在包内）：Run A–F 的原始运行、GLM/Pro/Flash 的生成过程、SkillOpt 训练、AIME、Thinking 三臂（见 §10.1）。

---

## 3. 实验全景

> 口径铁律：**test106 ≠ select71 ≠ APPS-Plus test2765**；**V3.2 ≠ GLM-5.2 ≠ Pro ≠ Flash**。每行标口径。

### 3.1 数学线 LiveMath × DeepSeek-V3.2（test106, k=3, paired vs S₀）

**单基线表**（README §3.3.1）

| 方法/Run | pass | Δ(pp) | 95% CI 下界 | 性质 | verdict |
|---|---|---|---|---|---|
| S₀ (68571cb2a6) | 0.3680 | — | — | 基线 | — |
| Run A | 0.4057 | +3.77 | −1.57 | 正式 | 不显著 |
| **Run B** | 0.4025 | **+6.60** | **+1.26** | 正式 | **显著** |
| Run D | 0.3774 | +2.52 | −2.20 | 正式 | 不显著 |
| **Run E 原版** | 0.4151 | **+6.92** | **+0.94** | 正式 | **显著**（预算超限 1752 次） |
| **SkillOpt P0-D** | 0.4214 | **+7.23** | **+0.63** | 正式（结果已入包） | **显著**（最高点估计，~1,481–1,725 calls） |
| G₁ (987b) | 0.3805 | +3.14 | −2.52 | 正式 | 不显著 |
| **G₃ (d60b)** | 0.3994 | **+5.66** | **+0.63** | 正式 | **显著** |
| G₄ (cbab, 终点) | 0.3522 | +0.94 | −4.40 | 正式 | 不显著 |
| **LEAF1 (89c7)** | 0.4025 | **+5.66** | **+0.31** | 叶晋升 | **显著**（回顾测） |
| **LEAF2 (0c05)** | 0.3962 | **+8.18** | **+3.46** | 叶晋升 | **显著**（⚠️回顾择优） |
| Run F 终局 (Best=LEAF2) | 0.3192 (select71) | +9.39 (select71) | +3.76 | select71 | 0 晋升, test106_used=False |

**基线口径限定（2026-12-16 复核）**：上表"S₀ 0.3680"**不是**上述 midL2 评测实际使用的基线，而是由 Run A 点估反推（memory/livemath-fullrun-launched-20261126.md:103："0.4057 − 3.77"）。各 midL2 实验的**隐含 S₀ 互不相同**——由 `ΔL2 = mean_pass − delta` 反推：G₁ 0.3491、G₃ 0.3428、LEAF1 0.3459、LEAF2 0.3145、G₄ 0.3428。因此 **Δ 不能跨实验逐题拼接**，且"单一 0.3680 基线"仅作展示，不是同一配对批次。

**共享基线配对（README §3.3.1，同批 S₀ k3=0.3396）**：G₁/G₃/LEAF1/LEAF2/G₄ 两两 **CI 全跨 0** → "LEAF2 最好"**不被支持**。单基线显著性对基线选择敏感。⚠️ **k1 vs k3 重评方差高**：`common_paired/SUMMARY.json` 的 k1 块（复现单基线表）与 k3 块（fresh 采样，非与 S₀ 共用；builder `scripts/livemath_common_paired_eval.py:119`）对同一 skill 给出不同 Δ（如 LEAF2 k1 +4.72 / k3 +5.66，S₀ k3_mean 0.3396 vs 单基线 0.3680）。→ **n=106 不足以"证明等效"**；跨方法（如 LiveMath-Evolver vs SkillOpt）**不能**由各自相对 S₀ 的 CI 推出等效——须直接配对证据，而当前**无直接配对对比** → 只能说"无可证优势、也无直接配对证据"。

**meta/non-meta 拆分（离线可复算）**：四条 v2 skill 增益**均集中在 meta 子集**（meta46 强显著），**non-meta60 CI 全跨 0**（G₃/LEAF1/LEAF2 点估 +0.6~+3.3，G₁ 略负）。→ "推理能力"信号在非 meta 上**未证**。

### 3.2 代码线 APPS-Plus（test≈2765, hard pass, McNemar exact + bootstrap 5000 seed42）

**GLM-5.2 四臂**（README §3.3.2）

| 臂 | hard_rate | Δ vs S₀(pp) | p |
|---|---|---|---|
| S₀ | 0.5957 (1647/2765) | — | — |
| Soft | 0.5931 (1640/2765) | −0.25 | 0.80 n.s. |
| Routed | 0.6429 (1775/2761) | +4.67 [+3.04,+6.37] | 4.6e-8 |
| **SkillOpt(真)** | **0.6864 (1889/2752)** | **+8.83 [+7.12,+10.61]** | 6.6e-24 |
| Routed vs SkillOpt | — | **−4.22 [−5.93,−2.51]** | 1.7e-6 |

排序：**SkillOpt(.686) > Routed(.645) > S₀(.596) ≈ Soft(.593)**。证据 `glm-5.2/glm_all_pairs.json`。

**DeepSeek-V4-Pro 三臂**（common-valid）

| 臂 | 配对 rate |
|---|---|
| S₀ | 0.7972 |
| Evolver | 0.8051 |
| SkillOpt | 0.7751 |

| 配对 | Δ | CI | p | n | verdict |
|---|---|---|---|---|---|
| **Evolver vs SkillOpt** | **+2.79** | [+1.38,+4.20] | 1.5e-4 | 2689 | **strong** |
| Evolver vs S₀ | +0.79 | [−0.52,+2.13] | 0.28 | 2673 | n.s. |
| SkillOpt vs S₀ | **−1.82** | [−3.27,−0.37] | 0.0146 | 2688 | **显著↓**（169救/218退） |

排序：**Evolver(.805) ≈ S₀(.797) > SkillOpt(.777)**。⚠️ 上表每行是**各自两两共同集**（n=2689/2673/2688，不可直接相减）；**+2.79 是 Evolver-vs-SkillOpt 两两集 n=2689 值**，三臂共同集 n=2672 上为 **+2.66pp**（S₀ 2130/Evolver 2151/SkillOpt 2080），详见 README §3.3.3。`deepseek-v4-pro/rq3c_paired_report.json` 为 BLOCKED（缺 71 题，Issue #122）**勿引用**；以 `deepseek-v4-pro/formal_test/_recover_20261214/` 复算为准。

**Flash（thinking-off）**（README §3.3.4）

| 比较 | 口径 | Δ | p |
|---|---|---|---|
| Evolver arm1 vs S₀ | test2765 | **+2.68** (2003→2077) | 8.0e-4 |
| Evolver arm1 vs SkillOpt | test2765 | +4.38 (1956→2077) | 3.3e-8 |
| SkillOpt vs S₀（静态全量） | test2765 | S₀ 0.7244 > SkillOpt 0.7074 | SkillOpt **更低** |
| SkillOpt（capped 子集） | env_num300 / val-S₀ n=100 | pass 0.7033 | **不可比**（val100 基线，非 test2765） |

→ Flash 全量下 **SkillOpt ≤ S₀**；Evolver>SkillOpt 是"SkillOpt 有害"而非"Evolver 强"。

### 3.3 AIME（跨年 held-out）— ⚠️ 交付口径外（旁注）

> 本次交付口径为 LiveMathBench + APPS-Plus；AIME 实验/结果/文档已移出审查焦点，原资产保留于仓库与包内（未删除）。下列数字仅作旁注，不作为结论依据。见 `EXCLUDED.json`。

| 年份 | Δ(pp) | 状态 |
|---|---|---|
| AIME24 | +0.100 | CI>0 显著（本轮无原始数据，仅周报，**不在包内**） |
| AIME25 held-out | +0.019 | per-seed CI 不跨零 |
| AIME26 held-out | +0.026 | per-seed CI 不跨零 |

### 3.4 Thinking 线（可用性 + 三臂基础设施，12-15/16）

| 实验 | 结果 | 状态 |
|---|---|---|
| Flash S₀ V4.1 Thinking（select71, k5, 32K） | mean 0.2366, 26 截断 | 完成 |
| V3.2 thinking 6 题门禁 | 5 stop/1 length, 2/6 对 | 完成 |
| GLM NB S₀ 65 题 | pass 0.169 | 完成 |
| **V3.2 S₀ 臂 65 题** | hard pass **15/65≈0.231** | ✅ 已算完，产物在包内 `results/thinking_3arm/v32_s0_65q_20261215/s0_results.jsonl`（与原始逐字节一致；完整 requests.jsonl 仍留原仓库），MANIFEST 标 `completed` |
| V3.2 Evolver smoke2 | 1105 req, 1026 trunc, 0 晋升 | 已结束，best=S₀ |
| GLM-5.2 NB v2-full | iter1 4 候选后中断 | **放弃**（abandoned，用户决定不重跑） |
| `flash_protocol_20261215/{A,B,C,D}` | 4 协议单题请求/响应留档 | metadata + request/response 在包内 |

根因结论：**"Thinking 不可用" = 字段写法 bug**（GLM `enable_thinking` / Flash `chat_template_kwargs.thinking` 被静默忽略；正确是 `thinking.type` + 强制流式）+ **非流式**，非模型行为。

### 3.5 算法版本（真实运行的是哪个）
| 版本 | 代码 | 用于 |
|---|---|---|
| Original（单链 K-patch 累积） | `code/math/skill_evolver_math_original.py` | Run E 原版 +6.92 |
| E 版（含 prune/merge_prune） | `code/math/skill_evolver_math_e.py` | v2_full 部分 run |
| **Redesign / facet 树** | `code/math/skill_evolver_math_f.py`（Run F = `runf_lib/skill_evolver_math_f.py`，commit cabf910 派生） | G₁/G₃/G₄/LEAF1/LEAF2、Run F |
| SkillOpt（数学） | `code/math/tf_skill_optimizer_math.py` | SkillOpt P0-D +7.23 |
| **APPS-Plus evolver** | `code/appsplus/tf_skill_optimizer_appsplus.py`（2529 行） | GLM/Pro/Flash code 臂 |
| GLM 原始 Net 三轮 | `outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501/` | GLM Net（历史经验链审计源） |

### 3.6 状态总览（MANIFEST.json）
34 实验 = 33 completed（含 V3.2 S₀ 65 题，产物已入包）+ 1 abandoned（GLM NB v2-full）；分线 math/livemath 15、code/appsplus 12、thinking 4、math/aime 3（**3 条 AIME 标记 scope=excluded，交付口径外，原资产保留未删**）。**3 项撤回**：① GLM Routed>SkillOpt；② Flash Thinking 全截断=推理长；③ LEAF2 最好。

---

## 4. 算法核心与真实执行流

### 4.1 统一流水线
```
evolver ──产出──> skill(system prompt) ──喂给──> 推理模型 ──评测(pass rate + bootstrap CI)──> 反馈 ──> 下一轮进化
```
（见 README §3.2；数学线 facet 树、代码线 SkillOpt 式整段重写，共享同一"门控接受"骨架。）

### 4.2 数学线真实执行流（`_run_facet_tree`，ALGORITHM_MATH.md §1–§5）
1. `facet_axes` 分 4 轴（OC/TP/HY/最终答案冻结），冻结轴 → 3 活跃分支；`facet_decompose` 把 S₀ 按 `##` 切成 slots。
2. 候选算子：**只有 facet_edit 产出被评估的候选**；expand/overlay/crossover 在本周期 0 采纳（crossover 被 donor `val_ci>0` 结构性封死）。
3. `paired_rescore`：与同批 parent 配对，bootstrap CI。
4. 门控：`delta>0 AND ci_lower>0 AND coverage≥1.0`（叶）；全局 TREE-BEST vs 锁定 G。**Run F 12/12 KEEP-PARENT**（n=71/k=3 统计分辨率不足，非 bug）。
5. Global Inherit：非目标轴从 best_node 缝回（**缝合非增长**，无消融）。
6. 持久化 Evolution Tree：旁路记录（commit `cabf910` 系），V1–V7 工程层 PASS，算法层无验收。

### 4.3 代码线真实执行流（`tf_skill_optimizer_appsplus.py`）
- SkillOpt 式整段重写 + 贪心接受（`new_delta >= best_val_delta`，**无 CI**）。
- 三门：Net（rescue−regress）/ Soft（全有效对 mean delta）/ Routed（S₀-fail 救回，S₀-pass 复用 cache）。
- **代码确认**：Routed 对回归**结构性盲目**（S₀-pass 题复用 cache 不调候选，L1030/L1055）。

### 4.4 无法在包内确认的实现问题（如实标注）
| 问题 | 状态 |
|---|---|
| Resume 模式 | run_f.py 无独立实现，降级为 Fork（不恢复叶态/Archive/随机态） |
| `select_exclude_train` 在 Run F | flag 可用（L4675 生效），但 **Run F argv 未传** → 选评集含 18 训练题（口径不纯） |
| B7–B11 晋升语义 / 主循环 | 仅 helper 有回归测试，**主循环未独立回归测试** |
| Prune | Run F 基底（非 E）无该函数 |
| `7ee64290ce` 案例 | `cumulative_calls: null`、`per_item_delta` 部分不可恢复 → **证据边界保留**（初始 val_ci +0.0047 与终局 select71 0.2535 是两个阶段两套测集，不得合并成"更优/更差"） |

---

## 5. 当前结果与论文可用证据

### 5.1 可写进论文（强/中证据）
1. **训练-free skill 进化能显著 > S₀**：math（Run B +6.60 / Run E +6.92 / G₃/LEAF1/LEAF2）；code（GLM SkillOpt +8.83、Routed +4.67；Flash Evolver +2.68）。[强]
2. **Pro 上 Evolver 显著 > SkillOpt（+2.79 两两 n=2689 / +2.66 三臂 n=2672, p=1.5e-4）**，但仅持平 S₀。[强比较，弱绝对]
3. **Routed 门控对回归结构性盲目**（代码 + 配对证据）。[强]
4. **Thinking 不可用 = 字段 bug**。[强]
5. **复杂机制（expand/overlay/crossover/树）本周期无贡献**（0 采纳/0 pass/结构封死）。[强，但为"本周期/本设置"负结果]

### 5.2 仅描述性 / 不可作统计主张
- "叶优于全局"（LEAF2 优、G₄ 退）：单基线支持，**共享基线后 CI 跨 0** → 统计不成立。
- "LEAF2 最好"：**不支持**。
- 全局晋升损害泛化（Observed）：描述性，g_lock bug 干扰未排除。

### 5.3 撤回（已作废，勿引用）
- GLM Routed > SkillOpt（Soft 误标）。
- Flash Thinking 全截断=推理长。
- LEAF2 最好。

### 5.4 论文核心叙事（诚实版）
"能显著超 S₀，且在部分设置上显著超 SkillOpt；但**机制复杂度没有换来效果**（真正起作用的是'在累积 skill 上做局部 patch + 贪心/CI 接受'这一最小核心），**跨模型没收敛**（GLM SkillOpt 最强 / Pro Evolver≥S₀>SkillOpt / Flash SkillOpt<S₀）。"

---

## 6. 核心痛点（完整，不回避）

**P1 统计分辨率不足（n=71, k=3）** — 最根本。CI 门控在此分辨率下几乎必然 KEEP；Run F 12/12 KEEP-PARENT；共享基线后各 skill 无法区分。**算法正确执行，问题在样本与效应量。**

**P2 候选生成多样性极窄** — Run F 12 候选是对 LEAF2 上同一几个 TP/OC bullet 的改写/换序，语义空间极窄（`skills/evolution_tree_blobs/` 可见）。候选边际效应量 < 统计分辨率。

**P3 Routed 的"虚假收益"** — Routed S₀-pass 回归率 12.9%（212/1646），GLM +4.67 可能主要来自**不计算回归**，而非真实救回。三门系统分歧。

**P4 机制冗余/失效** — expand（delta<0）、overlay（noop）、crossover（结构性封死）、strengthen（OFF，被 expand 抢先）、prune（仅 E 版）→ 本周期 **0 实质贡献**；持久化树/Global Inherit 仅工程验证、无性能贡献。

**P5 成本-收益倒挂** — SkillOpt ~0.20–0.24 calls/pp（1,481–1,725 calls +7.23；下限 1,481=训练 845+L2 636，见 README §3.3.1 成本注）；Original 6.5 calls/pp（44,917 +6.92）；Redesign 40,250 calls +0.94（269 calls/pp）。**Evolver 多轴多候选的开销大量花在 0 采纳的算子上。**

**P6 增益锁在 meta（LiveMath）** — 四条 v2 skill 增益集中在 meta46，non-meta60 CI 全跨 0 → "推理能力"信号未证。

**P7 跨模型不一致** — 三模型三种排序（GLM/Pro/Flash），无统一结论；方法效果高度依赖模型基线。

**P8 口径/工程债** — `select_exclude_train` Run F 未启用（选评集含 18 训练题）；Pro `rq3c_paired_report.json` BLOCKED；部分历史 run 仅周报不在包；`7ee64290ce` 字段不可恢复。**CLAUDE.md Issue #28a–#28h、#146、#151、#152 仍有待修项（静默截断三处等）。**

---

## 7. 一个月研究规划（完整，研究建议，不授权启动实验）

**唯一最重要的算法问题**：最小核心（单链局部 patch + 贪心/CI 接受）在**等预算**下是否足以达到或超过复杂进化器与 SkillOpt？
**最能区分实验**：test106 上 Minimal vs Original vs SkillOpt **等预算三臂**（回退两臂 Minimal vs SkillOpt）。

| 优先级 | 项 | 内容 | 预算 |
|---|---|---|---|
| P0-1 | 最小 Evolver 等预算对照 | 关 expand/overlay/crossover/树，只留 patch + 慢更新 + 当前 G 参考；math select71 + test106 | 需 API（规划） |
| P0-2 | meta/non-meta 再分析 | 从现有 cache 离线复算，补 non-meta 显著性的边界 | **0 API**（已做） |
| P0-3 | 论文证据表 | 按口径逐行、不可比单列 | 0 API |
| P0-4 | 交接书修订 | 本文件 | 0 API |
| P1-1 | 同 skill 跨模型平移 | 固定同一 skill 在多模型评（已验证 S₀/LEAF2/SkillOpt） | 部分需 API |
| P1-2 | 效应量-门控模拟 | 模拟 n=71/k=3 下门控的接受率 vs 真效应量 | 0 API |
| P1-3 | 候选多样性度量 | 现有树 blobs 去重叠度 | 0 API |
| P2 | **放弃清单** | expand/overlay/crossover、Run F 树扩张、GLM NB、GLM>SkillOpt、统一 math/code 叙事、AIME24 复现、本轮新 API 长跑 | — |

**四周路线（4.3）**：W1 0-API 证据/meta → W2 最小 evolver + smoke → W3 ~15k–30k calls（**仅建议，非授权**）→ W4 跨模型/统计/写作。
**决策分支（4.4）**：若 Minimal≈Original≈SkillOpt → 主张"最小核心即足够"；若 Original 显著优 → 机制仍有价值，需定位哪个；若 SkillOpt 显著优 → 承认强基线整段重写更有效，论文转向"何时/为何 SkillOpt 更强"。

---

## 8. 对 ChatGPT 既往建议的逐条回应

> 既往建议由本会话起点确立的规格与 Gemini 审查意见构成；逐条给状态并绑定真实文件/执行。

| # | 既往建议 | 状态 | 真实依据 |
|---|---|---|---|
| 1 | README 作研究章程，含背景/核心问题/算法/全表/分层结论/痛点/反思 | **COMPLETE** | `README.md` §3.1–§3.6，485 行 |
| 2 | 所有结果表标注口径、不可比单列 | **COMPLETE** | §3.3 每表标口径；§3.3.7 单列不可比 |
| 3 | 解决 Flash SkillOpt/S₀ 口径矛盾 | **COMPLETE** | 全量 2765 配对（`flash_audit.json`）+ cap-300 标 val100 不可比（§3.3.4） |
| 4 | 更正 GLM "Routed>SkillOpt" | **COMPLETE** | 四臂拆分（`glm_all_pairs.json`），撤回记录（MANIFEST #1） |
| 5 | meta/non-meta 拆分（Gemini 建议"增益锁 meta"） | **COMPLETE** | `common_paired` 离线复算，non-meta CI 全跨 0（§3.3.1） |
| 6 | 保留 7ee64290ce 证据边界，不合并两阶段 | **COMPLETE** | README §3.5、ALGORITHM_MATH §9；`cumulative_calls:null` 标注 |
| 7 | 不以后来结果反推历史门控决策 | **COMPLETE** | 全程区分 train-time eval vs 事后复测（如 select71 vs test106） |
| 8 | 痛点 sub-directions A–G + 3–5 核心痛点 | **COMPLETE** | §3.5（本文件 §6 为 FULL 版） |
| 9 | 一个月规划 + 决策分支 | **COMPLETE** | `ONE_MONTH_PLAN.md`、本文件 §7 |
| 10 | 离线可复算核验脚本 | **COMPLETE** | `verify_offline.py` 27/27、`offline_check.py` 29/0/1 |
| 11 | 凭据/SECURITY 审计 | **COMPLETE** | `SECURITY_NOTES.md`，SEC1/2 PASS，SEC3 SKIP（63 硬编码） |
| 12 | 提供可复现 skill 全文（非仅 cand_md5） | **COMPLETE** | `skills/skillopt_p0d_785ad8170f2a.md`（md5 785ad8170f2a） |
| 13 | MANIFEST 实验清单 + 撤回 | **COMPLETE** | `MANIFEST.json`（34 + 3） |
| 14 | 结束所有"运行中"描述 | **COMPLETE** | README §7；12-16 无实验进程在跑（V3.2 S₀ 已结束、Evolver smoke 已结束、GLM NB 放弃、Pro evolver 未完成） |
| 15 | 解决 README verify 计数陈旧 | **COMPLETE** | 本次改 23→29（实跑确认），§1.2 |
| 16 | AIME24 +0.100 入包 | **NOT DONE / 不可完成** | 原始数据本轮不在包、证据缺失；标"历史，证据缺失"（§3.5） |
| 17 | Run F 选评集剔除训练题重测 | **NOT DONE** | 需重跑（API）；仅记录 flag 未传（§4.4） |
| 18 | V3.2 S₀ 65 题产物入包 | **DONE** | `s0_results.jsonl` 已复制入包（与原始逐字节一致，未改数据）；manifest/summary 去路径化；完整 requests.jsonl 仍留原仓库，MANIFEST 标 `completed` |
| 19 | 最小 Evolver 受控对照实验 | **NOT DONE（本轮不授权）** | 规划为 P0-1，需 API；本会话 0 API |
| 20 | 根系追踪 thinking 在部署侧是否真生效 | **UNVERIFIABLE** | 客户端不可见，需部署方核验（RQ7 尚待验证） |

---

## 9. 最终核验结果（真实输出）

```
$ python3 verify/verify_offline.py
  ✅ PASS 4c. Run F candidates (n00033+) share fork parent: {'n00032_0c05cbd8a8'}
  28 passed, 0 failed, out of 28 checks

$ python3 -I verify/offline_check.py
  ✅ SEC1 密钥 — 无明文 msk-key
  ✅ SEC2 符号链接 — 无指向包外的 symlink
  ⏭️ SEC3 绝对路径 — 63 处 /data/zhuldz 硬编码 (config _base_ 等已知, 需运行时调整)
  ==================================================
  ✅ 通过 29 | ❌ 失败 0 | ⏭️ 跳过 1
  [F] 端到端实验复现: 不可用 (需 API + 模型权重, 本包不含)
```

**解释**：
- 两脚本均在 **`-I` 隔离环境**下运行、纯包内相对路径，**不读原仓库**。
- **SEC3 SKIP 是已知项**：63 处绝对路径是 config `_base_` 等已知配置，运行前需改为相对/环境变量；已逐条知悉，非隐藏失败。
- **端到端复现不可用**：需真实 API + 模型权重，本包不含 → 这是**能力边界而非失败**。
- **本次未做的核验**：AIME / GLM / Pro / Flash / Thinking 的**生成端**无法重跑（需 API）；其统计端用逐题 cache 离线复算并通过。

---

## 10. 未解决问题与交付风险

### 10.1 阻塞（影响"完整可复现"主张）
- **B1 生成端不可复现**：所有 score 依赖真实推理模型 API + 权重，包内无 → 二审只能核"统计正确 + 源码可读 + 算法可读"，不能核"重新跑得出同样结论"。
- **B2 部分原始 response 不在包**：Flash Arm1/S₀"chunks 仅存 response_chars → 历史 response 不可还原"（`flash_audit.json`）；V3.2 S₀ 65 题 `s0_results.jsonl` 已入包（逐字节一致），但完整 `requests.jsonl`、AIME 原始仍在包外；Run F `7ee64290ce` 字段 null。→ 只能复核统计表，不能逐题重判。

### 10.2 影响结论（非阻塞但须知）
- **N1 口径不纯**：Run F `select_exclude_train` 未启用（选评集含 18 训练题）；LEAF2 +8.18 是回顾择优；共享基线后 CI 跨 0 → "哪个 skill 最好"不可主张。
- **N2 Routed +4.67 的归因**：可能是"不计算回归"的虚假收益（P3），故 GLM 排序须理解为"Routed 在**宽松口径**下 +4.67，但 < 真 SkillOpt"。
- **N3 v3/Redesign 负结果**：40,250 calls +0.94，269 calls/pp——这是论文必须正面承认的成本倒挂。
- **N4 并发 Stage 5 产物**：用户同日（12-16 10:31–10:43）的 Stage 5 离线准备**并发进行中**，本任务不改不并入。其**文档级稳定产物**（`docs/stage5_appsplus_*.md`/`*.json` + `stage52/` + `acceptance_report/`）已作**只读快照**归档至 `progress/stage5_appsplus_20261216/`（字节未改、源文件未动、不进 MANIFEST experiments），供审查者看冻结时点最新进展；**在途脚本**（`scripts/stage5_*.py`、`diag_pro_*.py`）与**新 memory 文件**未纳入（在变动、属工程/外部产物）。其自身结论为"离线 GO / 付费 NO-GO"。未纳入项与原因见该快照 `README_SNAPSHOT.md`。

### 10.3 不可恢复历史
- `cand_md5 94031ea359d`（SkillOpt ledger 旧哈希）**不可逐字节再现**——以 `best_skill.md` 文件 md5 `785ad8170f2a` 为准（已在 skills/README 标注）。
- 12-02 版 Pro −0.71pp 旧口径、AIME24 原始数据、GLM NB 中断产物——保留标注，不补造。
- **Pro Evolver arm 最终 skill 已定位并补入包**：GLM 的 Routed/Soft 两个 gate_study 臂（`_gate_study/glm_arms/{routed,soft}_traj_v2/.../best_skill.md`）是为**门控消融**用 SkillOpt 型轨迹分别进化出的 skill（不是通用 evolver 主算法产物），它们在 GLM formal test 中分别对应"routed/soft 门控"臂；GLM 的"Evolver"主算法臂与 Pro 同理，须与这些 gate_study 臂区分。Pro Evolver arm 在 `formal_test` 实跑时消费的是 `outputs/rq3/deepseek-v4-pro/arm1/run_20261125_154821/skill_iter3.md`（3525B，`evolver.launch.log` 记 `skill=skill_iter3.md(3525B)`），源码已复制入 `results/crossmodel_appsplus/deepseek-v4-pro/formal_test/evolved_arm_skill/skill_iter3.md`（sha256 `1e9ca5d5…`）。GLM Routed/Soft 与 Pro SkillOpt 的 best_skill.md 路径本已在各 `*_summary.json` 的 `skill_path` 字段内可核。

### 10.4 工作树异常（本次核实，保留原状待确认）
| 异常 | 核实结论 | 处置建议 |
|---|---|---|
| GLM `arm_skillopt_test_cache.json` 被"改名后删"（RD） | HEAD 版本 md5 `b6f6df4f…`、469786B，**与 `soft_test_cache.json` 逐字节相同**，summary 写明 `soft_traj_v2` → 即已撤销的"Soft 误标 SkillOpt"原件 | 内容已在 soft_test_cache.json，**丢弃安全**；建议 `git checkout` 把 summary 归位 `soft/`（原位无歧义） |
| Pro `arm_evolved/skillopt_test_cache_recovered.json` 两处 D | 与 HEAD 逐字节相同（7042a3e3…/5687f487…），等同于 `_recover_20261214/`（verify 只读后者） | **无影响**，可安全忽略 |
| README L406 计数陈旧 | 23→29 | **已修** |

> 本次**未**自行 restore/commit 上述删除，**等待用户确认**后才做（遵守"不删原始历史证据"）。

---

## 11. Claude Code 独立判断（不粉饰）

1. **这个包是一个"可被核验的负结果 + 部分正结果"混合体，而不是一个漂亮的正结果包。** 最扎实的发现是**负面的**：复杂机制无效、跨模型不一致、成本倒挂。这一点本身有科研价值，但论文叙事必须据此重构，而不是硬讲"Evolver 很强"。

2. **对二审最想强调的一件事**：LiveMath 上 **Evolver 与 SkillOpt 的差距在统计上不可区分**（共享基线后 G₁/G₃/LEAF2 的 CI 全跨 0，SkillOpt 点估最高）。所以"Evolver vs SkillOpt"的数学线结论应写成"**没有可证的优势**"，而不是"Evolver 略低"——后者暗示一个方向性的强弱，而数据并不支持方向。**我倾向改为"不可区分"。**

3. **Flash 的 +2.68 与 GLM 的 +8.83 是"强基线依模型而变"的证据，不是通用优越性的证据。** Pro SkillOpt 显著低于 S₀，Flash SkillOpt 也 ≤ S₀——"SkillOpt 是强基线"只在 GLM 成立。论文若用 Pro/Flash 说"我们赢了强基线"，需小心 GLM 的反例。

4. **我不同意把 meta/non-meta 增益当作"已解释"。** 数据显示 non-meta CI 全跨 0，这只支持"增益集中在 meta"+ "non-meta 未证"，**不支持**"增益全由 meta 规约造成"的因果主张。现有证据是"边界"，不是"机理"。

5. **7ee64290ce 应作为"证据边界范例"保留，而不是案例结论。** 它的 val_ci 为正但终局 select71 低于 LEAF2——这两个数绝不能合成"更优/更差"。包内已正确处理这一点，二审请勿合并。

6. **最大交付风险**：生成端不可复现（B1/B2）。二审能核的是"数字和代码自洽"，不能核"结论可重建"。建议二审把二审目标定位为**"内部自洽 + 证据等级标注正确"**，而非"完整可复现"。

7. **我不宣布打包完成。** 候选冻结快照已形成（§1），但 B1/B2 与 10.4 的工作树异常需用户确认后，方可由 ChatGPT 决定是否验收。

---

### 附：核心文件索引（二审按此核对）
- 主文档：`README.md`（§3.1–§3.6）
- 问题状态：`RESEARCH_STATUS.md`（RQ1–RQ8 + 能/不能 claim）
- 反思：`OPEN_QUESTIONS.md`、`ONE_MONTH_PLAN.md`、`CASE_STUDIES.md`
- 算法：`ALGORITHM_MATH.md`、`ALGORITHM_APPSPLUS.md`（file:line）
- 清单：`MANIFEST.json`、`SECURITY_NOTES.md`、`docs/session_20261216_corrections_and_handoff.md`
- 工具：`verify/verify_offline.py`、`verify/offline_check.py`
- 数据：`results/**`（逐题 cache 与配对报告）

---

## 12. 终验收报告（§七 十项；模拟完全陌生 GPT 的视角）

> **目标达成判断（先回答）**：**部分达成**。本包已足以让一个"零聊天记录、零项目记忆"的 GPT 仅凭 for_review 内部文件重建研究背景、算法、真实代码、历史演变、最新进展、研究方向、核心困难与证据限制，并对"哪些 claim 能立、哪些不能立"做出有据的独立判断；**离线复算与完整性核验全绿**。**未**达成的部分集中在"生成端不可复现"（B1/B2，需 API+权重）与三类不可恢复的逐题 cache（见 §12.9）——这两点使"端到端重跑复现数字"不可能，只能"读产物复算自洽"。因此本报告**只宣布形成候选冻结快照，不宣布最终验收通过**。

### 12.1 快照元信息
| 项 | 值 |
|---|---|
| 分支 / 基点 | `evolver-v2-evidence-anchored` / `accf3c3` |
| 候选冻结 commit | 见下方 §12.1.1（本报告写定后随包提交；此前工作树为改动态） |
| 规模 | 147 MB，7022 文件，185 `.py` |
| 包外依赖 | 无（`-I` 隔离可跑 `verify/*.py`）；**无需前序文档**——README/ALGORITHM/HANDOFF 自包含 |

#### 12.1.1 commit
本报告与 §3.7/§3.8 的改写、MANIFEST 重生成、`skill_iter3.md` 入包等一次性提交为候选冻结 commit：**`000bc4db`**（"sync(for_review): 候选冻结快照 — 二轮复核收口 + §12 终验收报告"，基点 `accf3c3`）。

### 12.2 LiveMath / APPS-Plus 覆盖
- **LiveMath（数学线）**：S₀、G₁、G₃、G₄、LEAF1、LEAF2、SkillOpt P0-D、Run A–H 演化树、held-out AIME25/26、token-budget 消融——逐题 cache 与配对报告在 `results/livemath_v32`、`results/runF_evolution_tree`、`results/aime`。
- **APPS-Plus（代码线）**：V3.2 / GLM-5.2 / Pro / Flash 四模型 × {S₀, Evolver, SkillOpt, Routed, Soft} 臂，逐题 cache + McNemar/bootstrap 配对报告在 `results/crossmodel_appsplus/**`；Pro Evolver 臂实际 skill 已入包（`deepseek-v4-pro/formal_test/evolved_arm_skill/skill_iter3.md`）。

### 12.3 本次新增材料（相对 12-02 旧版）
`ALGORITHM_MATH.md`、`ALGORITHM_APPSPLUS.md`（逐行算法）、`RESEARCH_STATUS.md`（RQ1–RQ8）、`OPEN_QUESTIONS.md`、`CASE_STUDIES.md`（4 单 run 深挖）、`ONE_MONTH_PLAN.md`、`README.md` §3.7 历史演变表 / §3.8 最新方向三分（已确定/在探索/已放弃）、`thinking_3arm/`（三臂基础设施 + 12-15/16 thinking 协议产物）、`pro_thinking_protocol_20261216`、`evolved_arm_skill/skill_iter3.md`、`verify/make_glm_paired.py`。

### 12.4 修正的旧错误（相对旧报告数字）
1. GLM 计数 **1745 vs 1775**：以产物自洽值 **1775** 为准（`routed/arm_skillopt_test_summary.json` 记 `n_cache 2761 / n_hard_pass 1775`，sha256 `80dfb033…`）；旧报告 1745 系旧汇总口径，已更正。
2. GLM 排序**撤销**：早期"routed > SkillOpt"系 **Soft 臂误标 SkillOpt** 所致；真排序 **SkillOpt(0.686) > Routed(0.645) > S₀(0.596) ≈ Soft(0.593)**。
3. SkillOpt P0-D 点数精化为 `pass_rate 0.421384 / Δ +7.2327pp / ci_lower 0.6289`，**主源**改为权威配对文件 `skillopt_L2_L3_test_results.json`（旧指 `midL2_eval_SUMMARY.json` 覆盖的是 Evolver 臂，非 SkillOpt）。
4. SkillOpt 成本改为**下界**：`calls_lower_bound 1481`（training 845 + L2 eval 636），旧"1725"为 legacy 估计；ledger 的 ~1,089 训练调用不可核。
5. Pro Evolver 臂 skill 溯源到 `skill_iter3.md`(3525B)，而非泛称 best_skill。

### 12.5 新发现的问题（本次核实）
- GLM NB v2-full 已于 12-15 17:40 CST **停滞在 iter1**（PID 108514 已死，13 gate_trace 候选 12 EVALUATED / 1 INVALID_NOOP，n_requests 14300），无 iter2 → 判 **abandoned**，`budget.calls` 由 11450 修正为 14300。
- V3.2 thinking S0 臂离线**已完成**（mtime 12-15 15:34；hard pass 15/65≈0.231，ct 1,321,066）→ 产物已入包 `results/thinking_3arm/v32_s0_65q_20261215/s0_results.jsonl`（逐字节一致），MANIFEST 标 `completed`；完整 requests.jsonl 仍留原仓库。
- 生成脚本 `verify/build_manifest.py` 曾会把 GLM soft cache 自动派生为不存在的 `soft/arm_skillopt_test_cache.json`、并把 SkillOpt 指错文件 → 已修（详见 `docs/phase2_issues.md` 新增条目）。

### 12.6 最新进展与方向（与 README §3.8 一致，不自创）
- **已确定**：跨模型门控不一致（GLM：SkillOpt 最强；Pro：SkillOpt 显著低于 S₀；两者同向证据、异向排序）；GLM 真排序 SkillOpt>Routed>S₀≈Soft（[已证实]）。复杂机制（facet 树/持久化树/多算子/crossover）在**本周期/本设置**下**无正证据**支撑为核心贡献（0 采纳、结构封死、strengthen 从未启用、Global Inherit 无独立消融、Run F 12/12 KEEP）——措辞边界："本周期/本设置负结果"，非"任何设置下必然无效"。
- **成本倒挂**：N3 v3/Redesign 40,250 calls、+0.94pp（≈269 calls/pp）——这是**由 calls/pp 算术得出的成本-效果观察**，属实验观察而非"普遍定论"；最大预算 +0.94 本身为横跨两种预算的最小增益，口径与预算外推见 README §3.7/§3.4。
- **在探索**：thinking 线三臂（Flash/GLM/V3.2 可用性协议，12-15/16 产物在 `results/thinking_3arm`）；meta/non-meta 边界（仅证明 non-meta 未证，未证机制）。
- **已放弃**：GLM NB v2-full（iter1 停滞，用户决定不复跑）；防截断线主动进化（trunc_gate 仅作被动门）；Pro evolver 续跑。

### 12.7 离线复核结果（真实输出）
- `verify/verify_offline.py`：**28 passed / 0 failed / 28**（含 2f6 Pro 三臂集 +2.66 n=2672 新增核对）。
- `verify/offline_check.py`：**通过 29 / 失败 0 / 跳过 1**（SEC3 绝对路径 63 处为已知 config `_base_`，运行时调整；端到端复现因需 API+权重标为不可用）。
- `MANIFEST` 重生成：34 实验，9 skill 哈希，**0 个空 result_file 哈希**；相对人工校正态仅 9 处（均列入 §12.4/12.5 的刻意改进），已逐项确认非回归。

### 12.8 仍然缺失及其影响
| 缺失 | 影响 | 是否阻断"内部自洽" |
|---|---|---|
| Run A/B/D/E 逐题 cache | 这些臂只能从配对报告/汇总读，无法逐题复算 | 否（配对值可自洽核） |
| AIME24 +10 原始逐题 | 只能读汇总 | 否（标注为 held-out 回顾） |
| Flash arm1 per-item cache (`arm1_test_combined.json`) | +2.68 只能从 `flash_audit.json` 重算表读 | 否（已注明） |
| V3.2 Evolver smoke2 | 描述性 | 否 |
| 7ee64290ce null 字段 | 个别日志字段空 | 否（§11.5 已作证据边界处理） |
| 生成端 API 轨迹 / 权重 | **端到端不可复现** | 是（见 §10.1 B1/B2；本包定位为"可核自洽"非"可重建"） |

### 12.9 阅读顺序（给陌生 GPT）
1. `REVIEW_HANDOFF.md`（本文件，10 min）→ 2. `README.md` §3.1–§3.4 + §3.7/§3.8（30 min）→ 3. `ALGORITHM_MATH.md` / `ALGORITHM_APPSPLUS.md`（40 min）→ 4. `RESEARCH_STATUS.md` + `OPEN_QUESTIONS.md`（20 min）→ 5. `CASE_STUDIES.md`（20 min）→ 6. 按需核对 `MANIFEST.json` + `results/**` 逐题 cache。

### 12.10 验收判断（模拟陌生 GPT 的自评）
- **能独立完成**：理解研究问题、复述算法（file:line）、区分四类陈述（事实/观察/解释/待验证假设）、辨别 3 条撤回与多条口径铁律、判断每个 claim 的证据等级、离线复算关键配对数字。
- **不能独立完成**：重跑生成端得到同一组数字；判定"Evolver 优于 SkillOpt"（数据不支持方向）；核 meta 机制的因果（数据仅给边界）。
- **结论**：作为"可核验的负结果 + 部分正结果"交付包，**内部自洽性与证据等级标注达标**；作为"端到端可复现"交付包**不达标**。**建议二审将目标定位为"内部自洽 + 证据等级正确"，而非"完整可复现"（同 §11.6）。是否最终验收，交由 ChatGPT 二审决定；本次仅形成候选冻结快照。**

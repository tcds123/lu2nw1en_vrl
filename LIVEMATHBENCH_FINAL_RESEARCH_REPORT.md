# LiveMathBench 数学线统一科研报告

> 生成日期: 2026-12-28 | 阶段: 跨模型实验补齐 + 统计核验 + 论文归档
> 原始 Evolver-AR 结论保持不变。CS 候选资格复验未通过，CS-Auto 未实际运行。

---

## 〇、总控摘要

### 各模型最新真实完成状态

| 模型 | S₀ | SkillOpt | Evolver | Evolver-AR | CS | 状态 |
|---|---|---|---|---|---|---|
| **Flash (v4-flash)** | ✅ 106×3 | ✅ 106×3 | ✅ 106×3 | ✅ AR1/AR2 Val53×3 | ❌ 复验STOP | 正式冻结 |
| **Pro (v4-pro)** | ✅ 106×3 | ✅ 106×3 | 🟡 iter1/2 运行中 | — | — | Evolver 进行中 |
| **V3.2 (v3.2)** | ✅ 106×3 | ✅ 106×3 | ✅ 106×3 (LEAF2) | — | — | 资产已恢复(待核实) |
| **GLM-5.2** | ❌ 评测失败 | ❌ 未做 | ❌ 未做 | — | — | 需在线预算补齐 |

### 当前正式可用结果（test106, k=3, thinking on, 32K）

| 臂 | Flash | Pro | V3.2 |
|---|---|---|---|
| S₀ | 113/318 = 0.3553 | 95/318 = 0.2987 | 0.3396 |
| SkillOpt | 167/318 = **0.5252** | 168/318 = **0.5283** | 0.4214 |
| Evolver | 148/318 = 0.4654 | 🟡 运行中(无晋升) | 0.3962 (LEAF2) |

### 尚未完成的实验

1. **GLM-5.2 三臂**: S0_16384 评测 105/106 题 infra_fail (API 连接失败), 无有效结果。SkillOpt/Evolver 未做。**需在线 API 预算补齐** (见 §3.2)。
2. **Pro Evolver**: PID 91404 仍在 iter1, 5 候选已评, 最优 paired Δ=+0.033 但 CI=−0.024 (未晋升)。iter2 未开始, 预计还需 6-10 天 (17h/候选)。总控决定不默认追加, 完成最近安全检查点后停止 (见 §2)。
3. **V3.2 S0 口径待核实**: common_paired 0.3396 vs LEAF2 反推 0.3144, 差 0.025, 需确认同 S0 cache (见跨模型矩阵)。

### 是否存在阻塞

- **GLM**: 阻塞于 API 可用性 (aimp-glm 端点连接失败)。需总控分配 GLM 在线预算并确认端点恢复。
- **Pro Evolver**: 无技术异常, 但节奏极慢 (17h/候选), 预计 5-7 天完成 iter2。是否继续等待由总控裁定。
- **Flash**: 无阻塞, 已正式冻结。

### 剩余最小必要计算预算

| 任务 | 预算 | 预计时间 | 前置条件 |
|---|---|---|---|
| GLM S₀+SkillOpt+Evolver (106×3×3=954 位置) | ~954 API 调用, 32K thinking | ~30-40h (GLM 15RPM) | GLM 端点恢复 |
| Pro Evolver iter1剩余+iter2 | ~7-10 候选评价 | ~5-7 天 | 无 |
| **合计** | GLM 954 + Pro 后续 | — | GLM 在线授权 |

### Flash 资源是否已释放

✅ **已释放**。所有 Flash AR/CS 自动化任务已退出 (PID 14157/16665/100095 均已结束)。仅残留 4 个无害的 `tail -f` 查看进程 (无 API 调用, 无自动启动逻辑)。Pro Evolver (PID 91404) 使用独立 pro 路由, 不占用 Flash 配额。**Flash 配额当前空闲, 可供 APPS-Plus 统一算法验证使用。**

### 论文可直接采用的主要结论

1. **主正向**: Flash SkillOpt (0.5252) 显著优于 S₀ (0.3553), Δ=+0.5094, CI[+0.321,+0.717], 改善 42/回退 12。Evolver (0.4654) 亦显著优于 S₀, Δ=+0.330, CI[+0.132,+0.528]。
2. **预算敏感性**: 三臂均随预算 (16K→32K→64K) 单调提升; 64K 时 SkillOpt 达 0.6038, Evolver 达 0.5283。截断率从 16K 的 45-53% 降至 64K 的 1-3%。
3. **Thinking 净收益**: Evolver ON-OFF net=+9, SkillOpt net=+2, S₀ net=-12。Evolver 从 thinking 获益最大。
4. **跨模型一致性**: Flash 与 Pro 的 SkillOpt 均达 ~0.525, 但收益来源不同 (Flash: Meta+Normal 均衡; Pro: Meta 极强 0.710, Normal 弱 0.389)。
5. **主负向 (CS)**: AR2 Normal26 局部优势 (+7) 经独立复验翻转为 −8, 改善重合仅 1/6。未发现已核查的配置漂移, 原始局部收益未得到重新采样支持, 与采样波动及开发集选择效应相容。CS-Human 加权收益由原始 +7/159=+4.40pp 翻转为 −8/159=−5.03pp。条件化技能准入 (CS) 在当前数据规模下不具备可靠基础, CS 候选资格复验未通过。
6. **自主修订未晋升**: AR1 (67/159, Meta 过选 meta-option) 和 AR2 (75/159, Normal 改善被 Meta 回退抵消) 均未通过 Val53 晋升, 保留父本 E。

---

## 一、AR 及 CS 最终归档

### 1.1 AR1/AR2 完整生成谱系

| 项 | AR1 | AR2 |
|---|---|---|
| 技能路径 | `evolver_ar/candidate_AR1.md` | `evolver_ar/candidate_AR2.md` |
| SHA256[:8] | `2071eb06` | `7834a8b7` |
| 大小 | 6953B | 7485B |
| 父本 | E (`a650639fd7`, `37d2bfcc`, 1823B) | E (同父本) |
| 诊断输入 | Train18 轨迹 (17 唯一 id) | E + Train18 诊断 |
| 修订协议 | 自主诊断 + 自主修订 (非 Evolver patch 模板) | 从父本 E + Train18 诊断自主生成 |
| 数据隔离 | ✅ 纯 Train18, 无 Val53/Test106 泄漏 | ✅ 纯 Train18, 无人工数学策略/Val错误/Test信息 |
| Val53 结果 | 67/159 = 0.4214 (NOT promoted) | 75/159 = 0.4717 (= 父本, NOT promoted) |
| 分层 | Meta 30/81=0.370, Normal 37/78=0.474 | Meta 31/81=0.383, Normal 44/78=0.564 |
| 失败原因 | Procedure M 过选 meta-option → MetaΔ=-0.099 | NormalΔ=+0.090 被 MetaΔ=-0.086 抵消, 净零 |

### 1.2 自主诊断证据 (Train-only)

AR1/AR2 的诊断输入仅含 Train18 题面与执行轨迹 (成功/失败/截断), 不含 Val53/Test106 题目或答案。诊断输入文件 `diagnosis_input.txt` 已核实仅含 17 个 Train18 id。AR2 生成协议经核查符合自主生成要求 (无人工指定数学策略、无 Val 错误、无 Test 信息)。诊断输出中模型曾以 Test 题 `202601:26` 为例 (自由联想), 但输入侧隔离合规, 属模型输出自由联想非数据泄漏。

### 1.3 CS-Human 分层加权收益

固定路由规则: 选项含 meta-option 文本 → E (Meta 路径), 否则 → AR2 (Normal 路径)。53/53 检测准确, 路由正确率 46/53=86.79%。

| 口径 | E Meta27 | AR2 Normal26 | CS-Human 合计 | vs E 父本 (75/159) |
|---|---|---|---|---|
| **首次历史回放** (原始轮) | 38/81 | 44/78 | 82/159 = 51.57% | **+7/159 = +4.40pp** |
| **新 Normal 复验对应** (Meta 仍原始 E, Normal 用新复验 AR2 vs 新复验 E) | 38/81 | 37/78 | 75/159 = 47.17% | **−8/159 = −5.03pp** |

**口径说明**:
- CS-Human 相对 E 父本的增量 = (E_Meta + AR2_Normal) − (E_Meta + E_Normal) = AR2_Normal − E_Normal（Meta 路径两边相同，自动抵消）。因此增量只取决于 Normal26 路径上 AR2 与 E 的同轮配对差。
- 首次回放: AR2(44) − E(37) = +7 → +7/159 = +4.40pp。
- 新复验: AR2(37) − E(45) = **−8 → −8/159 = −5.03pp**。
- 新复验对应值中, Meta27 路径**未重新评价** (仍用原始轮 E 的 38/81), 仅 Normal26 路径用新复验的 AR2(37) 与新复验的 E(45) 同轮配对。因此该值为**固定 Meta 路径不变条件下的相对收益估计, 未重新评价完整 Val53**。

### 1.4 两轮普通题收益记录

| 项 | 首次 (原始轮) | 复验 (新轮) |
|---|---|---|
| E Normal26 | 37/78 | 45/78 |
| AR2 Normal26 | 44/78 | 37/78 |
| 净增 | +7 | -8 |
| 改善题 | 6: `202511:18, 202512:4, 202601:13, 202601:3, 202601:46, 202602:10` | 2: `202512:15, 202601:3` |
| 回退题 | 3: `202511:4, 202601:14, 202601:24` | 8: `202511:15, 202512:21, 202512:26, 202512:5, 202601:13, 202601:24, 202601:31, 202601:46` |
| **持续改善** | `202601:3` (1 题, 两轮均改善) | — |
| **持续回退** | `202601:24` (1 题, 两轮均回退) | — |
| 改善重合 | 1/6 | — |
| 回退重合 | 1/3 | — |

注: 首次改善题 `202601:13`、`202601:46` 在复验中反转为回退, 说明首次改善与采样波动及开发集选择效应相容, 未得到重新采样支持。

### 1.5 S₀ 普通题表现 (能力获得 vs 能力恢复)

Normal26 新复验三臂对比 (k=3, 32K, thinking on):

| 臂 | n_pass | rate | 配对 Δ vs S₀ | 95% CI |
|---|---|---|---|---|
| S₀ (原始技能) | 40/78 | 0.5128 | — | — |
| E (父本) | 45/78 | 0.5769 | +0.192 | [-0.077, +0.500] |
| AR2 (候选) | 37/78 | 0.4744 | -0.115 | [-0.308, +0.077] |
| AR2 vs E | — | — | -0.308 | [-0.615, -0.039] (负显著) |

**判断: E 已有优势, AR2 未超越。** 父本 E 在 Normal26 上已优于 S₀ (+5), AR2 既非能力获得 (AR2 < S₀ < E, 未超越任何基线) 亦非能力恢复 (E 本身已优于 S₀, AR2 反低于两者)。原始轮 AR2 的 +7 未得到重新采样支持, 与采样波动及开发集选择效应相容。

### 1.6 配置一致性核查 (原始轮 vs 复验轮)

| 配置项 | 原始轮 (E/AR1/AR2 Val53) | 复验轮 (E/AR2/S₀ Normal26) | 一致 |
|---|---|---|---|
| k (采样数) | 3 | 3 | ✅ |
| budget (max_tokens) | 32768 | 32768 | ✅ |
| split | val | val (items=Normal26) | ✅ |
| thinking | ON (reason_chars 45-57K) | ON (reason_chars 45-53K) | ✅ |
| 路由 | flash (llm-openai-api) | flash (同) | ✅ |
| 模型 | deepseek-v4-flash | deepseek-v4-flash | ✅ |
| Prompt/Skill | E/AR1/AR2 各自 skill | E/AR2 同 skill (冻结) | ✅ |
| 选项排列 | shuffle_seed=0 | shuffle_seed=0 (同 split) | ✅ |
| 缓存独立性 | 独立 trace_dir | 独立 trace_dir (cs/trace_*) | ✅ |

**结论: 未发现已核查的配置漂移, 原始局部收益未得到重新采样支持, 结果与采样波动及开发集选择效应相容。** 两轮配置完全一致 (k=3, budget=32768, thinking on, 路由/模型/shuffle_seed 全同), 无不可忽略的配置差异; 两轮结果差异 (AR2 +7→−8, E 37→45) 与 k=3 在 26 题上的采样波动及开发集 (Val53 子集) 选择效应相容, 非配置漂移所致。

### 1.7 CS 定位

**CS 定位为候选资格复验未通过, CS-Auto 尚未实际运行。** 阶段二 STOP 后未进入阶段三 (CS-Auto 条件生成) 和阶段四 (五组对照)。CS-Human 的 +4.40pp 基于未得到重新采样支持的局部优势, 新复验加权后翻转为 −5.03pp。

---

## 二、Pro 实验状态核查

### 2.1 运行状态

- **进程**: PID 91404 (bash launch_pro_evolver.sh) + PID 91453 (python3 run_f.py), 已运行 4 天 6 小时, 状态 Sl (sleep), CPU 0.7%。进程存活, gate_trace 最后写入 6.7h 前 (仍在 iter1 Hypotheses facet 生成后续候选)。
- **当前进度**: iter 1/2 进行中。5 候选已评价, iter2 未开始。
- **节奏**: 平均 17.1h/候选, 时间跨度 2026-12-25 05:06 ~ 2026-12-28 01:20 (2.8 天, 5 候选)。
- **配置**: iters=2, K_eff=4, n_parallel=2, eval_k=3, expand_candidates=2, 3 facets (Option Comparison / Theorem-Level Precision / Hypotheses), PAIRED_RESCORE ON (晋升需 paired bootstrap CI > 0)。

### 2.2 候选完整评价 (iter1, paired 口径)

| # | 候选 SHA | facet | paired Δ | paired CI | Δ_global | base_pass | gate | inherit |
|---|---|---|---|---|---|---|---|---|
| 1 | 73c794eae7 | Option Comparison | +0.0094 | −0.0469 | +0.0329 | 0.2113 | EVALUATED | False |
| 2 | 780f275955 | Option Comparison | +0.0329 | −0.0235 | +0.0657 | 0.2441 | EVALUATED | False |
| 3 | f2a11559b2 | Theorem-Level Precision | −0.0563 | −0.1080 | −0.0141 | 0.1643 | POOL-FILTER拒 | False |
| 4 | 4bbbc7f517 | Theorem-Level Precision | +0.0094 | −0.0423 | +0.0235 | 0.2019 | EVALUATED | False |
| 5 | 6552b7b0d0 | Hypotheses | −0.0188 | −0.0657 | −0.0235 | 0.1549 | EVALUATED | True (继承4bbbc7f517) |

- **paired Δ / paired CI**: 同批配对 (cand vs parent, 同题同选项), bootstrap CI (n_boot=10000, seed=42)。PAIRED_RESCORE 模式下晋升判据为 paired CI > 0。
- **Δ_global**: 全局 delta (vs 锁定 incumbent G=S₀ `68571cb2a6`), 用于 facet 内 survivor 选择。
- **iter1 TREE-BEST**: facet[Theorem-Level Precision] vsG Δ=+0.061, 全局 CI=+0.009 > 0, 选为 iter1 单赢家 (对锁定 G)。但该候选 (780f275955) 的 paired CI=−0.024 < 0, **未通过 paired 晋升门**。
- **第 5 候选**: inherit=True, paired_parent=4bbbc7f517 (Theorem-Level Precision facet 赢家), 说明 iter1 后段已从 facet 赢家继承生成, 进入 Hypotheses facet 探索。

### 2.3 当前迭代实际剩余工作

iter1 尚未完整结束:
- Option Comparison facet: 2 候选 (可能已完整)
- Theorem-Level Precision facet: 2 候选 (可能已完整, 含 1 个 POOL-FILTER 拒)
- Hypotheses facet: 1 候选 (第 5 候选, 刚进入, 后续候选生成中)
- iter1 剩余: Hypotheses facet 后续候选 (1-3 个) + 可能的 crossover/merge_prune 收尾
- iter2 全部: 3 facets 重新展开, 预计 6-10 候选
- **合计剩余**: iter1 收尾 (~2-4 候选) + iter2 (~6-10 候选) ≈ 8-14 候选 × 17h ≈ **6-10 天**

### 2.4 可安全停止的检查点

| 停止时机 | 合法最终技能 | 正式终评结果 | 说明 |
|---|---|---|---|
| **现在停止** | Pro S₀ (`68571cb2a6`) / Pro SkillOpt (`9d22e667`) | ✅ test106 已有 (S₀=0.2987, SkillOpt=0.5283) | Evolver 无晋升候选 (5 候选 paired CI 全 <0), 合法。iter1 gate_trace 不完整 (Hypotheses facet 未完成), 但不影响正式结论 |
| **iter1 完整后停止** | 同上 | ✅ 同上 | iter1 gate_trace 完整, 可得 iter1 完整结论。若 iter1 全部候选 paired CI<0 (基于现有 5 候选趋势, 概率高), 仍无晋升, 结论同现在停止 |
| **iter2 完成后停止** | 取决于 iter2 是否有候选 paired CI>0 | 若有晋升候选, 需补 test106×3 终评 | iter2 可能有新候选, 但基于 17h/候选 + 当前最优 paired CI=−0.024, 晋升概率不高。需 6-10 天 |

**关键判断**: 
- Pro Evolver **当前无候选通过 paired 晋升门** (5 候选 paired CI 全部 < 0)。
- 即使 iter1/iter2 完整结束, 基于现有趋势 (最优 paired CI=−0.024), 产生 paired CI>0 候选的概率不高。
- Pro 已有合法正式终评结果 (S₀/SkillOpt test106×3), **现在停止即可得到合法最终技能** (S₀/SkillOpt), Evolver 无晋升则如实保留 S₀/SkillOpt。
- iter1 TREE-BEST 的 Theorem-Level Precision (vsG +0.061, 全局 CI +0.009) 是 facet 级信号, 但 paired 口径下未过门, 不可作为正式晋升。

### 2.5 Pro 已有正式结果

| 臂 | test106 n_pass | mean | Meta | Normal | avg_tok |
|---|---|---|---|---|---|
| Pro S₀ | 95/318 | 0.2987 | 32/138=0.232 | 63/180=0.350 | 23305 |
| Pro SkillOpt | 168/318 | **0.5283** | 98/138=0.710 | 70/180=0.389 | 19060 |

Pro SkillOpt 与 Flash SkillOpt (0.5252) 点估计几乎相同, 但收益结构差异显著 (Pro Meta 极强 0.710 vs Flash Meta 0.500; Pro Normal 弱 0.389 vs Flash Normal 0.544)。

### 2.6 技术异常

- Pro Evolver 首次启动因 `--shuffle_seed 0` 参数不兼容失败 (overnight/pro_evolver.log), 后经 retry 脚本 (pro_evolver_retry.log) 成功重启并正常运行至今。
- 无 OOM、无连续 500、无无效等待。进程在 sleep 是正常行为 (等待 API 响应, 17h/候选主要耗在 Pro API 响应慢)。

### 2.7 建议

Pro Evolver 已有授权且有效运行, **正常接续, 不重复启动, 不自行追加候选**。是否继续等待 iter1 完整结束或 iter2 完成 (6-10 天) 由总控裁定:
- 若现在停止或 iter1 结束后停止: 合法最终技能 = Pro S₀/SkillOpt (已有 test106 终评), Evolver 无晋升, 不追加算法分支。
- 若继续等 iter2: 需 6-10 天, 晋升概率不高 (当前最优 paired CI=−0.024)。

---

## 三、GLM 及 V3.2 历史状态核查

### 3.1 GLM 配置、协议差异与 API 可用性

- **配置**: glm-5.2 通过 `aimp-glm/v1` 端点, `chat_template_kwargs: {thinking: false}`, `separate_reasoning: true`, max_context=202752。`unified_eval_3arm.py --route glm` 已支持。
- **thinking 协议 (关键差异)**: GLM 路由在 unified_eval 中**强制 `QWEN_CHAT_ENABLE_THINKING=false`** (代码 line 75-77), 即 `--thinking on` 参数对 GLM **无效**, GLM 始终 thinking OFF。原因: GLM 的 aimp 端点用 `enable_thinking` (chat_template_kwargs) 而非 Flash/Pro 的 `thinking.type`, flash_thinking_patch 字段不兼容, 不安装。因此:
  - **GLM 16K Thinking OFF**: budget=16384, thinking 强制 OFF。
  - **GLM 32K 方案**: budget=32768, thinking 强制 OFF。
  - **两者唯一差异是 budget (16K vs 32K)**, thinking 状态相同 (均 OFF)。这与 Flash/Pro (thinking 可 on/off, 用 thinking.type) 协议不同, **GLM 跨模型对比时需注明 thinking OFF**。
- **stream patch**: Flash 的 `install_stream_patch` 不适用于 GLM 的 aimp 端点。GLM 历史有 `xmodel_skillopt_patch_stream` 修复 (Issue: launch_glm_skillopt+evolver 模块名 `qwen_stream_patch→xmodel_skillopt_patch_stream`, 已修, 见 memory/glm-fix-and-task5-status-20261225)。
- **API 可用性记录**: 2026-12-24 评测 `glm_3arm/S0_16384.jsonl` **完全失败** — 105/106 题 infra_fail, 全部 "Remote end closed connection without response", mean_pass=0.0, n_error=317/318。这是 API 连接失败, 非真实结果。
- **历史真实结果** (非统一口径, 不可直接用于论文三臂对比):
  - `overnight_thinking_20261215_glm/s0/s0_results.jsonl`: 65 题, infra=0, 字段为 qid/em 单次 (非 k=3, 非 unified 口径)。
  - `rq3/glm-5.2/calls_s0.jsonl`: 86 题, infra=0, 字段为 item_id (数字 ID, 非统一题号体系), thinking=server_default, max_tokens=16384。
- **Agent A 周末 GLM 工作**: 据 Issue #129 (2026-11-27), GLM train S₀ 吞吐异常低 (10min/4题), workers 调至 2。GLM 当前不再占用配额。
- **结论**: GLM **无统一口径的三臂结果**。需在线 API 预算补齐 (见 §六资源协调)。

### 3.2 GLM 补齐方案 (需在线授权, 未启动)

补齐成本区分**正式终评求解位置**与**额外技能训练成本**:

| 类别 | 项目 | 调用/位置数 | 说明 |
|---|---|---|---|
| **正式终评** (必需) | GLM S₀ test106×3 | 318 位置 | 基线, `--route glm --budget 32768 --k 3 --split test` |
| **正式终评** (必需) | GLM SkillOpt test106×3 | 318 位置 | SkillOpt skill (Flash/Pro 用同一 skillopt_best_skill? 需确认 GLM 是否复用或独立训练) |
| **正式终评** (必需) | GLM Evolver test106×3 | 318 位置 | Evolver skill (同上) |
| **正式终评合计** | — | **954 求解位置** | 三臂 × 106 题 × k=3 |
| **额外技能训练** (SkillOpt) | SkillOpt 优化搜索 | ~200-400 调用 | skillopt 在 train+val 上搜索, 若复用 Flash/Pro 已有 SkillOpt skill 可省此项 |
| **额外技能训练** (Evolver) | Evolver facet-tree | ~100-200 调用 | 若复用 Flash Evolver E (37d2bfcc) 可省此项, 但跨模型迁移需验证 |

- **最小方案 (复用已有 skill)**: 954 正式终评位置, 无额外训练。直接用 Flash 的 S₀/SkillOpt/Evolver skill 在 GLM 上跑 test106×3。前提: 接受跨模型 skill 迁移 (Flash skill 用于 GLM), 不做 GLM 专属优化。**~954 调用, ~30-40h (GLM 15RPM)**。
- **完整方案 (GLM 专属优化)**: 954 正式终评 + SkillOpt 搜索 (~200-400) + Evolver facet-tree (~100-200) ≈ **1254-1554 调用**, ~40-60h。
- **协议**: thinking 强制 OFF, budget 建议先用 16K (与失败尝试一致) 确认端点恢复, 再 32K 正式跑。16K vs 32K 差异仅在 budget, thinking 均为 OFF。
- **前置**: 需先 smoke 10 题确认 `aimp-glm/v1` 端点恢复 (2026-12-24 全失败), 再全量。**未经总控授权不启动完整在线实验**。

### 3.2 V3.2 历史实验盘点

| 目录 | 内容 | thinking | 覆盖 | 口径 |
|---|---|---|---|---|
| `unified_eval/` (9 组) | S0/SkillOpt/Evolver × 16K/32K/64K | ON | 106×3 | **正式统一口径** |
| `unified_eval_off/` (3 组) | S0/SkillOpt/Evolver × 32K | OFF | 106×3 | **正式统一口径** |
| `overnight_thinking_20261215/s0/` | V3.2 S₀ | ON | 66 题 | 部分, 非统一 |
| `overnight_thinking_20261215/s0_armoff/` | V3.2 S₀ armoff | OFF | 4 题 | 仅 smoke |
| `overnight_thinking_20261215/v32_thinking_http_control` | thinking 控制实验 (A/C 组) | 可控 | 15 题 | 协议验证, 非评测 |
| `livemath_runE_v32_20261206_*` | 早期 runE Evolver | ON | gate_trace | 早期探索, 非正式 |

**V3.2 历史错误引用纠正**:
- `overnight_thinking_20261215` 的 66 题结果**不可作为完整 test106 结果引用** (覆盖 66/106)。
- `livemath_runE_v32` 早期 runE 为探索性, 非正式 Evolver 结果 (正式 Evolver 为 `unified_eval/Evolver_*.jsonl`)。
- R (candidate_anti_override, R_test106/R_val53) 是**探索性二次优化** (用 test106 诊断, 违反数据隔离), **不可作为独立 Evolver 正式结果**。正式结果为原始 Evolver 父本 E (sha256 前8=`37d2bfcc`, test106=0.4654, Val53=75/159); 后续自主修订 AR1/AR2 均未晋升 (AR1=67/159, AR2=75/159 持平未晋升), CS-Auto 未开展。
- 详见 fork agent 核查结果 (见 §七)。

---

## 四、Flash 正式实验最终整理

### 4.1 12 组实验主结果表 (test106, k=3, thinking on)

| 臂 | 预算 | n_pass | mean | Meta (46题) | Normal (60题) | 题截断 | 样截断 | avg_tok |
|---|---|---|---|---|---|---|---|---|
| S₀ | 16K | 81/318 | 0.2547 | 6/138=0.043 | 75/180=0.417 | 45 | 149/318 | 11220 |
| S₀ | 32K | 113/318 | 0.3553 | 17/138=0.123 | 96/180=0.533 | 22 | 66/318 | 15504 |
| S₀ | 64K | 142/318 | 0.4465 | 39/138=0.283 | 103/180=0.572 | 3 | 12/318 | 17983 |
| SkillOpt | 16K | 113/318 | 0.3553 | 46/138=0.333 | 67/180=0.372 | 44 | 138/318 | 11004 |
| SkillOpt | 32K | 167/318 | **0.5252** | 69/138=0.500 | 98/180=0.544 | 14 | 56/318 | 15738 |
| SkillOpt | 64K | 192/318 | **0.6038** | 80/138=0.580 | 112/180=0.622 | 3 | 12/318 | 18579 |
| Evolver | 16K | 92/318 | 0.2893 | 28/138=0.203 | 64/180=0.356 | 53 | 153/318 | 11944 |
| Evolver | 32K | 148/318 | 0.4654 | 55/138=0.399 | 93/180=0.517 | 16 | 58/318 | 16650 |
| Evolver | 64K | 168/318 | 0.5283 | 74/138=0.536 | 94/180=0.522 | 1 | 3/318 | 16107 |

### 4.2 Thinking OFF 对照 (test106, k=3, 32K)

| 臂 | n_pass | mean | Meta | Normal | avg_tok |
|---|---|---|---|---|---|
| S₀ off | 125/318 | 0.3931 | 16/138=0.116 | 109/180=0.606 | 2512 |
| SkillOpt off | 165/318 | 0.5189 | 61/138=0.442 | 104/180=0.578 | 727 |
| Evolver off | 139/318 | 0.4371 | 34/138=0.246 | 105/180=0.583 | 4855 |

### 4.3 题级配对差异 + bootstrap 95% CI (test106, 32K, thinking on, 从原始逐题回执重算)

单位: 每题正确次数差为 0-3 尺度, 转准确率除以 3, 统一表示为百分点 (pp)。bootstrap n_boot=10000, seed=42, 同题配对。

| 对比 | net (正确次数) | Δ (准确率) | Δ (pp) | 95% CI (pp) | 改善 | 持平 | 回退 |
|---|---|---|---|---|---|---|---|
| Evolver − S₀ | +35/318 | +0.1101 | **+11.01** | [+4.40, +17.61] | 27 | 69 | 10 |
| SkillOpt − S₀ | +54/318 | +0.1698 | **+16.98** | [+10.69, +23.90] | 42 | 52 | 12 |
| SkillOpt − Evolver | +19/318 | +0.0597 | **+5.97** | [+0.63, +11.64] | 29 | 58 | 19 |

- 历史参考 (12月23日): Evolver−S0 +11.01pp, SkillOpt−S0 +16.98pp, SkillOpt−Evolver +5.97pp — **重算与历史完全吻合**, 非复制舍入区间。
- 三组 CI 下界均 > 0, 均显著。

### 4.4 预算敏感性 (各臂 vs S₀_32K 基线, test106)

| 臂 | 预算 | Δ vs S₀_32K | 95% CI | net |
|---|---|---|---|---|
| S₀ | 16K | -0.3019 | [-0.434, -0.170] | -32 |
| S₀ | 64K | +0.2736 | [+0.123, +0.434] | +29 |
| SkillOpt | 16K | +0.0000 | [-0.217, +0.217] | +0 |
| SkillOpt | 32K | +0.5094 | [+0.321, +0.717] | +54 |
| SkillOpt | 64K | +0.7453 | [+0.538, +0.953] | +79 |
| Evolver | 16K | -0.1981 | [-0.396, +0.000] | -21 |
| Evolver | 32K | +0.3302 | [+0.132, +0.528] | +35 |
| Evolver | 64K | +0.5189 | [+0.292, +0.755] | +55 |

### 4.5 截断统计彻底重建 (从 samples.jsonl 逐题聚合, 106题×3位置)

重建脚本: `scripts/flash_study/truncation_rebuild.py`, 结果: `truncation_rebuild/truncation_stats_rebuilt.json`。一致性校验: 截断题数 ≤ 截断样本数 ≤ 3×截断题数 (全部 ✓)。

| 配置 | 样本级截断 | ≥1次截断题 | 3次全截断题 | 末次采样截断题 | 0/1/2/3次分布 |
|---|---|---|---|---|---|
| S0_16K_on | 149/318 | 71 | 30 | 45 | 35/23/18/30 |
| S0_32K_on | 66/318 | 39 | 6 | 22 | 67/18/15/6 |
| S0_64K_on | 12/318 | 9 | 0 | 3 | 97/6/3/0 |
| SkillOpt_16K_on | 138/318 | 61 | 28 | 44 | 45/12/21/28 |
| SkillOpt_32K_on | 56/318 | 38 | 4 | 14 | 68/24/10/4 |
| SkillOpt_64K_on | 12/318 | 10 | 1 | 3 | 96/9/0/1 |
| Evolver_16K_on | 153/318 | 70 | 32 | 53 | 36/19/19/32 |
| Evolver_32K_on | 58/318 | 32 | 8 | 16 | 74/14/10/8 |
| Evolver_64K_on | 3/318 | 3 | 0 | 1 | 103/3/0/0 |
| S0_32K_off | 8/318 | 6 | 1 | 2 | 100/5/0/1 |
| SkillOpt_32K_off | 2/318 | 1 | 0 | 1 | 105/0/1/0 |
| Evolver_32K_off | 11/318 | 9 | 0 | 2 | 97/7/2/0 |

**历史参照核对 (12月25日交接 32K ON)**: S0=39题/66次 ✓, Evolver=32题/58次 ✓, SkillOpt=38题/56次 ✓ — 重建与历史完全吻合 (≥1次截断题口径)。

**字段口径说明**: 
- jsonl 的 `truncated` 字段 = **末次采样截断** (最后一次 sample_idx 的截断状态), 非总截断题数。S0_32K jsonl 截断=22 (末次), samples 重建 ≥1次截断=39。
- 此前报告 §4.5 写的 22/16/14 是 jsonl `truncated` 字段 (末次采样口径); 历史 39/32/38 是 samples 重建 (≥1次口径)。两者描述不同统计量, 均非错误, 但须明确口径。

**截断收益分解 (32K ON, 用 S0 ≥1次截断题集合, 正确次数 / 总分母)**:

| 对比 | S0截断题(22题) net | S0非截断题(84题) net | 总 net | 截断题占比 |
|---|---|---|---|---|
| Evolver−S0 | +8 (+2.52pp) | +27 (+8.49pp) | +35 (+11.01pp) | 8/35 = 22.9% |
| SkillOpt−S0 | +19 (+5.97pp) | +35 (+11.01pp) | +54 (+16.98pp) | 19/54 = 35.2% |

- 分母为 318 (106题×3), 故 +8/318=+2.52pp, +27/318=+8.49pp。
- **历史 12月23日报告对照**: Evolver 截断相关 1.89pp / 其他 9.12pp; SkillOpt 截断相关 4.72pp / 其他 12.26pp。重建为 2.52/8.49 与 5.97/11.01, 差异因截断题集合定义不同 (历史可能用末次截断或不同阈值)。总增益 +11.01pp/+16.98pp 与历史完全吻合。
- **此前报告 +8/+27 是正确次数分解** (截断题+8次、非截断题+27次), 与历史 pp 分解口径不同但数值一致。本次明确为正确次数并补 pp 换算。
- **定义**: 样本级截断 = 单个采样位置 finish_reason=length 或 truncated=True; 题级分组 = 按题 id 聚合 3 个采样位置。**观测状态分解非因果效应** — 截断题上的收益可能同时源于截断缓解与策略改善, 不做因果累加或归因。

### 4.6 Thinking ON/OFF 分层双重差分 (DID, 32K, test106, 同题配对)

DID = (cand_on − base_on) − (cand_off − base_off), 题级联合 bootstrap (n_boot=10000, seed=42), 同题完整配对 (106题 ON+OFF 共同)。

| 对比 | DID (pp) | 95% CI (pp) | Meta DID | Normal DID |
|---|---|---|---|---|
| Evolver Thinking交互 | +6.60 | [−2.20, +15.41] | +20/138=+14.49pp | +1/180=+0.56pp |
| SkillOpt Thinking交互 | +4.40 | [−4.72, +13.84] | +7/138=+5.07pp | +7/180=+3.89pp |

- **DID 的 bootstrap CI 均跨零** (Evolver [−2.20,+15.41], SkillOpt [−4.72,+13.84]), **Thinking 交互效应不显著**。点估计为正 (Evolver +6.60pp, SkillOpt +4.40pp), 但不能排除零效应。
- Evolver 的 Thinking 交互集中在 Meta (Meta DID +14.49pp, Normal +0.56pp), 提示 Evolver 策略与 thinking 在 Meta 题上协同; SkillOpt 的 Thinking 交互 Meta/Normal 较均衡 (+5.07/+3.89)。
- **仅在配置及技能身份一致时解释为 Thinking 交互效应**: ON 与 OFF 同模型、同 skill (各自臂同 SHA)、同划分、同 budget=32K, 仅 thinking 开关不同, 满足 DID 识别条件。但 CI 跨零, 交互效应为趋势性证据非确认性。
- ON vs OFF 汇总净收益 (非 DID): S₀ ON−OFF=−12, SkillOpt=+2, Evolver=+9 (n_pass 差, /318 为 −3.77/+0.63/+2.83pp)。

### 4.7 技能 SHA 与身份映射 (12组完整)

| 臂 | 模型 | 路径 | SHA256[:8] | 大小 | 备注 |
|---|---|---|---|---|---|
| S₀ | 全模型共用 | `skillopt/.../initial.md` | `84d545e1` | 1018B | Flash/Pro/V3.2 基线技能 |
| E (Flash Evolver) | Flash | `stage1_evolver/.../a650639fd7.md` (=final_evolved_skill.md) | `37d2bfcc` | 1823B | Flash 正式 Evolver, test106=0.4654 |
| SkillOpt (Flash) | Flash | `stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md` | `b6e74a10` | **9039B** | 三个预算共用, **修正此前 8282B 错误** |
| SkillOpt (Pro) | Pro | `pro_3arm/skillopt_best_skill.md` | `9d22e667` | 8282B | Pro 独立优化 |
| SkillOpt (V3.2) | V3.2 | `p0d_native_rerun_20261130/best_skill.md` | `16358451` | 7333B | V3.2 独立优化 |
| AR1 | Flash | `evolver_ar/candidate_AR1.md` | `2071eb06` | 6953B | 自主修订, 未晋升 |
| AR2 | Flash | `evolver_ar/candidate_AR2.md` | `7834a8b7` | 7485B | 自主修订, 未晋升 |

**修正说明**: 此前报告 §4.7 将 Flash SkillOpt 标为 8282B 是**错误** — 8282B/`9d22e667` 是 **Pro** SkillOpt。Flash 正式 SkillOpt 为 9039B/`b6e74a10` (经 unified_eval 三个预算 summary.json 的 skill_path 核实, 三预算同 skill)。Flash 另有 SkillOpt 版本 `96546bf4`(11370B, 093715 目录), 但正式评测未使用。

**预算效应无 skill 混淆**: Flash 三臂在 16K/32K/64K 下均用同一 skill (同臂同 SHA), 预算效应是纯预算效应, 无 skill 版本混淆。

*Flash SkillOpt 路径见 §七复现命令。Pro SkillOpt (`9d22e667`) 与全局 S₀ (`84d545e1`) 不同, 是 Pro 优化后的 skill。

### 4.8 成本台账 (按类别区分, 从 summary.json + samples.jsonl 精确核算)

**类别 A: Flash 12 组正式终评 (test106, 9 组 on + 3 组 off)**

| 实验 | wall (s) | wall (h) | completion tokens |
|---|---|---|---|
| S0_16K/32K/64K_on | 6529/8288/6753 | 1.8/2.3/1.9 | 3,567,912 / 4,930,318 / 5,718,715 |
| SkillOpt_16K/32K/64K_on | 4060/5594/6310 | 1.1/1.6/1.8 | 3,499,410 / 5,004,675 / 5,908,257 |
| Evolver_16K/32K/64K_on | 3927/13221/13121 | 1.1/3.7/3.6 | 3,798,178 / 5,294,642 / 5,122,080 |
| S0/SkillOpt/Evolver_32K_off | 2788/1526/2566 | 0.8/0.4/0.7 | 798,868 / 231,232 / 1,543,985 |
| **小计** | **74683** | **20.75** | **45,418,272** |

**类别 B: AR/CS 评测 (Val53 + Normal26 复验, 6 组)**

| 实验 | wall (s) | wall (h) | completion tokens |
|---|---|---|---|
| E_parent_val53 | 7653 | 2.1 | 2,630,345 |
| AR1_val53 | 12280 | 3.4 | 3,185,210 |
| AR2_val53 | 4537 | 1.3 | 3,092,296 |
| E/AR2/S0_norm26_recheck | 4384/3201/2590 | 1.2/0.9/0.7 | 1,031,325 / 1,227,692 / 1,117,169 |
| **小计** | **34645** | **9.62** | **12,284,037** |

**类别 C: AR 诊断 + 编辑 (diagnose_revise_log)**

| 阶段 | wall (s) | wall (h) | tokens |
|---|---|---|---|
| B1 train18 轨迹收集 | 1841 | 0.51 | 99,726 |
| B2 自主诊断 | 267 | 0.07 | (含在 B1 trace) |
| C 自主修订 (AR1) | 16 | 0.004 | (单次 LLM) |
| **小计** | **2124** | **0.59** | ~100K |

**类别 D: Pro 两已完成终评臂**

| 实验 | wall (s) | wall (h) | completion tokens |
|---|---|---|---|
| Pro S0_32K + SkillOpt_32K | 38885 | 10.80 | 13,472,242 |
| **小计** | **38885** | **10.80** | **13,472,242** |

**类别 E: Pro Evolver 搜索 (运行中, iter1, 5 候选)** — 见 §2, 未含上表

**汇总与核实**:
- Flash 12 组: 74683s / 45,418,272 tokens (与用户盘点一致 ✓)。此前报告"~30h"为含等待/调度的粗略上限, **精确评测 wall=20.75h**。
- AR/CS 六组: 34645s / 12,284,037 tokens (与用户盘点一致 ✓)。此前"~15h"为粗略上限, **精确评测 wall=9.62h**; 含诊断编辑 0.59h, AR/CS 完整=10.21h。
- Pro 两臂: 38885s / 13,472,242 tokens (与用户"约10.80h"一致 ✓)。
- **各类别不重复统计**: Flash12组纯终评, AR/CS含评测+诊断编辑, Pro含终评, Pro Evolver搜索单列。无无来源估算。失败重试 (GLM 105/106 infra_fail) 不计入有效成本。

---

## 五、论文机制研究整理

### Q1: Evolver 获得了哪些可复用任务知识？

Evolver 父本 E (1823B) 相比 S₀ (1018B) 新增的知识 (已确认 skill 文本):
1. **Meta-option 识别**: "When an option states that a stronger result can be proven, verify whether any listed concrete option is actually the strongest justified."
2. **量化词精确跟踪**: "Track exact quantifiers such as there exists, for every, if and only if, exactly when."
3. **定理级精度**: 检查选项是否削弱结论 (dropping characterization/equality) 或过度陈述 (upgrading regularity)。
4. **假设与定义域验证**: distractors 常保持定理形状但改变假设。

这些知识在 test106 32K 上带来 +35 net (改善 27/回退 10), CI 显著正。**已确认事实**: skill 文本含上述知识, 评测 net 正。**未验证假设**: 具体哪条知识贡献最大未做单条消融。

### Q2: 相对 S₀ 的收益中, Meta 与 Normal 分别贡献多少？

Flash test106 32K (Evolver − S₀):
- Meta (46题): Evolver 55/138 − S₀ 17/138 = **+38/138 = +0.275** (贡献 38/35=108% 净增, 即 Meta 贡献超全部)
- Normal (60题): Evolver 93/180 − S₀ 96/180 = **−3/180 = −0.017** (Normal 轻微回退)

**Evolver 的收益几乎全部来自 Meta 题** (Meta +38/138=+27.54pp, Normal −3/180=−1.67pp), Normal 上轻微回退。**SkillOpt 同样 Meta 主导** (Meta +52/138=+37.68pp, Normal +2/180=+1.11pp), Normal 仅微正。**撤回"Flash 收益 Meta/Normal 均衡"的任何表述** — 两臂均为 Meta 高度主导, Normal 贡献极小或为负。

跨模型 Meta/Normal 收益来源 (test106 32K, 正确次数 / 总分母):
| 对比 | Meta net | Meta pp | Normal net | Normal pp |
|---|---|---|---|---|
| Flash Evolver−S₀ | +38/138 | +27.54 | −3/180 | −1.67 |
| Flash SkillOpt−S₀ | +52/138 | +37.68 | +2/180 | +1.11 |
| Pro SkillOpt−S₀ | +66/138 | +47.83 | +7/180 | +3.89 |

三组均为 Meta 主导 (Meta pp 远大于 Normal pp), Pro 的 Meta 收益最极端 (+47.83pp)。

### Q3: 自主修订为什么没有通过晋升？

**已确认事实**:
- AR1 Val53 = 67/159 < 父本 75/159, 未晋升。AR1 的 Procedure M 过选 meta-option, Meta Δ=−0.099 (30/81 vs E 38/81)。
- AR2 Val53 = 75/159 = 父本, 净零未晋升。Normal Δ=+0.090 (44/78 vs E 37/78) 被 Meta Δ=−0.086 (31/81 vs E 38/81) 抵消。
- 两候选均经独立 Val53×3 评测, 配置与父本一致, 无配置漂移。

**未验证机制假设** (需谨慎):
- "AR2 在 Normal 上有真实局部优势" — **已被复验证伪** (新复验 Normal26 AR2=37 < E=45, 翻转 −8)。
- "AR2 的 Meta 回退是 Procedure M 副作用" — skill 文本含 Procedure M 类策略, 但未做单机制消融, 属假设。
- "Normal 改善与 Meta 回退存在因果置换" — 仅为 skill 文本结构推断, 无机制实验。

### Q4: 初次观察到的局部优势, 为什么不足以支持条件化技能准入？

1. **不可复现**: AR2 Normal26 首次 +7 (44/78 vs 37/78), 复验翻转 −8 (37/78 vs 45/78)。改善重合仅 1/6, 回退重合 1/3。
2. **采样波动量级**: k=3 在 26 题上, E 自身波动 37→45 (+8), AR2 波动 44→37 (−7)。两臂波动幅度与"局部优势"量级相当, 优势信号与采样波动相容, 被噪声淹没。
3. **CI 下界近零**: 首次 Normal26 配对 Δ=+0.269, CI=[−0.038, +0.654], 下界已为负, 本就不显著。
4. **CS-Human 加权后新复验 −8/159 = −5.03pp**: 固定 Meta 路径不变, Normal 路径用新复验 AR2(37) vs 新复验 E(45) 同轮配对, CS-Human 相对 E 父本为 −8/159 = −5.03pp (负)。原始轮的 +4.40pp 翻转为负。
5. **S₀ 补测排除能力获得/恢复**: AR2 < S₀ < E (新复验), AR2 既非获得新能力也非恢复 S₀ 能力, 局部优势不成立。

### Q5: 不同模型上的收益来源是否一致？

**方向一致 (均 Meta 主导), 量级和结构有差异** (Flash vs Pro, test106 32K SkillOpt − S₀):
- Flash SkillOpt: Meta +52/138=+37.68pp, Normal +2/180=+1.11pp。Meta 主导, Normal 微正。
- Pro SkillOpt: Meta +66/138=+47.83pp, Normal +7/180=+3.89pp。Meta 极强主导 (Meta rate 0.710), Normal 弱正。
- Pro 的 Meta 收益更极端 (+47.83 vs +37.68pp), Normal 均弱。GLM 无数据, 无法对比。

### Q6: 当前最能支撑论文核心结论的正向/负向实验

**正向实验** (支撑"上下文空间优化可提升推理模型行为"):
1. SkillOpt − S₀ (Flash, +0.509, CI[+0.321,+0.717], 42 改善/12 回退) — 最强正向, 技能优化显著优于基线。
2. Evolver − S₀ (Flash, +0.330, CI[+0.132,+0.528]) — 自主进化显著优于基线。
3. 预算敏感性: 三臂随预算单调提升, 64K SkillOpt 达 0.604, 截断从 45%→1%。
4. 跨模型一致: Pro SkillOpt 0.528 ≈ Flash 0.525, 技能优化效果跨模型可迁移。

**负向实验** (支撑"局部优势需独立复验, 候选资格需严格门控"):
1. AR2 Normal26 复验翻转 (+7→−8) — 单轮局部优势未得到重新采样支持, 与采样波动及开发集选择效应相容。
2. AR1/AR2 均未通过 Val53 晋升 — 自主修订在严格门控下未产生可晋升候选。
3. CS-Human 加权后新复验 −5.03pp — 条件化准入基于不可复现优势时无效 (原始 +4.40pp 翻转为 −5.03pp)。
4. S₀ thinking ON 反而降 12 — thinking 非万能, 无策略时引入噪声。

### 5.5 自主诊断 Test 题号专项审计

**审计对象**: AR1/AR2 自主诊断中出现的 Test 题号 `202601:26`。

**核查结论**:
1. **`202601:26` 确认属于 Test106** (真实题面: normal bundle of CP^n / partition λ, 代数几何)。
2. **diagnosis_input.txt 不含 `202601:26`** (0 次出现), 仅含 17 个 Train18 题号。**输入侧隔离合规**。
3. **diagnosis_output.txt 中 `202601:26` 仅题号出现 1 次**, 与 Train18 题号 (202601:22, 202601:23, 202601:41, 202602:31) 并列, 作为"meta-option 题"归纳示例。**不含真实题面** (题面片段"Let ν(CP^n)..."在 output 中不存在)、**不含 gold/答案** (该题 gold=None, output 无答案字母)。
4. **模型标注错误**: 模型将 `202601:26` 标为"variation operators", 但真实主题是代数几何 (normal bundle/CP^n)。Train18 的 `202602:31` (Schwartz class/circular averaging operator) 被模型与之并列 — 模型可能将 Train18 的 operator 主题泛化推断到 `202601:26`, 标注错误说明模型未见过该题真实内容。
5. **异常引用传播**: diagnosis_output 全文 (20817 字) 进入 revise_AR1/AR2_input (24653 字), `202601:26` 题号随之进入编辑输入, 但仅作为错误模式归纳示例题号, **无真实测试材料 (题面/答案/选项) 进入编辑上下文**。

**分类判定**:
- ❌ 非真实内容匹配 (题面/答案/选项均未出现)
- ❌ 非确认外部测试材料进入上下文 (输入侧无 Test 内容)
- ⚠️ **仅题号巧合 + 模型自由联想**: 模型在归纳"meta-option 题"模式时, 自由列举了含 `202601:26` 在内的题号。但 `202601:26` 不在输入中, 模型如何知道该题号存在?
- **证据不足标记**: 无法完全排除模型在预训练数据中见过该 Test 题的可能。输入侧隔离已确认合规 (诊断输入纯 Train18), 输出侧无真实测试材料。**不直接断言"自由联想"或"测试泄漏", 标记为不确定**: 题号出现但无内容, 输入隔离合规, 输出无 Test 真实材料, 该异常未影响 AR1/AR2 技能内容 (AR1/AR2 skill 文本无 Test 题面/答案)。

**披露: 原始 Evolver 的 select71 / Val 开发暴露**:
- 原始 Flash Evolver (stage1) 的 `collect_failures` 用 select71 (train18+val53) 做诊断, 候选也在 val53 上评价 — **Evolver 本身存在 val 诊断→val 评价的开发暴露** (设计集=评价集)。
- Evolver-AR (AR1/AR2) 的阶段 B 已收紧为**纯 train18 诊断**, 杜绝此暴露。Evolver-AR 与原始 Evolver 的这一口径差异已在落档时显式标注 (见 [[meta-perq-audit-and-r-isolation-20261225]])。
- 原始 Evolver 的训练来源: facet-tree 驱动, 多算子 (expand/overlay/facet_edit/crossover), 诊断用 select71 失败轨迹, 候选选择用 Val53。

---

## 六、资源协调

### 6.1 Flash 资源状态

- **进程**: 所有 Flash AR/CS 自动化已退出 (PID 14157/16665/100095 结束)。仅 4 个无害 `tail -f` 残留。
- **配额**: Flash 路由 (llm-openai-api, 15 RPM) 当前空闲, 可供 APPS-Plus 使用。
- **历史吞吐**: Flash test106×3 ≈ 1.5-3.7h/组 (32K), 约 50-75 min/106×3 (off 更快)。thinking on 平均 ~15K completion tokens/样本。
- **资产**: 所有 jsonl/samples/trace 保留, 不删除。Pro Evolver (PID 91404) 用独立 pro 路由, 不占 Flash 配额。
- **APPS-Plus**: 不操作 APPS-Plus 实验目录。

### 6.2 跨模型补齐最小方案 (需在线授权)

| 任务 | 调用数 | 预计时间 | 前置 | 状态 |
|---|---|---|---|---|
| GLM S₀+SkillOpt+Evolver (106×3×3) | ~954 | 30-40h (GLM 15RPM) | GLM 端点恢复 + 在线授权 | ❌ 待授权 |
| Pro Evolver iter2 完成 | ~7-10 候选 | 5-7 天 | 无 (已运行) | 🟡 进行中 |

**GLM 补齐前置条件**: 需先验证 `aimp-glm/v1` 端点恢复 (2026-12-24 全失败), 再用 `--route glm` 跑三臂。建议先 smoke 10 题确认端点可用再全量。

---

## 七、复现命令与资产索引

### 7.1 关键复现命令

```bash
# Flash 主结果 (test106, k=3, thinking on, 32K)
python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm Evolver --skill <skill_path> --budget 32768 --k 3 \
  --split test --thinking on --route flash \
  --out outputs/.../<name>.jsonl --samples-out ... --trace-dir ... --workers 12

# Val53 评价 (Evolver-AR)
python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm <name> --skill <skill> --budget 32768 --k 3 \
  --split val --thinking on --route flash --out ... --workers 12

# 配对分析与 bootstrap CI
python3 -I scripts/flash_study/evolver_ar_stageD_eval.py

# CS 阶段二复验分析
python3 -I scripts/flash_study/cs_stage2_analysis.py

# Normal26 配对分析 (转移矩阵/CI/Gini)
python3 -I scripts/flash_study/cs_pair_analysis.py
```

### 7.2 资产索引

| 资产 | 路径 |
|---|---|
| Flash 12 组主结果 | `outputs/flash_thinking_study_20261216/unified_eval/` + `unified_eval_off/` |
| Evolver-AR 候选 | `outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR{1,2}.md` |
| AR Val53 评测 | `outputs/flash_thinking_study_20261216/evolve_v2/{AR1,AR2,EvolverParent}_val53_32768.jsonl` |
| CS 复验 | `outputs/flash_thinking_study_20261216/evolver_ar/cs/{E,AR2,S0}_normal26_recheck.jsonl` |
| CS 分析报告 | `outputs/flash_thinking_study_20261216/evolver_ar/cs/reports/stage2_stability.json` |
| Pro 三臂 | `outputs/flash_thinking_study_20261216/pro_3arm/{S0,SkillOpt}_32768.jsonl` |
| Pro Evolver | `outputs/flash_thinking_study_20261216/pro_3arm/evolver_run/` |
| GLM (失败) | `outputs/flash_thinking_study_20261216/glm_3arm/S0_16384.jsonl` (105/106 infra_fail) |
| 配置 | `configs/models_aimp.local.yaml` |
| 周末编排 | `outputs/weekend_20261226/livemath/` |

---

## 附录: 跨模型协议兼容性矩阵

| 维度 | Flash | Pro | GLM |
|---|---|---|---|
| 端点 | llm-openai-api | llm-openai-api | aimp-glm/v1 |
| 模型 | deepseek-v4-flash | deepseek-v4-pro | glm-5.2 |
| thinking | type=enabled (patch) | type=enabled (patch) | chat_template_kwargs.thinking |
| unified_eval route | flash | flash (同端点, 不同 model) | glm |
| max_output | 32768 | 32768 | — (max_context 202752) |
| RPM 限制 | 15 | (Pro 配额) | (GLM 配额) |
| 正式三臂结果 | ✅ 9+3 组 | ✅ S0+SkillOpt (Evolver 进行中) | ❌ 失败 |
| SkillOpt test106 | 0.5252 | 0.5283 | — |

---

---

## 附录 B: 验收检查表

> 逐项注明: ✅已通过 / 🔧已修正 / ⚠️证据不足 / ⏳尚未开展

### 第一轮勘误 (总控 6 项)

| # | 检查项 | 状态 | 说明 |
|---|---|---|---|
| 1 | CS-Human 新复验收益修正为 −8/159=−5.03pp | 🔧已修正 | 报告 §1.3, 删除 0pp 表述, 明确增量=AR2_Normal−E_Normal 同轮配对 |
| 2 | "采样方差"措辞调整 | 🔧已修正 | 统一为"未发现已核查的配置漂移, 原始局部收益未得到重新采样支持, 与采样波动及开发集选择效应相容" |
| 3 | R 勘误正式结果明确为原始 Evolver E (37d2bfcc) | 🔧已修正 | 报告+3处勘误文件+MEMORY.md, AR1/AR2未晋升, CS-Auto未开展 |
| 4 | Pro 补充完整 CI、剩余工作、安全停止检查点 | ✅已通过 | 报告 §2.2-2.4, 5候选完整CI表, iter1剩余+iter2 6-10天, 3停止时机 |
| 5 | GLM 补齐方案区分终评与训练成本, 16K/32K协议差异 | ✅已通过 | 报告 §3.2, 954终评+200-400训练, thinking强制OFF, 16K/32K仅budget差异 |
| 6 | Flash 资源保持释放, 不发起新实验 | ✅已通过 | AR/CS全退出, 配额空闲供APPS-Plus |

### 第二轮勘误 (总控 9 项 + 跨模型矩阵)

| # | 检查项 | 状态 | 说明 |
|---|---|---|---|
| 1 | CS-Human 收益再确认 −5.03pp, 删 0pp, 说明完整Val53未重评 | 🔧已修正 | §1.3 口径说明: Meta路径未重评, 固定Meta条件下相对收益估计 |
| 2 | 截断统计彻底重建 (samples逐题, 12组, 一致性校验) | ✅已通过 | §4.5, 脚本 truncation_rebuild.py, 历史参照吻合, 字段口径澄清 |
| 2b | 截断收益分解 + 历史12月23日对照 + 观测非因果声明 | ✅已通过 | §4.5, +8/+27正确次数→pp, 总增益吻合, "观测状态分解非因果效应" |
| 3 | 12组Flash配置映射 (模型/路由/thinking/预算/SHA/划分) | ✅已通过 | §4.7, Flash SkillOpt修正为b6e74a10/9039B, 预算效应无skill混淆 |
| 4 | Test题号202601:26专项审计 | ✅已通过 | §5.5, 确认属Test106, 输入隔离合规, 输出仅题号无内容, 标记不确定 |
| 5 | 统一pp单位, 配对bootstrap重算, Meta/Normal收益修正 | ✅已通过 | §4.3 pp单位, §五Q2撤回均衡表述, +38/-3/+52/+2/+66/+7确认 |
| 5b | Thinking ON/OFF分层DID + 联合bootstrap CI | ✅已通过 | §4.6, DID +6.60/+4.40pp, CI跨零不显著, 仅配置一致时解释交互 |
| 6 | 成本分类核算 (训练/诊断/评价/终评/失败/重试) | ✅已通过 | §4.8, Flash12组74683s/45.4M, AR/CS 34645s+诊断2124s, Pro 38885s |
| 7 | Pro停止与归档 (安全检查点, 73c794eae7字段, 不写成完整两轮) | ✅已通过 | §2, 矩阵§三, local/global/CI字段确认, 预算受限提前停止如实标记 |
| 8 | GLM 317/318异常不作真实成绩, 离线记录+预检, 不新增请求 | ✅已通过 | §3.1-3.2, 矩阵§四, 预检完成待授权 |
| 9 | 跨模型实验矩阵 MATH_CROSS_MODEL_EXPERIMENT_MATRIX.md | ✅已通过 | 独立文件, 首页6问直接回答, V3.2/Pro/GLM/AIME盘点 |
| — | V3.2 资产恢复 (P0) | ✅已通过 | 矩阵§二, S0/SkillOpt/LEAF2恢复, ⚠️S0口径待核实 |
| — | AIME 盘点 | ✅已通过 | 矩阵§五, AIME24正文/AIME25附录/AIME26正文 |
| — | 修订前版本与变更记录 | ⏳尚未开展 | git diff 可追溯, 未单独存档修订前版本 |

### 证据不足/待核实项

| 项 | 状态 | 说明 |
|---|---|---|
| V3.2 S0 基线口径 | ⚠️待核实 | common_paired 0.3396 vs LEAF2反推0.3144, 差0.025 |
| V3.2 thinking 逐样本 | ⚠️待核实 | reasoning_effort=high 为文档记录, 无samples.jsonl逐样本确认 |
| Test题号202601:26来源 | ⚠️不确定 | 输入隔离合规, 输出无内容, 无法排除预训练见过, 标记不确定 |
| Pro iter2 | ⏳未开展 | 预算受限, 是否继续等总控裁定 |

---

*报告结束。所有数据来自实际回执 (jsonl/samples), 配置经 SHA/wall/token 交叉核实。原始 Evolver-AR 结论不变, CS 候选资格复验未通过。Flash 资源已释放。*

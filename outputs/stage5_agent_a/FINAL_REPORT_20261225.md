# Agent A APPS-Plus — A0fix-Extended 与持续学习机制诊断 最终报告（2026-12-25）

> 总控复核修订版任务书交付。产物目录 `outputs/stage5_agent_a/`。
> 本轮无新算法分支、无减少长度/知识数量、无额外 LLM 审核、Mini241 封存未动。

## 0. 交付清单与证据路径

| 文件 | 内容 |
|---|---|
| `gate_audit.md` / `gate_audit.json` | P0-1 Gate 复核（参照、绝对数、救回、回退、接受规则） |
| `resume_state_audit.md` | P0-2 状态恢复核对表 |
| `experience_pool_evolution.csv` / `pool_evolution.json` | P0-4 四轮经验池演化（R1–R4） |
| `knowledge_evolution_analysis.md` | P0-4 实现复核 + 知识积累分析 |
| `skillopt_evolution_analysis.md` | P1-5 SkillOpt 历史知识演化 |
| `paired_threeway.csv` / `paired.csv` / `discrepancy_summary.json` | P1-6 逐题差距 |
| `sustained_learning_diagnosis.md` | 持续学习诊断 |
| `scripts/stage5_a2_run.py`（含 `--resume-from`） | runner（A0fix-Extended 用） |
| `outputs/stage5_a2_ext_v1/A0fix/journal.sqlite`、`rounds.json` | R3/R4 训练产物（strict resume from main_v1） |
| `outputs/stage5_a2_ext_v1/skills/A0fix_ext_final.md` | 最终技能（R3 技能 66cf45fa4042） |
| `outputs/stage5_a2_ext_v1/mini_eval/A0fix_ext_dev/result.json` | 最终技能 Mini559 评价 |

## A. 已验证的实验事实

### A1. 四轮演化（A0fix-Extended，GLM-5.2，K=1，G=4，70 题/轮，gate 337）

| 轮 | 净收益(as rescue−regress) | 救回 | 回退 | 接受 | committed | 技能长度 | pool titles |
|---|---:|---:|---:|---|---|---:|---:|
| R1 | +16 | 46 | 30 | ✅ | dafd3d69779d | 3555 | 12 |
| R2 | +5 | 39 | 34 | ❌ | dafd3d69779d | (4522) | 13 |
| **R3** | **+23** | **45** | **22** | ✅ | **66cf45fa4042** | 4514 | 13 |
| R4 | +19 | 50 | 31 | ❌ | 66cf45fa4042 | (4518) | 13 |

- 最终接受技能 = R3 技能 `66cf45fa4042`（4514 字符），R4 未超过 best 23。
- R3 的 net 比 R1（+16）高 7，best=23。
- R3 的 pool 与 R2 99.5% 相同（同 13 titles，0 增 0 删）；R4 同理。
- 新增探索规模：560 次变体求解（2 轮 × 70 题 × 4），另有 distill 140 次、merge 2 次、compose 2 次、gate 674 次评价调用（R3+R4 各 337 共 674）、parent 140 次等。

### A2. Mini559（dev，n=559）最终技能评价

| 技能 | 通过 | 率 | 配对 vs A0fix（R1 3555） | 配对 vs SkillOpt |
|---|---:|---:|---|---|
| SkillOpt（17598） | 388 | 69.41% | +7.33pp (p=.00019) | — |
| A0fix（R1 技能，3555） | 347 | 62.08% | — | −7.33pp |
| **A0fix-Extended（R3 技能，4514）** | **344** | **61.54%** | **−0.54pp (p=.84, CI[−4.11,+3.04])** | **−7.87pp (p=4.6e-5)** |
| A0（历史） | 329 | 58.86% | −3.22pp | −10.55pp |
| S₀ | 325 | 58.14% | −3.94pp | −11.27pp |
| A2（12-24） | 306 | 54.74% | −7.33pp | −14.67pp |

- **Extended 与 A0fix 在 Mini559 上无差异（−0.54pp, p=.84）**；gate 上 R3 的 +23 vs R1 的 +16 未在 mini559 兑现。
- Extended vs S0 +3.40pp（p=.084，CI 跨零）；vs SkillOpt −7.87pp 显著。

### A3. 协议/状态复核（P0-1/P0-2）

- Gate 337（历史 Val 子集，S0 hard 207/130），参照均为历史 S0（sha 607686d272ae）。
  - A0fix R2 被拒：net 5 < best 16；A2 R2 被接受：net 4 > best 2（各臂 best 不同，不可横比）。
- 历史 baseline（S0/A0/SkillOpt）与 Mini559 协议可比（同模型/温度 0/max16384/同 system 模板/同 user 题面/evaluator 一致；基线为 Test 结果的子集）。
- 题集交集均 0：A0fix 训练 280 题 ⊂ Train；gate 337 ⊂ Val；dev 559 ⊂ test；verify 241 封存；SkillOpt selection 99 ⊂ Val（与 dev 0 交集）。
- 状态恢复：严格从 main_v1/A0fix 的 `rounds` 表重建（incumbent dafd3d69779d、pool sha 2b22ce9089c5、best 16、round 2、训练题序 prefix 一致）；R2 被拒的池仍传入 R3。新增 `--resume-from` 已离线验收。API 采样随机性不可逐位复现（同温度约定）。
- **发现（不改 Gate）**：a0fix merge 路径**无程序截断**，R2/R3/R4 池实际 13 条（prompt 说 at most 12）；R1 12 条。

### A4. 实现复核（P0-4）

- 每题最多 3 条 `<Experiences>`（模板 "Extract exactly 3"；R1–R4 每轮 210 条 = 3×70）；池容量模板 12（实际 R2+ 13）；merge 为 CROSS 模板（模型自判合并/淘汰，无程序去重、无独立 selection 调用）；被拒候选的池仍保留并传下一轮；池→skill 为 `compose_global_skill(parent, pool_text, v2=False)` 全文重写（父本每轮为 incumbent）。
- R1→R2 池：+3 标题（Execution Interface and I/O Contract / Graph and Spatial Model Verification / Multi-Objective and State-Space Expansion Constraints）、−2（Byte-Level I/O / Execution Interface 旧条）→ 被合并为 1 条；R3/R4 0 增 0 删。
- 8/12 R1 标题在 R2 原样文本保留；R2→R3→R4 池几乎不变（相似度 0.995）。

### A5. SkillOpt 历史（P1-5）

- `best_skill.md` sha `ec52b41543ff64b7` = `skill_v0015`，与 TEST_EVAL journal 的 skill_file_sha256 一致 → 17598 字符与 388/559 是同一技能。
- 20 步、6 接受/14 拒绝、785 题（40/步）、3055 调用、19.95M tokens、wall 4.6h；selection_eval 99 题，best 0.5354。
- 算法小节首次出现：step1 2 个（Parity Tracking, Deferred State Updates）、step3 8 个、step4 1 个、step9 5 个、step15 1 个；**纯增量保留**（v0001 的 5 小节在 v0015 全部保留）。
- 采用 patch（insert_after 单段），非全文重写；最终 17598 字符 + Common Pitfalls 5085 字符。

### A6. 逐题差距（P1-6，n=559）

| S0 | A0fix | SkillOpt | n |
|---:|---:|---:|---:|
| 1 | 1 | 1 | 264 |
| 1 | 1 | 0 | 23 |
| 1 | 0 | 1 | 30 |
| 1 | 0 | 0 | 8 |
| 0 | 1 | 1 | 45 |
| 0 | 1 | 0 | 15 |
| 0 | 0 | 1 | 49 |
| 0 | 0 | 0 | 125 |

- SkillOpt − S0：+94/−31（净 +63）；SkillOpt − A0fix：+79/−38（净 +41）；A0fix − S0：+60/−38（净 +22）。
- SkillOpt 在 S0 与 A0fix 都失败的题上过 49 题（占其对 A0fix 优势 79 的 62%）。
- A0fix 相对 SkillOpt 独有 38 题。
- 粗关键词分布：SkillOpt 独有 79 题多为 other/字符串/数组，与全量分布相近（关键词启发式，非官方题型标签，不作结论）。

## B. 由现有数据支持的机制判断

1. **A0fix 的共同修复有效**（+3.94pp over S0），但其知识结构是 12–13 条通用质量条，没有算法操作小节；这与 SkillOpt 的 20 个算法小节有 7.33pp 差距。
2. **持续积累在 R1 后停滞**：R2–R4 池标题 0–3 增/0–2 删；每轮 210 → 12–13 条（~94% 压缩）；池已饱和成通用清单。R3 的 gate 增益不来自新池知识，而来自 compose 把 R2 池已有内容写进技能（R2 candidate 被拒后才在 R3 生效），以及 gate 噪声（同池不同 compose 的 net 方差 ~±9：16/5/23/19）。
3. **全文重写转化不足**：约 12–13 条池条目每轮重写为 3.5K–4.5K 字符的「通用质量清单」，容量/结构不足以承载 20 个算法小节；R2 新增内容没有进入 R2 candidate（被拒），R3 才进入。
4. **gate（337 题，S0 参照）与 Mini559 的方向可以不一致**：R3 gate +23 是四轮最高，但 Mini559（344）低于 R1（347），说明 gate 门控的净收益噪声/选择偏差不可忽视。
5. **A2 操作保真失败**（12-24）：把具体操作写进 skill 会使 Mini559 显著变差（−7.33pp vs A0fix），即“抽象掉具体操作”不仅是过拟合问题。

## C. 尚未验证的机制假设

- 「用算法级操作条目充实池」（A2 的失败是保留了过窄的题级具体操作，不等于受控的算法小节如 SkillOpt 那样有效）未验证。
- 「更多轮数会继续提升」：R3 高于 R1 的 gate 但 mini 无提升，需要更多轮或更好的选择指标验证，本轮未做。
- 「全文重写 vs patch 结构更新」是 SkillOpt 差距的主因：仅相关（本轮的 R3 同池重写波动 ±9 提示重写不稳定），未做因果对照。
- 「gate 337 噪声」：已知同池不同 compose 波动，但未定量估计其与 99 题 selection 的差异。
- 未验证：门控接受阈值（net>best）是否应加回归保护（intra-gate）。

## D. 缺失资产和不确定性

- 无法逐位复现 API 采样随机性（R3/R4 仅在同一温度/slot 约定下运行）。
- R3/R4 的 resume 不是原 checkpoint 机制（manifest 变了：4 轮 vs 2 轮），而是从完整 `rounds` 表重建；已逐项校验 sha。
- 判题对池容量的软约束（模板说 12，实际 13）确认存在但未修（不中途改算法）。
- Mini241 verify 未用（封存）；Test2765 全量未跑（未授权）。
- 未做因果归因（如「R3 的哪一条内容导致 gate +23」），仅请求级观察。

## E. 下一阶段值得优先改变的唯一算法环节（建议）

**「全文重写（compose）的转换与选择」** —— 证据链：池在 R1 后饱和（12–13 条通用条），R3 的最高 gate 来自同一池的重新 compose，同池重写 net 方差 ~±9（16/5/23/19）；而 SkillOpt 的差距来自 20 个算法小节（多数来自早期 step 的 patch 累积）。
下一步唯一建议：**在 A0fix 的 compose 上做受控对照**——把「每轮对全池从父本全文重写」变为「将池中已存在但未进入当前技能的条目追加/替换进当前技能（增量合成），并保留原技能其余部分」，即测试「全文重写 vs 增量合成」这一环节；不可手写/复制 SkillOpt 的知识。
（备选若总控另定：在池容量与算法条目的受控加入上做一项 —— 但需事先确认，不与上一项并行。）

## F. 调用数、token、耗时（实际值）

| 项 | A0fix-Extended（R3+R4） | 参考：A0fix main_v1（R1+R2） |
|---|---:|---:|
| 逻辑调用 | 2078（rewrite 560, train 560, parent 140, distill 140, merge 2, compose 2, gate 674） | 2078（同构） |
| prompt tokens | 6.40M | 4.69M |
| completion tokens | 2.33M | 2.08M |
| 训练 wall | 09:44 → 14:54（约 5.1 h，8 并发；R3 stamp 04:36Z→R4 06:53Z） | 约 1.4 h |
| Mini559 评价 | 559 调用，约 45 min | 559 调用 |
| 新增模型调用（总计） | 2078 + 559 = 2637 | — |
| 成本（实际金额） | 无内置计价表，仅按 token 报（不编造单价） | — |

- R3：cand 通过 230/337（ref 207）net 23；R4：226/337 net 19。
- 560 次变体求解（2 轮 × 70 题 × 4）已按任务书执行；不包含 distill/merge/评价调用（见上）。
- Mini241 未启动（封存）；未做 R5/R6；未启动新算法分支。

# A0fix-AR1 周末预注册（2026-12-25 18:10 CST 写定；T₀ 尚未开启真实链路）

> 任务书：`outputs/stage5_agent_a/Agent-A_APPS-Plus_Weekend_20261226-27.md`。
> 本文件在任何 AR1 模型调用、任何新 Gate/Mini/Test 分数之前写定。除任务书第 6 节规定的
> 资源降级顺序（Direct 额外 241 → Direct → P 额外全量 → 正式 559 重测）以外不修改。

## 1. 固定参照（只读，哈希见 manifest.json）

| 版本 | 文件 | 文件字节 SHA256 前缀 | 技能 SHA（parse_skill 口径） | Mini559 | 用途 |
|---|---|---:|---|---:|---|
| S₀ | `outputs/stage5_formal_20261219/FINAL_FREEZE/S0.md` | `40c8886cc688` | `607686d272ae` | 325/559 | 协议参照 |
| A0 | `.../FINAL_FREEZE/A0_final_399d041c.md` | `70c4cf42f361` | `399d041c7d33` | 329/559 | 历史全文重写 |
| **P = A0fix R1** | `outputs/stage5_a2_main_v1/skills/A0fix_final.md` | `e532394be865` | **`dafd3d69779d`（3555 chars / 3559 B）** | **347/559** | **唯一修订父本** |
| EXT = Extended R3 | `outputs/stage5_a2_ext_v1/skills/A0fix_ext_final.md` | `04a1abd17aa4` | `66cf45fa4042` | 344/559 | 不可取代 P |
| A2 | `outputs/stage5_a2_main_v1/skills/A2_final.md` | `34374a43dffd` | `a44edc132ffc` | 306/559 | 历史变体 |
| SkillOpt | `outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md` | `ec52b41543ff` | file sha `ec52b41543ff…`（17598 chars / 17658 B；无 leading `##`，parse_skill 不适用，注入 = `## Skill\n` + lstrip 后全文） | 388/559 | 评分参照 |

- P 的注入文本：`SOLVER_SYSTEM_TEMPLATE.format(skill_section="## Skill\n"+P.render().strip()+"\n\n")`，请求 system digest `dd3cbf09fb17…`（len 3810），与 A0fix main_v1 R2 parent 调用一致（逐字节核对）。
- 历史 Gate337 回执：P = 223/337 vs S₀ 207/337（救回 46、回退 30、uncertain 0、net +16），见 `outputs/stage5_agent_a/gate_audit.json`。
- 模型：`glm-5.2`，route `https://aimpapi.midea.com/t-aigc/aimp-glm/v1`，Thinking OFF (`chat_template_kwargs.enable_thinking=false`)，stream=True。
  求解端：temperature 0.0，max_tokens 16384，K=1；编辑端保持 A0fix 原配置（A0fix 的 merge/compose/distill 为 temp 0.3；本周末诊断与修订为新增编辑调用：temperature 0.3、max_tokens 8192，单次，不做匹配重试以外的重试，见 §3）。

## 2. 唯一主实验：A0fix-AR1

1. 证据（父本 = P，来自 A0fix main_v1 R2 的 70 题 parent 调用，注入 system digest `dd3cbf09fb17`；母本程序 + 4 变体程序与执行结果全部在 journal）：
   - 每个变体 `hard/pass` 来自 R2 round record `items[qid].variants`（variant `pass` = soft，hard = pass>=1.0）。
   - 选 ~24 题（固定种子 42，`random.Random(42)` 洗牌后按类别优先级）：12 题 rescue（parent hard=0 且 ≥1 变体 hard=1）；6 题 protect（parent hard=1，优先含变体回退；不足补其余通过题）；6 题 hard-fail（全部 hard=0）；不足按预设顺序补齐。记录入选/排除原因。
   - 证据输入：题面（截取 ≤2500 字符）、真实接口（stdin/stdout）、P 的关键程序（完整 ≤3000 字符并注明截断）、执行结果（hard/soft/fail_reason 摘要），至多 2 个对照变体（优先不同成败或不同程序决策，各 ≤1500 字符并注明截断）。不含隐藏测试（stdout 期望）、参考答案、SkillOpt 文本、其他候选、Mini/Test 轨迹、任何评测集错题。
   - 隔离红线：只读 Train 数据；Test/Gate/Mini 题面绝不进入诊断/修订输入；诊断与修订独立上下文。
2. 诊断（一次；若 17 题 × 4 程序超过上下文则按任务书允许分批 ≤4 + 汇总 1）：任务书 §3.2 的“可直接用于诊断的提示词”原文 + P 全文 + 案例。输入上限 ~120k 字符（分批时每批 ≤40k）。
3. 修订（一次）：任务书 §3.2 的“可直接用于修订的提示词”原文 + 完整的 P + 诊断全文 + 可回查的关键程序证据（同批证据的压缩版）。要求输出完整技能正文；不做人工编辑，仅无损去除输出包装（fence）。校验非空、非截断（finish_reason != length）、与 P 字节不同；相同 → NO_CHANGE（进 P 冻结路线）。
4. 接受规则：不附加 LLM 审批、不人工注入知识、不限制算法名/条数、无长度惩罚；如未知则按任务书记录阻塞。

## 3. 两次决策（任务书 §4）

**训练晋升 = Gate337（历史 S₀ 参照）**
- net = rescues_vs_S0 − regressions_vs_S0 − uncertain（uncertain = s0_hard=1 且候选 infra）；gate_pass = net > P.net(=16) or (net == +16 and len(candidate.render()) < len(P.render()))。
- 每题一次、temp 0、max_tokens 16384、同一 evaluator（OS sandbox）；候选为 infra（empty code/空测试/超时）计入 uncertain，缺失回执不算回退。
- 只有 `candidate.sha256 != P.sha256` 才评 Gate；`AR1` 独立分支，不继承 Extended +23。

**最终选版 = Gate + Mini559**（`mini_dev`, K=1, 同协议 evaluator/题号/注入/解码；P 347 已核实）
| Gate | Mini559 | 冻结决定 |
|---|---|---|
| 晋升 | 348–354 | AR1（微小开发改善） |
| 晋升 | 355–364 | AR1（部分改善） |
| 晋升 | 365–387 | AR1（明显改善） |
| 晋升 | ≥388 | AR1（≥历史 SkillOpt 点估计） |
| 晋升 | ≤347 | P（Gate 改善未转化为开发收益） |
| 未晋升 | 任意 | P（若 Mini 更高记录排序不一致） |
| NO_CHANGE/弃权 | — | P（复用父本） |
| 技术故障/样本未齐 | — | 先恢复；到恢复上限 P 为可评价基准，AR1 单列未完成 |

- 任何情况下不根据复核分数重开开发。

## 4. 冻结后评价顺序（W/freeze 记录时间后开始，先读 Mini241，再读其余）

1. Mini241（`mini_verify` 241 题）作为正式评价首批（同一次正式批次内的首批；不重复 241）。
2. 全量 Test2765 其余 2524 题：先 1965 题（Mini800 以外），再 559 题（正式 K=1 复测；与历史开发分开报告）。
3. 若 AR1 被选中：先 Mini241 上补 P 对照（若尚无同协议 P 241 回执），随后条件允许补 P 在其余 ID 的同协议评价；若选 P，只做一套正式评价。
4. 条件性 Direct Evidence Synthesis：当且仅当 AR1 通过 Gate 且 Mini559 ≥ 365/559 且主版本与 P 复核资源充足时预登记（见第 5 节）。
5. 报告：Mini559 开发 / Mini241 冻结复核 / 1965 / 未参与开发子集 / 全量历史协议结果分列；披露 559 与 241、1965 的暴露（Mini 设计用于开发；1965 名义未参与开发但仍为 Test 题）；原四臂共同有效 2764 仅历史口径，新臂共同题号重新求交。
6. 统计：hard pass@1 主表；配对 95% CI = 按题号成组 bootstrap 重采样 10000 次 seed 42；双侧精确 McNemar。

## 5. 资源降级顺序（预先承诺，不在看分后调整）

Direct 的额外 241 → Direct 本身 → P 的额外全量 → 正式 559 重测。
时间：到截止时间（T₀+48h）停止新派发，保存未决与恢复点；已完成的保留。

## 6. 技术恢复（任务书 §6）

- 并发从 1 起步，稳定后升到 ≤8；RPM 8 软上限（本项目 GLM 路由历史 8 workers）。连续 3 次基础设施失败 / 前 10 或最近 10 中 ≥3 次 → 暂停新派发，在途结算，探针 1 个；退避 15/30/60 分钟；每 4h 低频探针，最多 3 次。
- 暂态失败：每个逻辑请求最多追加 2 次（底层已重试计入）。不批量 void/伪造 accept_infra/盲重发。
- 重判优先：对外部发出的请求落盘后，判题器异常时在原协议下重判保存的程序不重解。
- 复用键：mode/split/qid/skill 注入 sha/请求 body/role/round。
- 独立复测身份：Mini800 的 559 题在正式批次中另起 arm 名 `AR1r`（或冻结者名 + `r`），复用键与历史开发不同。

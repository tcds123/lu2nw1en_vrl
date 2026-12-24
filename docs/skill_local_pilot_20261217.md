# Skill-Evolver 下一版：以成功行为作为局部编辑的约束（待真实验证）

## 首次真实探索启动版 v2（未获批，未启动）

- **成功见证**：同路由是硬条件；依次按可观察的目标行为线索、题面 I/O 结构、仅同路由匹配，最多 3 条。记录匹配等级、命中的代码片段及 S0 相关规则或 I/O 线索。行为匹配只是启发式线索（如类型转换、边界访问、函数入口），普通 mismatch 不强推根因。失败证据与对照保持相同；无成功证据臂不会收到见证或其匹配线索。
- **筛选与研究复核**：筛选口径不变（覆盖完整、净救回为正、回退 ≤2），在复核前冻结每臂晋升决定。所有合法文本在同一 16×2 上复核，相同文本共用求解结果。此前复核作为第二道门，v2 按新要求只用于研究诊断，原复核比较线（回退 ≤4）仍用于报告筛选/复核不一致，但不得增减晋升。分别记录候选相对 S0 的差异及冻结策略（未晋升取 S0）的复核差异；两者的差即本面板上的选择影响。排序按完整覆盖候选的净变化，保留并显式比较并列。
- **审计**：SQLite 留存编辑器实际请求、诊断选样、最终文本及 diff。结果包含操作与状态、已有规则/编辑锚点、字面重复检查（不替代语义复核）、字符/字节/Qwen3 代理 token 差、目标救回、回退、两编辑臂共同配对差、每次用量及延迟。回退指 S0 已通过、候选失去通过，因此不属于以 S0 失败定义的目标救回集合。复核差异仅用于探索，不等于确认了编辑因果链。
- **冻结与测试**：v2 `outputs/skill_local_pilot_20261217_live_v2/config.json`，SHA-256 `a6b004f5c9044630f67efbc5bb25bf3d35e05dbfe320edc714079d05a88d877e`；v1 保留原路径和 SHA-256 `cc9fc6daaf571242f92ad22b385fec4280a52cc7e06a788d2d0188d8b46329cc`。题目、四臂、12/12/16、193 次、12M 保守挂账 token、时间、jail 与缓存边界不变。11 项单测通过（新增匹配优先级、冻结晋升、费用保护）；未重复完整 mock，未调用 API，未读取 Test。
- **费用**：本地路由配置没有费率字段；Stage 5 历史回执有 token 用量，`receipt_compact.json` 记录的 `cached_tokens` 均为 0，无金额或折扣。不能用另一网关的公开价替代当前 AIMP 账户费率。预计输入 **0.25–0.40M**、输出 **0.15–0.19M**，未核价前按未缓存 `0.25–0.40 × 输入单价 + 0.15–0.19 × 输出单价` 元。若可确认缓存折扣，实际按命中与未命中分别对账；本地 SQLite 命中不发新请求。预计 1.5–2h。
- **金额保护**：审批提供账户对应的保守费率（元/百万 token）与人民币总上限；写入运行账本，不允许续跑改价或改上限。每次新请求前按输入封包字节加预留和输出完整上限核算，不给缓存折扣，未知 usage 仍占全额；预计累计超限则不发送。它是本地保守限额，不是供应商硬账单限额；若费率有额外计费项或要求账单级保证，须确认它们已涵盖或使用网关侧硬额度。最终费用以账单核对为准，缺回执不报成 0。

```bash
# 仅在用户明确批准并确认费率、总上限后执行
python scripts/skill_local_pilot.py live \
  --out outputs/skill_local_pilot_20261217_live_v2 --approve-max-attempts 193 \
  --approve-max-cost-cny "$CAP_CNY" --max-input-cny-per-million "$INPUT_RATE" \
  --max-output-cny-per-million "$OUTPUT_RATE" --billing-source "$BILLING_SOURCE"
```

## 首页决策（历史 v1；不使用下方旧命令启动）

以下保留第一版离线记录。当前唯一启动配置与审批口径见上方 v2。

1. **选什么**：相同父本下，用最常见的一个可复现失败簇和同任务类型的成功实例，编辑一个已有文本片段（确实缺失才新增）。一次编辑调用，允许不改。
2. **最核心变化**：成功证据用来约束**同一次**分析、修改和保留行为，不再单独从成功案例蒸馏更多规则再拼接。只检查规则是否覆盖失败、不能从证据认定真正的认知根因。
3. **研究假设**：固定编辑预算、失败证据与晋升规则，增加邻近成功见证可保有救回并减少回退。现有 SkillOpt 已有 defect/lapse 提示与独立成功分析；本实验的新变量不是发明这两个概念，而是在一个局部补丁中直接比较成功与失败。若没有改善，不能仅因产出更短就声称算法有效。
4. **离线验证通过**：8 项单测；mock 全程执行 193 条请求路径、实际模型 API **0**，真实 jail 判题约 49.5s；同目录复跑 193 次缓存命中、0 次新请求、约 4.7s。用 Round 3 真实冻结分数核对 Step 3/8 相对 Step 2 的 11/7、6/5 救回/回退及回退集合不交；mock 分数不是算法效果。
5. **复用**：Stage 5 HTTP/SSE、SQLite Journal、Round 3 判题与 jail、SkillOpt 原生 analyst/merge 模板和补丁应用。停止挂接多算子、分层蒸馏/合并、长期记忆更新和历史缓存的分数复用。
6. **真实申请**：GLM-5.2 / APPS-Plus 一轮，最多 **193 次**，无自动重试。序列运行预估 **1.5–2h**；超过约 2h 不再发新请求。预算与价格公式见下文。
7. **决策产出**：先看合法且有效的补丁、目标类救回、判题覆盖，再看相同 review 题上有无成功证据导致的回退差。如果目标失败根本未出现、两法生成同一文本、或拒绝全部补丁，则不算核心假设被否证。
8. **最有信息的下一步**：编辑不同但没有回退改善时，不增加算子；先检查是否成功证据同路由但不够相似、或候选只重复已有规则。依据失败信号选固定的新探索块，做一次预先定义的复测；若仍无改善，保留简单错误反思，停止该变量。在预算内未出现目标失败或 transport 太差，先修取样/吞吐，不据此调编辑算法。

## 单一实现与对照

- A `S0`：新的共同基线：仓库 APPS-Plus `initial.md` 作为明确加载的可编辑起点，外壳放入不可编辑的任务入口。不是历史 SkillOpt 实际为空的技能组件，因此历史缓存不能当本轮公平基线；首轮全部重新采样，之后仅复用同任务、同消息、同角色和同 run 的 journal receipt。逐题系统文本、技能和完整 messages 的 SHA 一并留痕。
- B `skillopt`：**同协议 SkillOpt 单步近似**。原生失败/成功 analyst、final merge、apply patch，分别一小批、最多一处最终改动；合并最多一次，没有多步历史乃至 optimizer rank。共享新 S0、求解预算和门槛，报告多出来的两次编辑成本。不能把这一臂的结果写成打赢完整原生 SkillOpt 训练；若 pilot 有前景，扩大阶段接完整 SkillOpt 训练，预先冻结同时比较求解次数、token 及真实费用。
- C `contrast`：共同父本 + 最常见的可匹配失败簇（≥2）+ 同类成功见证（≤3），编辑器引用待修规则与保留见证，操作最多一处。coverage=lapse/conflict 时拒绝 append 重述；不确定可空操作。
- 消融 `failure_only`：与 C 相同失败、父本、提示模板、补丁预算、筛选与复核，只去掉成功实例（不要求引用看不见的证据）。这是核心机制对照；与 B 的差异不止一个因素，不做归因。提示增加的输入 token 是机制成本，单独计量。

```text
observed = S0.solve(diagnosis_panel)
fail, success = recurring_failure_with_same_route_success(observed)
if evidence_too_thin: stop_without_edit
candidate[B] = native_failure_analyst + native_success_analyst + native_merge
candidate[C] = bounded_editor(S0, fail, success)
candidate[D] = bounded_editor(S0, fail, [])
screen = paired(S0, candidates, screening_qids, repeats=1)
freeze screen decisions
review = paired(S0, every_valid_candidate, review_qids, repeats=2)
admit iff both panels have full matching coverage, positive net rescue and below frozen regression cap
```

复核还测筛选未过的合法补丁，是为区分编辑器机制和门控，不是候选再优化；它们不可晋升。筛选 12 个重复前题目允许 ≤2 回退，复核 16×2 次观察 ≤4 回退；均为本轮操作阈值，**不是统计界限**。筛选和复核独立于本轮诊断但不是全新数据。目标救回指相同 route + S0 实际触发同一失败签名；没有目标样本时呈现分母为 0，不做成功率解读。记录 rescue/regress、net、每题两次差值、route 分组、合法/弃权率、实际可比 token 和墙钟。两次回答绝不当作 32 道独立题。Provider 未提供可靠 seed，重复是两次调用，不假设独立或在温度 0 下必然给出不同样本。

## 实现、复用与必要判题

| 处理 | 代码 |
|---|---|
| 新增一条流程，不改冻结代码 | `scripts/skill_local_pilot.py`（选择、冻结配置、编辑约束、并排求解、晋升、授权闸） |
| 只读复用 | `scripts/stage5_run.py` 的 Journal / lock / 保守预算；`scripts/stage5_live.py` 的 GLM SSE transport 与本地配置；`for_review/code/skillopt_core/optimizer/skill.py` 的 `apply_patch_with_report` 与本机安装的原生提示模板 |
| 复用已验证的契约 | `round3/scripts/replay.py` 的 `Eval.stdin`、`Eval.strict`、`Jail`，固定 99 题历史面板里经验证的路由，排除 q4870/q6775；本次只对选入的函数题参考解做 preflight。普通题以历史截断后用例为准，预检输入输出数量。逐用例执行，`empty_code`/错误/限时是模型侧，数据契约异常及网络失败不是模型失败；OS/jail 异常停止而不是判错。 |
| 离线验证 | `scripts/test_skill_local_pilot.py`、`scripts/skill_local_pilot_mock.py` |

函数调用模式在发送给 solver 前已确定，不从候选源码推断执行入口。Round 3 结果帧是受控本地判题协议，不宣称是对任意恶意提交的安全证明。本实验不使用函数 fallback、D5 旧 stdout 全文解析或外部缓存；Test 路径不传给任何组件。

## 最小真实实验申请（未获批准、未启动）

40 道 Bolton 历史 Val（12 diagnosis、12 screen、16 review；函数 4/4/6），题级互斥、固定种子，从 Round 3 共同面板选择；排除题只为契约，不依据候选效果选择。先行 12 次 S0 诊断；若无 ≥2 条同类失败且同类成功，不再花后续费用。调用最大 12 diagnosis + 5 editor + 48 screen + 128 review = **193**，合法候选才运行，重复技能共用同题 receipt。统一 GLM-5.2 thinking 参数（请求关闭）、抽样温度 solver=0/editor=.3；solve cap 16384/editor 4096。输出 token 上限 **3,100,672**，保守输入字节挂账+输出预算总上限 **12M**，不是费用实际账单。

先验参考 `docs/stage5_core_start_readiness_20261217/README.md`（solver 约 1.0–1.7k 输入、约 0.8k 输出；新编辑证据更长）与 `docs/stage5_appsplus_smallbatch_20261216/receipt_compact.json`（10 条 parent/train，延迟中位 29.4s/均值 31.9s）。按 188 次 solver 加最多五次 editor，预计 **输入约 0.25–0.40M / 输出约 0.15–0.19M**，约 **0.40–0.59M tokens**。相同路由既有小样本外推，不能保证 provider 开关实际服从或预测长尾。费用 = 输入百万 token × 实际输入单价 + 输出百万 token × 实际输出单价。仓库无实际 GLM 单价，不报虚构总金额；请审批方确认账单单价或授权上限。每请求最多 90s；顺序发送、请求最小间隔 3s、无重试，遇限流或鉴权异常停止；累计 attempts 以 SQLite 为准，运行窗口达限停止发新请求，不自动开启新窗口。

```bash
# 无 API：本地流程和可恢复性
python -m unittest discover -s scripts -p test_skill_local_pilot.py -v
python scripts/skill_local_pilot.py dry-run --out outputs/skill_local_pilot_20261217_dry_verified

# 无 API：生成冻结配置
python scripts/skill_local_pilot.py prepare --out outputs/skill_local_pilot_20261217_live

# 仅在明确审批后执行；不使用 mock 的目录
python scripts/skill_local_pilot.py live --out outputs/skill_local_pilot_20261217_live --approve-max-attempts 193
```

实际执行依赖 Stage 5 jail 权限、本地 GLM 路由凭据与审批；本机 jail 已通过离线预检，本地凭据配置形状及路由/模型名一致，未以任何 HTTP 请求验证凭据效力、当前配额或限流。正式 `prepare` 已生成冻结配置，未建立真实运行账本。成果仅是探索性机制证据。若要进入论文确认性实验，另行取得未用于算法选择的数据、落实完整 SkillOpt 对照和预算匹配，不能累积重拆历史 Val 后当独立确认。

---
name: runF-flash-thinking-direction-20261210
description: Flash V4.1 Thinking 方向修正 — 用户裁定继续 Thinking 不退回 non-thinking; 强制流式+16K/32K+effort=5; 全零 S₀ 作废
metadata:
  type: project
---

# Flash V4.1 Thinking 方向修正 (2026-12-10)

用户裁决: **Flash 继续采用 Thinking 模式, 不退回 Non-thinking**。目标验证 Skill 自进化能否在 Thinking 推理模型上 work, 而非退到熟悉的 non-thinking。

## 正式口径 (历史结论更正)
> 已证实 Thinking 接口支持、流式推理正常; 细粒度强度控制 (reasoning_effort) 未观察到明确梯度; 部分定理题推理成本极高。尚不能认定模型推理本质发散。此前因读取超时产生的全零 S₀ 不属于有效准确率结果。

## 配置要求
- 模型 `volcengine-deepseek-v4.1-flash`, 经 `aimp-glm/v1` route + glm-5.2 key。
- 强制流式 (`qwen_stream_patch` + 出站 `stream:true`); thinking payload 格式 `chat_template_kwargs={"thinking": true, "reasoning_effort": 5}`。
- 上下文 ≤128K; reasoning_effort 固定 5 不再扫描; 输出预算优先 16K→32K。
- 允许长时推理, 不把持续输出误判为卡死。
- 正式进化: 从 S₀, v2-full, 2 轮, n_parallel=4, eval_k=3, Evolution Tree + 历史择优回退, 无累计上限, 全部 Skill 同一 Thinking 协议。

## 代码改动
- `scripts/runF_flash_thinking_launch.sh`: 默认 MAX_TOKENS=16384, EFFORT=5; 装 **stream + force-stream + thinking-payload** 三补丁 (此前仅 thinking-off, 缺 stream patch → 非流式超时→全 0 = 旧 S₀ 全零根因)。
- `scripts/runF_flash_thinking_patch.py` (新): enable_thinking→thinking/effort 文档格式改写。
- `scripts/runF_flash_thinking_probe.py` (新): 走正式 run_one, 少量真实 val 题在 16K/32K 各跑一次, 记录 em/finish/截断/推理字符/耗时, 定预算。

## 当前状态 (2026-12-10 16:04 起)
- 小规模 probe 启动 (3 道真实 val 题 × {16K,32K}, workers=6), 处于长推理流式阶段, 等待结果定预算。
- 遗留 GLM APPS-Plus 实验 (PID 44146 家族, `xmodel_glm_arm_traj --arm soft`) 仍在跑, 共享 glm route; 用户认可 Flash RPM=20 并行直连。

## 关键实测结论 (2026-12-10 晚, 硬证据)
- **Issue #199** patch 顺序错→出站 stream:False→读超时→全0, 已修 (stream patch 内层 + 最外层 fix stream:True+thinking payload)。
- **Issue #200** probe 未设 `QWEN_CHAT_MAX_TOKENS`→config.max_tokens 默认 8000→16K/32K 实际都发 8000, 已修。
- **max_tokens 完全被 respect, 无 8192 封顶**: 单题 202602:41 64K 探针 `completion_tokens=65536`(打满), finish=length, content=0, 推理 249K chars, 2056s。
- **非 Thinking 对照 (202512:25, 16K)**: 674s, ct=16384(满), finish=length, content=0, reason 63K chars。→ **关闭 thinking 一样长、一样答不出**, 不是 thinking 制造了长推理; 是这批定理题本身对 V4.1-Flash 极难。
- **所有已测题 (thinking/non-thinking, 16K/32K/64K) 均 finish=length content=0 em=0**; 推理字符随预算增长(16K→~11万, 64K→~25万) = 打满而非自然收敛 → "该收敛不收敛"正是 Evolver 可优化失败模式。

## 用户方向 (2026-12-10 最新裁决)
- 保持 Thinking 不退回 non-thinking, 不换数据集, 暂不扩 128K。
- **把过长推理/预算耗尽/无法作答作为 Evolver 要优化的失败模式**; length 截断纳入失败诊断, 完整保存推理证据按需提取关键片段; 基础设施超时不计数学失败。
- 不预埋"先给答案/限思考"规则, 让 Evolver 自主发现。
- 固定 16K 或 32K, 少量真实候选进化观察正确作答率是否提升; 出现有效信号再冻协议跑 v2-full。
- 准确率主目标; 完成率/截断率/token/耗时辅助; 不因推理缩短就判更优。正式实验用完整 select71/test106, 不按难度筛题、不用测试集调参。保留完整进化树, 不加复杂算子, 不设累计硬限。
- GLM 遗留继续, 完成后串行起 LiveMath GLM。

## 进行中
- 代表性 16K thinking 抽样 (6 题: 202601:45 短/202602:12 短/202512:51 中/202511:19 中/202512:38 长/202512:2 长), 测可作答率。
- 待跑 `--dump-reasoning` 证据采集做离线轨迹分析 (重复推理/路径切换/目标偏差/是否做了不必要的完整证明)。

## 关联
- [[runF-evolution-tree-20261209]] / [[runF-crossmodel]] 通讯
- `docs/runF_flash_thinking_20261210.md` (§10 正式更正, §11 落地改动, §12 预算定位)
- Issue #199/#200 `docs/phase2_issues_20261209.md`

## 最终结果 (2026-12-11 完成, 情况C)
- 12-14 离线复核（0 API）：92 calls / 8.4h / 0 超额；87 条 `length + content 空` 日志混含 82 条长推理与 5 条和 2048-token 优化调用吻合的短推理，不能记作 87 次 32K 作答。
- 5 次算子尝试，实际 3 个候选入评（2 facet_edit + 1 全局 expand）均 Δ=0、CI 下界=0、0 晋升；best=S₀ (hash 68571cb2a6)。Hypotheses 编辑未过护栏；第二个 expand 未过单段检查。
- 三分支标签合计 Meta-options 5、iff 1；关键词分类（含默认回退）不是模型行为或截断成因的验证。
- expand 新段确实生成六步程序，但 6 道 select 上候选与 S₀ 均未作答，端到端评分没有区分度；已作答准确率不可估。运行目录无逐条完整 reasoning/usage，不能推断模型没执行策略、策略正确或必然无效。
- 详细: `docs/weekend_report_stage1_flash_20261211.md`, `paper_results/flash_thinking_failure_evo/README.md`。

## 2026-12-14 针对性根因调查重启（非完整进化）
- 方案与官方参考核查：`docs/flash_thinking_rootcause_20261214.md`。冻结 select `202601:45`/`202512:51` × A/B/C，32K、effort=5、temperature=0.3、shuffle=0；重建同一 Hypotheses 编辑的 Thinking ON/OFF，2048、temperature=0.8。共 8 次生成上限，无自动重试。沿用历史短题仅作接口正对照；C 是人工诊断。
- 确认优化代码实际也走 `chat_target`，全局 Thinking patch 同时覆盖两侧。诊断 runner 使用逐请求配置，不改正式运行。官方 effort 是软文本，服务端部署/模板/effort 注入/原始边界尚未证实。
- 用户批准 Flash 单请求与 GLM 并行，最终 10/10 HTTP 200：两题 × A/B/C/D Solver 0/8 可评分、0/8 正确，八次均 `length` / 32768 tokens；D 将推理放入 content，不产出最终标签。两种聚合逐请求一致。Optimizer ON 835 tokens 干净完成；OFF 1300 tokens 完成且结构护栏通过，但草稿和字面 `</think>` 混入编辑。合计 264,279 completion tokens，约 2h24m 请求耗时，0 重试。不宣称已找到服务端根因或恢复方案。详见报告及 `outputs/xmodel/flash_rootcause_20261214_abcd/`。
- **异常发现 (12-14)**: RQ3 Pro 正式测试 (PID 40889, 12-13 启动) 卡 2673/2765 一天半, 5xx 数百, 持续烧 API — 待用户决定是否止损。

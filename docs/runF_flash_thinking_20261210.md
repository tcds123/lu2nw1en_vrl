# Run F — DeepSeek-V4.1-Flash Thinking 实验 (2026-12-10)

> 用户裁决: 优先 Flash(V4.1) Thinking, GnLM LiveMath 暂缓, Pro 暂缓。v2-full 搜索不变, 加 Thinking 推理证据处理。

## 1. 接口能力实证 (2026-12-10, 少量真实调用)

| 项 | 结果 | 证据 |
|---|---|---|
| **真实模型 ID** | **`volcengine-deepseek-v4.1-flash`** (及 `-1017`) | `/models` 端点 |
| **路由** | **`https://aimpapi.midea.com/t-aigc/aimp-glm/v1`** (glm route!) + **glm-5.2 的 key** | 200; 用 flash/pro/v3.2 key 均 401"该算法未授权" |
| max_tokens | **128000** 上限, **recommended 64000** | /models |
| **Thinking 开关** | `chat_template_kwargs.enable_thinking: true/false` | true→reasoning 分离; false→内联 content |
| reasoning 返回 | thinking-on: **`message.reasoning_content` 独立字段**; thinking-off: 推理内联在 `content` (带 "**Reasoning:**" 前缀) | 实测 |
| finish_reason | 正常 `stop`; 截断时 `length` | 实测 |
| usage | prompt_tokens / completion_tokens 有; `completion_tokens_details`(reasoning_tokens) 为 None | 实测 |
| 64K 输出 | `max_tokens:65536` 接受, finish=stop | 实测 |
| 旧 alias `deepseek-v4-flash` | 经 llm-openai-api route + flash key 可用 (HTTP 200), 但非 v4.1 | 实测 |

> ⚠ **关键配置**: 启动器需把 v4.1-flash 的 base_url 指向 **aimp-glm/v1**, 且 api_key 用 **glm-5.2 的 key** (flash key 无权限)。

## 2. 评分链路改造点 (Thinking 需做的事, 不改搜索)

现状 `run_one` (tf_global_v2_math): `chat_target(max_completion_tokens=4096)` → `math_evaluate(content)`; **丢弃 reasoning**。
Thinking 需要的增量:
1. **max_tokens → 64000** (Thinking 推理长; 4096 必截断)。按模型能力。
2. **采集 reasoning_content**: 经 `chat_target(..., return_message=True)` 或新增 capture 钩子, 拿到 message.reasoning_content。
3. **完整保存**: 推理轨迹/最终答案/token/finish_reason/结束状态 → 落 jsonl (不进 prompt)。
4. **区分异常**: finish=length(截断) vs 数学错误 vs API 异常, 分别标记 (run_one 已有 n_error/fail_reason, 需区分 truncation)。
5. **失败证据精简**: 进化 prompt 只喂「题目 + 最终答案 + 正确性 + 关键推理片段摘录」, **不喂全量推理**; 允许 Evolver 自主发现推理策略 (不预埋规则)。

约束: 评分用 content (reasoning 已分离, content 是干净答案); eval_k=3 投票照旧; CI 门控照旧; v2-full 搜索机制不动。

## 3. 正式实验配置 (沿用 v2-full)

| 项 | 值 |
|---|---|
| 模型 | volcengine-deepseek-v4.1-flash (thinking ON) |
| 路由/key | aimp-glm/v1 + glm key |
| 起点 | 原始 S₀ (独立, 现场重算 S0 cache) |
| 搜索 | `--v2-full` (全部 v2 机制: expand/overlay/crossover/dynamic_registry/facet_adaptive/merge_prune/rescue/veto/facet_group_admit) |
| 轮次/并行 | 2 iter / n_parallel=4 / eval_k=3 |
| 输出预算 | 64000 (实测后冻结) |
| 上下文 | 单次 ≤128K (输入+推理+输出), 64K 输出预算留余量 |
| 持久化 | Evolution Tree / Fork / Resume / Rollback / Unified Select |
| 并发 | ≤30, 遵守 RPM/TPM |
| 硬限 | 无累计 calls/token/时间上限; 完整记账 + 异常保护 |
| 选择 | select71 历史择优, 冻结后 test106 |
| 一致性 | S₀/候选/最终 Skill **同一 Thinking 协议**, 不混用 non-thinking 缓存 |

## 4. 待实现 (最小改动)
- `run_f.py` 增加 `--thinking` 模式: max_tokens=64000, 目标/评分侧 enable_thinking=true, 路由指向 v4.1-flash。
- `run_one` 采集 reasoning (capture 路径), 落 `reasoning_samples.jsonl` (题目/答案/正确性/关键片段/token/finish_reason)。
- 失败证据组织: 只用内容摘要 + 正确性进 PATCH_TEMPLATE, 不拼全量推理。
- 截断识别: finish_reason=length 标 `truncated` (非 API 异常, 不重试掩盖)。
- 不新增搜索算子; 不改门控。

## 5. 收尾
- 两轮后 select71 择优 (Last Global vs Best Checkpoint, 不碰 test106), 冻结后 test106 终测。
- 目标: 验证 Thinking 模式下 Skill Evolver 能否产生相对 S₀ 的正向效果; 不强制超 SkillOpt。

---

## 6. 验证进展 (2026-12-10, 实测)
- ✅ 模型 ID/路由/thinking 开关/reasoning 返回/64K 输出 全部实测确认 (见 §1)。
- ✅ 直接 `chat_target_message`: content='391' + reasoning_content 340c + finish=stop 正确。
- ✅ 评分链路: math_evaluate(content) 正常 (reasoning 已分离, content 是干净答案)。
- ⚠ run_one thinking 分支: 单题旨在 RPM 争抢下超 300s timeout → 已加 `TF_RUN_ONE_TIMEOUT`(600) + `TF_RUN_ONE_MAX_TOKENS` env; 机制正确, 慢是资源竞争。
- ⏸ **等待遗留 GLM APPS-Plus 实验 (xmodel_glm_arm_traj, 共享 glm route) 跑完** ([33/70] 推进中, 慢), 再启 Flash 正式实验, 避免 RPM 争抢 (用户要求)。
- 代码已就绪: run_one 采集 reasoning (TF_CAPTURE_REASONING), qwen_backend 新增 chat_target_message (加法式), run_f --v2-full, runF_flash_thinking_launch.sh (含冲突守卫: 遗留 GLM 在跑则拒绝启动)。

## 7. run_one 链路实测 (verify3, 8K 预算)
`RESULT pass_rate:0.0 agent_ok:True | reasoning_chars:29121 finish_reason:length truncated:True`
- ✅ 链路完整跑通 (agent_ok, 无异常)。
- ✅ 截断正确识别: finish=length → truncated=True (非数学错误, 非 API 异常)。
- ⚠ 8K 输出预算 **不够** (推理 29121 chars 被截) → 正式实验用 65536; 若仍有截断, 记 truncated 不重试掩盖。
- 说明: 该题因推理截断未答对 (em=0), 属真实"截断"类别, 非评测错误。

---

## 8. 关键更正 (2026-12-10): thinking 参数生效 + 非流式超时误判 (撤回"不支持/发散")

**之前错误结论撤回**: "接口不支持 thinking / 定理题发散卡死" — 均不成立。

### 8.1 reasoning_effort 参数格式 (文档格式, 实测生效)
`chat_template_kwargs = {"thinking": true, "reasoning_effort": N}` (N 可 int 或 "low"/"high")。
- 注意是 `thinking` 不是 `enable_thinking` (后者我早期用错 → reasoning 不分离)。
- thinking=true 时 message.reasoning_content 正常分离; thinking=false 时 0。
- 短证明题 sweep: off 0c / int5 5267c / low 4337c / high 3661c / int100 3906c → **参数生效但无单调细粒度** (5-100 区间长度相近 3-5K)。

### 8.2 真实定理题"超时"实为**非流式读取超时**, 非卡死 (决定性证据)
题 202602:16 (off 非流式 = 6.8s)。thinking int5 **非流式** 240s 读超时 → 误判"卡死"。
**流式实测** (同一请求 stream=true): reasoning **持续稳定增长** ~100 chars/s:
`15s 1316c → 90s 9400c → 180s 18048c → 260s 25749c` (content 仍 0, 还在推理)。
→ **模型在正常推理, 只是这题推理极长 (>26K chars 未结束)**; 非流式等服务端算完才发 → 读超时。

### 8.3 结论与影响
- 接口**支持**细粒度 thinking; 真实定理题 thinking 成本高但**可控可用** (需流式 + 大超时 + 可接受长推理)。
- Evolver 评分侧**必须走流式读取** (否则非流式读超时误杀), 且须采集 reasoning (已实现 TF_CAPTURE_REASONING)。
- 待定: 单题 thinking 完整耗时 (流式中) — 决定 S0 预计算/进化总成本可行性。

## 9. 流式隔离测试结论 (2026-12-10, 硬证据)
真实题 202602:16 + int5, stream=true, 持续推理速率 ~120 chars/s, content 全程 =0:
`30s:3.3K → 120s:14.4K → 240s:27K → 300s:33.7K → 361s:40K chars...` (未收敛)
- ✅ 流式 chunk 持续到达, **不是卡死**; 可突破 300s (非流式 run_one 会 ~300s 失败→计0)。
- ⚠ 推理**无收敛迹象**, content 直到 64K token 上限前一直为 0 → 单题可能 **~30 分钟**。
- ⚠ reasoning_effort 5/50/75/100 对推理长度**无细粒度压制** (都 3-5K 短题; 真实题都发散)。
- 结论: thinking 在 LiveMath 定理题上**成本极高** (单题 >5min, 可能至 64K 截断)。Evolver 若用 thinking 需: 流式读取 + 大 timeout + 接受数十小时/高 cost。

---

## 10. 历史结论正式更正 (2026-12-10, 用户裁定口径)

此前 §8/§9 中基于非流式读取超时得出的推断作废。以硬证据为准, 正式结论为:

> **已证实 Thinking 接口支持、流式推理正常; 但细粒度强度控制 (reasoning_effort) 未观察到明确梯度; 部分定理题推理成本极高。尚不能认定模型推理本质发散。此前因读取超时产生的全零 S₀ 不属于有效准确率结果。**

要点:
1. **接口可用**: `chat_template_kwargs={"thinking": true, "reasoning_effort": N}` 生效, `reasoning_content` 正常分离, 流式 chunk 持续到达 (非卡死)。
2. **强度梯度不明**: effort 5/50/75/100 推理长度相近 (短题 3-5K chars), 无单调细粒度控制。
3. **成本高但未证明发散**: 部分定理题推理数千秒级、可能触 64K 上限; 这是"成本高", 不等于"本质发散"(发散需更接近收敛的证据)。
4. **全零 S₀ 作废**: 旧非流式 run_one 在 ~300s 读超时 → 全 0, 是**评测链路缺陷**而非模型准确率, 不得作为基线。

### 10.1 方向修正 (用户裁决)
- **Flash 继续 Thinking, 不退回 Non-thinking**。
- 强制流式 (`qwen_stream_patch` + 出站 payload 强制 `stream=true`)。
- 上下文 128K; `reasoning_effort` 固定 5, 不再扫描; 优先 16K→32K 输出预算。
- 允许长时推理, 不把持续输出误判为卡死。
- 用少量真实 select 题定单次输出预算 (完成率/正确率/推理成本), 不必 Thinking 打赢 Non-thinking, 只要能完整作答即推进正式进化。

## 11. 修正后落地改动 (2026-12-10)
- `scripts/runF_flash_thinking_launch.sh`: 默认 `MAX_TOKENS=16384` (env 可升 32K), `EFFORT=5`; 安装 **stream + force-stream + thinking-payload** 三补丁 (此前缺 stream patch → 非流式超时 → 全 0, 这是旧 S₀ 全零根因)。
- `scripts/runF_flash_thinking_patch.py` (新增): 把 `enable_thinking` 改写为文档格式 `{"thinking": true, "reasoning_effort": N}` (最外层, 装在 stream patch 之后)。
- `scripts/runF_flash_thinking_probe.py` (新增): 走正式 run_one 链路, 少量真实 val 题在 16K/32K 下各跑一次, 记录 em/finish/截断/推理字符/耗时, 用于定预算。
- 遗留 GLM APPS-Plus 实验 (PID 44146/44181/44182, `xmodel_glm_arm_traj --arm soft`) 仍在跑 (共享 glm route), 与 Flash 直连并行; 用户已认可 Flash RPM=20 并行。

## 12. 输出预算定位 (2026-12-10, 硬证据)
排查出两个真问题, 均非网关封顶、非模型发散:
- **Issue #199**: patch 顺序错 → 出站 `stream:False` → 非流式读超时 → 全 0。已修为 stream patch(内层) + 最外层 fix(stream:True + thinking payload)。短题 4.2s 正常作答验证通过。
- **Issue #200**: probe 未设 `QWEN_CHAT_MAX_TOKENS` → `config.max_tokens` 默认 8000 → `token_limit=min(budget,8000)=8000`, 16K/32K 实际都只发 8000 (故结果雷同、~8-9K token 截断)。已修为 `QWEN_CHAT_MAX_TOKENS=max(budgets)`。
- **64K 探针 (真 64K, 单题 202602:41)**: `completion_tokens=65536`(打满), `finish=length`, `content_len=0`, 推理 249,160 chars, **耗时 2056s (34min)**。→ **max_tokens 完全被 respect, 无 8192 封顶**; 极端定理题在 64K token 内仍推理不完 (真实"截断"类别, 非评测错误)。
- 出站 max_tokens 经 spy 实测按 `min(max_completion_tokens, config.max_tokens)` 正确发送; 流式支持 `stream_options.include_usage` (有 completion_tokens, 无 reasoning_tokens 细项)。

待修正后 16K/32K probe 确认"正常作答率" → 冻结可用预算 → v2-full 正式进化 (128K ctx / 流式 / 持久树 / 历史择优 / 无累计硬限)。

## 13. 可作答率验证完成 (2026-12-10) — 23 题全 0
代表性抽样 (短/中/长 × 多 theorem_type) + 基线题, 共 23 条真实 select 题:
- **16K**: 6 代表题 + 3 基线题 = 9, 全 length 截断 content=0 em=0。
- **32K**: 4 代表题全 length 截断 content=0 em=0 (推理 9.2-10.7 万字符)。
- **64K**: 1 题 (202602:41) ct=65536 打满, content=0。
- **非-thinking 16K**: 1 题 (202512:25) ct=16384 打满, content=0。
→ **可作答率 = 0, 且是普遍现象** (非少数难题)。max_tokens 完全被 respect (Issue #200 已修), 不是网关封顶。
→ 模型在有限预算内**持续推理不收敛**, 不切换作答 — 正是 Evolver 应优化的失败模式 (用户裁定: 不预埋规则, 只提供真实失败证据)。

## 14. Failure-driven Evolution 基础设施 (2026-12-10, 已就绪, 0 API 验证)
- `tf_global_v2_math.run_one` (TF_CAPTURE_REASONING=1): res 增加 reasoning/reasoning_chars/finish_reason/truncated (截断时 response 为空, 推理在 reasoning)。
- `rollout_group/build_variants`: 截断时用 reasoning 头+尾摘录代替空 response 作为 B_model_reasoning_excerpt → 失败诊断 LLM 能看到"推理一堆没给答案"。
- `skill_evolver_math` 新增 `--probe_ids`: 把 train/val 过滤到固定少量题, 使 probe/diag/select 只在小集合评估 (控制 thinking 超长推理成本); s0_cache manifest 不符→现场重算小集合 S0。
- `run_f.py` 透传 `--probe_ids`。
- `scripts/runF_flash_thinking_failure_evo.sh`: 6 题 / 1 轮 / 2 候选 / eval_k=1 / 32K / thinking 协议, **精简模式** (facet_edit + expand 2 候选; **不开 v2-full 的 12 算子/多阶段复评/晋升**, 不加复杂算子), 保留全部候选与进化树节点, 无累计硬限。DRY 通过。

## 15. 路由冲突 (2026-12-10)
- GLM 遗留 (soft 臂 53/70) 与 Flash 均用 aimp-glm/v1 + 同 glm-5.2 key → 并行会抢 RPM/429 污染 Flash 全 0 判定。
- 决定: 等 GLM 遗留 soft+routed 跑完再串行起 Flash failure-evo (避免假 0)。

## 16. S₀ 复用判定 (2026-12-11)
- 6 题中仅 4 题有 32K probe 证据 (202511:19/202512:51/202601:45/202602:12), 缺 202512:2/202512:38。
- probe jsonl 格式 ≠ evolver s0_cache_with_manifest 格式 (缺 choice_arrangement_hash, 全 0 无差异信号)。
- → **不满足"完全一致可复用"**, failure-evo 让 evolver 现场 precompute 6 题 S₀ (非重复: probe 是诊断, 非 evolver cache)。6 题全 0 → S₀ baseline=0, 候选只要产生正确答案即有可度量正收益。

## 17. 执行计划 (等待串行, 已授权免审批)
- GLM 遗留 routed 跑完 (soft 已 70/70, routed 进行中) → 自动启动 `runF_flash_thinking_failure_evo.sh`。
- 结果判据: 候选产生正确答案 → 考虑 v2-full 正式; 仅提高完成率 → 记探索性进展; 仍全截断 → 结束尝试。

## 18. 路由/限流核实 (2026-12-11) — 可并行, 之前"串行"是保守误判
- `volcengine-deepseek-v4.1-flash` 实测只有一条可用路由: `aimp-glm/v1` + **glm-5.2 key (...12df)**; 与 GLM 遗留同 key 同 route。
- `llm-openai-api` + flash key (...d1c4) 只能调 `deepseek-v4-flash`(旧 alias, 返回 deepseek_v4), 调 v4.1-flash 返回 401"该算法未授权"。用户提供的 llm-openai-api+flash key 路线对 v4.1 不可用。
- **但实测并行不限流冲突**: GLM 运行期发 5+3 个 v4.1-flash 短请求全部 HTTP 200, 无 429, 延迟 2.3-3.2s 正常 → 网关按模型独立限流。
- → 结论: Flash failure-evo 可与 GLM 遗留并行, 不必等。之前 §15/§17 的"必须串行"作废。

## 19. Flash failure-evo 正式启动 (2026-12-11, 与 GLM 并行)
- 用户确认: 实测同 key 不同模型按模型独立限流, 不冲突 → 并行启动, 不等 GLM。
- 启动: `DRY=0 bash scripts/runF_flash_thinking_failure_evo.sh`, out=`outputs/xmodel/v41flash_failure_evo_20261211_103532/`。
- 修正: run_f 调的是 `skill_evolver_math_f.py`(f 版), 需给 f 版也加 `--probe_ids` + 截断 reasoning 摘录 (`_excerpt_r`)。已加。
- 参数确认: val=6 train=0 (6 题全在 val), s0_cache 不符→现场重算 S₀, iters=1 n_parallel=2 eval_k=1 --expand --expand_candidates 2, no-crossover/overlay, max_calls=None。
- 状态: S₀ 预计算中; GLM 遗留 routed 并行运行。

## 20. GLM 遗留实验完成 (2026-12-11)
- soft 臂 70/70 完成; routed 臂 3 iters 完成: iter1 net=+61 mean_delta=+1.2478, iter2 +60/+1.2389, iter3 +59/+1.2193 → `[routed] DONE final=2057c`。
- 产物: `outputs/rq3/_gate_study/glm_arms/routed_traj_v2/run_20261210_234854`。
- GLM 进程已全部退出; Flash failure-evo 独占路由继续 (本无冲突, 现更宽裕)。

## 21. 用户验收口径 (2026-12-11, 实验进行中)
- 保持现配置 (workers=4), 不重启不改参; 跑完分支 1 + 剩余分支。
- 保留全部: 原始推理轨迹、候选 Skill、评估结果、Evolution Tree 节点。
- **区分正常 length 截断 vs API 异常** (后者不计数学失败)。
- 全部完成后集中汇报: 每候选正确作答数 / 完成率 / 截断率 / 相对 S₀ 变化 / 推理 token 与耗时 / 最佳候选及树位置 / 是否值得进入下一轮正式进化。
- 不因中间全截断而提前终止; 完成后由用户决定是否扩大搜索, 不自动追加昂贵实验。
- 现状: 分支1 (Option Comparison) 候选评估中; gate_trace 空 (评估未走完), 树 4 节点 (S₀+分支头)。

## 22. GLM-5.2 LiveMath 正式实验启动 (2026-12-14)
- 工程修复完成 (0 API 回归 V1-V7 PASS): ① expand gate_trace 补 paired_parent_hash/incumbent_locked_hash; ② budget_ledger 核实最终正确记录 92 次 (早期 0 为中途快照); ③ fresh 头去重 (同 branch+hash 复用, 保留历史节点)。
- 启动: `S0_CACHE=... DRY=0 bash scripts/runF_crossmodel_launch.sh glm-5.2`, out=`outputs/xmodel/glm-5.2_s0_20261214_093249/`。
- 配置: GLM-5.2 Non-thinking, 16K, 原始 S₀, v2-full, 2 轮, n_parallel=4, eval_k=3, train_n=18, 独立树。
- 头去重生效: ♻️ 复用 n00002。
- S₀: 传入旧 cache 但 manifest 不符 → 现场重算 71 题 (k=3), 权威口径。
- 与 Pro (llm-openai-api) 不同路由, 不冲突。

## 23. GLM LiveMath S₀ 完成 (2026-12-14 10:02)
- S₀: 71题, pass>0=23, mean=0.1878 (k=3, seed=0, 现场重算, 权威口径)。
- 与历史 legacy GLM S₀ (0.202, 不同 run) 接近, 口径一致 (差异来自选项打乱 seed)。
- 已进入 iter1 v2-full 进化。

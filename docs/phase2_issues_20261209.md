# Phase 2 问题清单 — 2026-12-09

## #197 GLM 门控三臂 forward 复现失败: net run 未落训练题 id

**症状**: 裁决 12-09 第3条要求 GLM A_net/A_routed/A_soft 三臂"复用共同候选及搜索前缀"。写 `scripts/xmodel_glm_arm_traj.py` 复刻引擎 forward 时发现无法**验证**复现。

**根因**:
1. `run_20261207_012501` 只落盘 val 侧产物 (`net_val_iter{1,2,3}.jsonl` 均为 394 道 val, id 顺序恒为 `2009,2039,…`) 与 `experience_iter{1..3}.md`、`skill_iter{1..3}.md`;
   **没有任何 train 侧逐题 id、covering 游标或 launch log**,无法核对每轮究竟训练了哪 70 道。
2. 引擎 `--covering 1` 切题看似确定性 (difficulty 排序 → `Random(seed+7919).shuffle` → 游标切片),但覆盖切题发生在 forward **之前**,rewriter 候选只依赖 (S₀, question, test, exp_pool);若切题顺序有任何偏移,候选即全变 → 三臂成为三条独立 forward,而非"同候选不同判据"。
3. 因此 dry-run 预判 (iter1 net 拒/routed 接/soft 拒…) **建立在"能精确重建候选"的未验证前提上**。

**影响**: 无法确证"三门差异**完全**来自判据而非 forward 漂移"。三臂因果结论必须显式声明此局限。

---

## #198 LiveMath 共同配对脚本崩溃 (NameError: S0) + 无断点续跑 → 重烧 300 calls

**症状**: PID 93224 `livemath_common_paired.sh run` 在 S₀ k=3 完成 (300 calls, ledger 证实) 后抛 `NameError: name 'S0' is not defined`。`set -euo pipefail` + `| tee` 使管道整体退出, 未写 SUMMARY。

**根因**: `out={'S0':{...}}` 但后续引用写成 `out["S0"]` 之前先有 `round(sum(s0v)/len(s0v),4)` — 实际 bug 是输出 dict key 与变量 `S0`(未定义) 混用; 且 S₀ k3 未持久化逐回合采样, 崩溃后无缓存可续 → 前 300 calls 全丢。

**解决 (12-09 14:50 已修)**:
- 键名统一 `out['s0']` (ruling-match 小写)。
- S₀ k3 改为 **每 pass 落盘** `s0_raw_k3.json` (逐题三次采样), 断点续跑: 跳过已采题, 仅补缺失。崩溃可无缝恢复。
- dry-run 通过 (identities OK, 2438 calls 预算), 重启 run (新 EVAL_DIR `livemath_common_paired_20261209_150149`)。
**成本**: 首次 300 calls 浪费 (不可恢复), 重跑全量 2438 (不可复用旧 EVAL_DIR 的部分, 因旧目录无逐题缓存)。
- 提供 `scripts/xmodel_glm_arm_traj.py --consistency` 模式: 在已记录覆盖池上 Generated 候选 S_new,对比 `skill_iter1.md` (逐字/近似);一致则声明"forward 可重建",否则声明"forward 不可逐字节复现"。
- 因果实验以 **routed 相对 net 的回归盲**为主效应 (结构性、不依赖 forward 复现),soft 为敏感性: 其结论表述为"在可重建的 forward 前缀上, 换判据使 X 被 (误) 晋升"。
- 教训: **后续 evolver 必须每轮落盘 train 题 id 列表** (`train_ids_iter{t}.json`),否则 forward 不可审计、三臂对照不可分离。

## #198b — LiveMath 共同配对反复 `KeyError: <G1 全文>` / heredoc 崩溃 (12-09)
- **症状**: `scripts/livemath_common_paired.sh` 内嵌 `python3 -u -c "..."` 多次崩溃: #198 `NameError: S0`; 151656 `ZeroDivisionError` (空 s0_raw); 151951 等 `KeyError: '# Live Mathematical MCQ...'` at "<string>" line 65, 0 API 调用; 151749 静默丢 skill → 空 SUMMARY。
- **根因**: heredoc `-c` 把整个脚本作交互式 `__main__` 源; 行号与 traceback 错位 (`<string>` line 65 ≠ 实际), 真实异常被解读器补全/吞并为无信息 KeyError。**不是** run_one 把 skill 文本当 dict key (run_one 对 pass_rate=None 安全)。
- **修**: 抽 `scripts/livemath_common_paired_eval.py` (无 heredoc, env `MODE`/`EVAL_DIR`), `.sh` 改为调用该 .py。加逐 skill `SUMMARY.partial.json` 落盘 + 显式 traceback; 断点续跑 s0_raw_k3。**实证**: 同 S₀ (mean 0.3396) 下 G1 k1 d=+0.0472 / k3 d=+0.0849 正常出。
- **教训**: 超过 ~30 行的内嵌 python 一律独立 .py, 否则崩溃不可诊断。

## #199 — Flash Thinking patch 顺序错致出站 stream:False → 长推理读超时 → 全 0 (12-10)
- **症状**: 首轮 Flash V4.1 Thinking budget probe 6/6 全 em=0, finish=length, reasoning~27-33K chars, content=0; 与旧 S₀ 全零同型。
- **根因**: patch 安装顺序错。`qwen_stream_patch.install()` 是**内层** wrapper, 其 `_post` 按 `payload.get("stream")` 分流; 而 `_chat_messages_impl` 硬写 `stream:False`。先装 stream patch、后装外层 force-stream → stream patch 看到 stream=False → 走**非流式** orig → 长 thinking 读超时 → 全 0。(spy 实测出站 `stream:False, ctk={enable_thinking:True}`。)
- **修**: 顺序改为 先装 stream patch (内层), 再装**最外层** fix: 同时设 `stream=True` + `chat_template_kwargs={"thinking":true,"reasoning_effort":5}`。验证: 4.2s 短题 content='B) 4' reasoning=309c finish=stop。
- **教训**: 该 API 长思维必须真正走流式; 任何"看起来装了 streaming"都要 spy 出站 payload 确认 `stream:True`。首轮 probe 作废重命名 `*_nonstream_BUG`。

## #200 — Flash Thinking probe 未设 QWEN_CHAT_MAX_TOKENS → 16K/32K 实际都只发 8000 (12-10)
- **症状**: 修好流式后, 16K/32K 预算 probe 结果几乎一致 (reasoning 27-32K chars ≈8-9K token, finish=length, content=0)。误以为网关 8192 封顶。
- **根因**: `runF_flash_thinking_probe.py` 未设 `QWEN_CHAT_MAX_TOKENS` → `qwen_backend.config.max_tokens` 取默认 **8000**; `token_limit=min(max_completion_tokens, 8000)=8000`, 故 16384/32768 都实际发 `max_tokens:8000`。单独 64K 探针因显式设了 `QWEN_CHAT_MAX_TOKENS=65536` 才跑得久 → 与诊断吻合。
- **修**: probe 设 `QWEN_CHAT_MAX_TOKENS=max(budgets)`; 正式 launch 已设 =MAX_TOKENS。
- **教训**: 任何改 max_tokens 的实验都必须同时核对 `QWEN_CHAT_MAX_TOKENS` 与 `TF_RUN_ONE_MAX_TOKENS`, 出站 payload 用 spy 验证。出站 max_tokens 实测 routed 正确 (见 #199 spy)。

## #201 — 科研模型不支持 Responses 接口, "用已验收 Responses 路径"不成立 (12-14)
- **症状**: 第三阶段疑问"能否用已验证的 Responses 接口（reasoning items/previous_response_id/incomplete）替代科研 Solver 链路"。
- **根因**: 实测能力矩阵——Flash V4.1 @aimp-glm/v1 `/responses` → "Responses API is not supported"; GLM-5.2 同; DeepSeek-V4-Pro @llm-openai-api → 404 "Not Found"; Flash @mip-chat-app → 5509 无权限。**Responses 只服务 gpt-6.2-sol (mip-chat-app)**。科研模型仅支持 Chat Completions。
- **修**: 无修。这是**接口事实限定**：科研 Thinking 必须在 Chat Completions 上解决；Responses 验收（Claude Code 代理）**不迁移**到科研模型。已记录到 `docs/phase3_thinking_usable_conclusion_20261214.md` §1。
- **教训**: 不要把不同路由/接口/部署当等价；"别的模型/接口/Claude Code 可用"≠"科研 Thinking 可用"。

## #202 — Flash Solver 截断：根因【未确认】(12-14, 用户纠正后修订)
- **症状**: Flash V4.1 "Thinking" 8 次 Solver 全 32768 截断无答案；optimizer 任务同模型正常完成。
- **已排除（证据充分）**: ①S₀ skill 诱导（无 skill 对照同样截断）；②客户端吞答案（SSE reasoning_content 持续到末尾才 length，无 content）；③纯字符级 reasoning/content 混淆（正确分派）。
- **⚠️ 更正：此前"根因=模型自身推理长度"的结论撤销。** 用户指出：Optimizer 正常完成**不能**排除 Solver 条件下的 Chat Template / Thinking 参数映射 / Reasoning Parser / stop-EOS 问题；任务依赖 ≠ 模型推理长度需求已确认；32K 截断也不能证明模型需超过 32K。关键疑点：Flash probe 用的是**非集团规范**写法 `{"thinking":true,"reasoning_effort":5}`，而集团规范是 `{"enable_thinking":true}`，可能根本不生效。
- **不得排除**: Solver 条件 chat template 差异、thinking 参数映射、parser 边界、ON/OFF 是否真切换。
- **需部署方核验**: ①用规范 `enable_thinking:true` 重发 Solver 判别；②Solver 最终渲染；③effort 是否进最终输入；④ON/OFF 是否真切换模式；⑤模型是否合法结束标记；⑥服务端 stop/EOS/parser。客户端不可见。
- **证据**: `docs/flash_thinking_rootcause_20261214.md` + `outputs/xmodel/flash_rootcause_20261214_abcd/`。

## #203 — Thinking 参数写法不一致, 可能致"开了没生效" (12-14)
- **症状**: 用户质疑 Flash "Thinking" 实际是否真开启。核查发现集团有**两套 thinking 字段写法**:
  - `configs/models_aimp.local.yaml`: GLM-5.2 `extra_body.chat_template_kwargs: {thinking: false}`; Pro/Flash `extra_body.thinking: {type: disabled}`
  - `qwen_backend.py:331`: 规范写 `chat_template_kwargs: {"enable_thinking": True}`（无 `thinking`/`reasoning_effort` 字段）
  - Flash 历史 probe 脚本 (`runF_flash_noskill_probe.py`): `{"thinking": True, "reasoning_effort": 5}` —— **与 backend 规范的 `enable_thinking` 都不同**
- **风险**: 三方字段名不一 (`thinking` / `enable_thinking` / `thinking.type`)。任一字段若未被后端识别, 会出现"请求看似开思考、实际未生效"。Flash 的 32K 截断有可能部分源于此（"未真正进 thinking 模式但仍在生成推理式正文"), 但**目前无证据, 需实测**。
- **待办**: 用规范 `enable_thinking:true` 在真实开发题实测 GLM-5.2（`scripts/diag_glm_thinking_on.py`, 后台跑中）。逐字段对比哪个真正改变推理输出。必要时请部署方给出该模型接受的准确字段名。
- **教训**: 不能把"请求里带了 thinking 字段"当成"模型进入了 thinking 模式"。必须以实测 reasoning_content 是否出现/加长为证据。

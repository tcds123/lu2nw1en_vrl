# 三模型 Thinking 状态三层取证 (2026-12-08, 0 API, 不改配置/不动进程)

> 用户请求: 明确 Flash / Pro / GLM 在实际实验中的 Thinking 状态，区分 **(A) 本地配置** / **(B) 实际 HTTP 请求参数** / **(C) 服务端真实生效**；确认 Pro server_default 是否开 Thinking；确认 S₀ / SkillOpt / Evolver 各阶段是否一致；核实 GLM 网关是否支持 Thinking-on 与 32768/65536 预算。

## 核心机制 (Issue #182 根因, 决定 A/B 不等价)

`qwen_backend._chat_messages_impl` (qwen_backend.py L295-306) 构建 payload 时:
```python
if config.enable_thinking:
    payload["chat_template_kwargs"] = {"enable_thinking": True}
# else: 字段完全不发 (omit), 不是发 false
```
`enable_thinking` 由 env `QWEN_CHAT_ENABLE_THINKING` 决定 (L94-103, 默认 False)。→ **设 env=false 的 runner 在 HTTP 体里根本不带 enable_thinking 字段 → 网关回落 `server_default`，不等于"关闭"。**

这就是为什么需要 `glm_thinking_off_patch`：它在最外层强制把 `{"enable_thinking": False}` 写进真实请求体，绕过 stream 分支对 `_post_chat_completion` 的旁路。安装顺序必须在 stream patch 之后。

## 三层对照表 (证据全部落盘)

| 模型 | (A) 本地配置 | (B) 实际 HTTP 体 | (C) 服务端生效 | 证据 |
|---|---|---|---|---|
| **Flash** | 各 runner/skillopt yaml 均 `enable_thinking=false`；`models_aimp.yaml` L39-40 `extra_body.thinking.type=disabled` (SDK eval 路径) | **无 thinking 字段 (omit，全阶段)** | **OFF / 未测** (协议意图 non-thinking；无 reasoning_chars 实测；后端无 thinking 能力) | latency p90 68.8s；cache 无 reasoning 字段；无 flash probe 日志 |
| **Pro** | env `QWEN_CHAT_ENABLE_THINKING=false` (S₀) / 未设 (SkillOpt/Evolver) → 均 enable_thinking False；yaml L50-51 `thinking.type=disabled` | **无 enable_thinking 字段 (omit，全阶段)**；summary `serialized_request.thinking="server_default"` | **OFF（由 512-token 探针实测 `reasoning_chars=0` 判定）** — server_default 实质未开 thinking | **Issue #118 直接探针** (L2413): max_tokens=512, finish=length, content 2026 chars, **`reasoning_chars=0`**；高 cap 被网关超时/500 主导 |
| **GLM** | `glm_thinking_off_patch.install(..., enable_thinking=False)`；yaml L63-64 `chat_template_kwargs.thinking=false` | **显式 `{"enable_thinking": false}`**；verify summary `serialized_request.thinking.chat_template_kwargs.enable_thinking=false` | **OFF** (显式下发 false；实测 `reasoning_chars=null` 全 785 行) | latency p90 35.5s 紧致快速；thinkingoff run reasoning_chars 全 None |

### 关键裁决 (已修正 — 以代码级交叉核对为准)
- **Pro 的 server_default 实测并非 thinking ON，而是 effectively OFF。** 本地 env=false 使 HTTP 体里"**字段缺失**"→ 网关回落服务端默认；**Issue #118 的 512-token 探针直接测到 Pro 端点 `reasoning_chars=0`、content 填满 cap → 服务端默认未产出 reasoning = thinking OFF**。
  - ⚠ **撤销先前"Pro=thinking ON (completion 36.5k)"的结论**：doc L2476 的"completion 均值 36.5k"以及 `default_pro.yaml:22` 注释"服务端默认思考"**均基于损坏的 process-level completion_tokens 汇总 (p50 达 1.4M、max 2.9M，远超 16384 cap)**，不可作为 thinking 证据 (与本文"completion_tokens 损坏"一致)。latency p90 137.6s 重尾因此归因于**网关超时/500 长尾，而非 reasoning 链**。
- **Flash: 处于 thinking-OFF** (协议意图 non-thinking，backend 无能力)，但**服务端 reasoning 未直接实测** (无 probe)，仅在 omission 路径 + latency p90 68.8s；"OFF" 是协议/能力层面判定，强实测证据弱于 Pro/GLM。

## 阶段一致性 (S₀ / SkillOpt / Evolver)

**每个模型内部各阶段一致；跨模型则因设计不同而不一致。**

- **GLM (三阶段全 OFF，一致):**
  - S₀ runner `rq3_run_eval_test_s0.py` L187-191: `glm_thinking_off_patch.install(qwen_backend, enable_thinking=False)`，label `_thinking_runtime={"chat_template_kwargs":{"enable_thinking":False}}`。
  - SkillOpt launcher `xmodel_skillopt_launch.py` L82-91: 同样安装 `glm_thinking_off_patch`，注释 "skillopt 的 `_post_chat_completion_stream` 在 enable_thinking=False 时同样会省略字段"。
  - Evolver: 同口径 (glm-3round-keepprev 日志 thinking-off)。
  - → GLM **三个实验阶段真实 HTTP 体都显式发 `enable_thinking:false`，服务端一致 OFF**。
- **Pro (各阶段均 omit 字段 → server_default → 实测 OFF，一致):** S₀/SkillOpt/Evolver 均省略字段 (SkillOpt/Evolver 甚至不设 env)，服务端一律走 server_default；#118 实测为 thinking OFF。Pro 各阶段未加 thinking-off patch。
- **Flash:** omission 路径全阶段一致 (协议 non-thinking)。

→ 回答用户"S₀/SkillOpt/Evolver 是否保持一致": **同一模型内部在"HTTP 体字段"层面一致** (Flash/Pro 一致地 omit；GLM 一致地显式 false)。注意 Pro 与 GLM 的 _HTTP 体_ 形态不同 (omit vs 显式 false)，但因 Pro 服务端默认本身 ~OFF，二者**服务端生效趋同 (都 OFF)**。**唯一确凿的 thinking-ON 历史仅见于 #182 之前的 GLM (server_default 下 reasoning 45k-56k chars)**。

## GLM 网关 Thinking-on 与 32768/65536 预算

- **Thinking-on 支持:** 网关**支持** — 唯一确凿证据是 #182 之前 GLM 在 server_default 下自发产出 reasoning 45k–56k chars (11k–14k tokens)。但 `enable_thinking:True` 显式请求**从未在日志中被验证实发** (thinking-on 仅经 server_default 观测到)。
- **瓶颈在 run_one/Evolver/SkillOpt 路径的硬编码 16384:** `evolver.py:633` 硬编码 `max_completion_tokens=16384`；`qwen_backend.py:282` `token_limit=min(max_completion_tokens, config.max_tokens)` → **即便抬高 `QWEN_CHAT_MAX_TOKENS` 也被 min 钳回 16384**。SkillOpt yaml 亦 16384。→ **经该路径无法发出 32768/65536**。
- **GLM thinking-on 在 16384 下会截断:** reasoning 11k–14k tokens 逼近/吃满 16384，content 饿死 → EmptyCode(-3)，故当前选 thinking-off 保 content (thinking-off 后 completion p99 降到 ~4k)。
- **32768/65536 服务端接受度 = UNVERIFIED:** 无任何 >16384 的 GLM 请求日志；`configs/models_aimp.yaml` GLM `max_context 202752`、无 `max_output` (SDK eval 路径，与 qwen_backend 分离)。代码里有 `min(token_limit*2, 32768)` 通用重试 —— 非 GLM 硬限但 32768/65536 需 **API 探测** 才能断言。本任务 0 API **未探测**。

## 遗留 / 显式 gap (无 API probe 前未知)

- **Flash 服务端默认实态未实测**: 无 reasoning_chars probe，"non-thinking" 仅为协议意图 (doc L2335) + omission 路径 + latency 68.8s。
- **Pro 长 cap 行为**: 16384 下长题被网关 500/超时 (~300s) 主导；512-探针 `reasoning_chars=0` 是否对所有 prompt 都成立未验证。doc L2476 / default_pro.yaml:22 称 Pro "thinks" 均基于损坏 token 汇总，已撤销。
- **GLM 32768/65536 服务端接受度**: run_one 路径硬编码 16384 不可达；服务端支持完全 UNVERIFIED。
- **GLM 显式 enable_thinking:True 请求**: 从未被验证实发；thinking-on 仅经 server_default 观测。
- **GLM #188 残留**: reasoning_chars=null 但个别高-ct/低-延迟行提示可能有残留 thinking，需 probe 才能定论。
- **跨模型 split 不同**: Pro capped_seed42 vs GLM boltonsplit，stream 亦不同 → 跨模型阶段对比非 apples-to-apples (各有模型内一致)。
- completion_tokens 在 Pro/GLM call log 大面积损坏 (p50 达 1.4M、max 2.9M，仅末次 clean retry 可靠)，**不可作 thinking 证据**；改用 latency + reasoning_chars 代理。
- Pro hard_rate 同义核对: summary `hard_pass=2141 / hard_rate=0.7962` (÷2689) 与"有效配对 ÷2694"口径差异，发布前须统一 (见 #62 收尾)。

## 一句话
**Flash=OFF(omission/协议 non-thinking，服务端 reasoning 未实测)、Pro=OFF(本地 false 仅致 HTTP 体省略字段→server_default；512-token 探针实测 reasoning_chars=0 → 服务端默认实质未开 thinking；p90 137.6s 重尾实为网关超时/500，非 reasoning)、GLM=OFF(glm_thinking_off_patch 显式发 enable_thinking:false，reasoning_chars 全 null；p90 35.5s 紧致)。** 三模型当前均 thinking-OFF。**唯一确凿 thinking-ON = #182 之前 GLM 的 server_default (reasoning 45k-56k chars)。** 同模型内各阶段在 HTTP 体形态一致；Pro/GLM 形态不同(omit vs 显式 false)但生效趋同 OFF。GLM 网关支持 thinking-on 但 16384 下截断故关闭；run_one 路径硬编码 16384，32768/65536 经该路径不可达、服务端语义 UNVERIFIED。**无任何配置修改、未动 PID 10556 / 107221。**

## 因果表述边界 (2026-12-08 用户指正 — 不得越界)
**"三模型均 thinking-off" ≠ "GLM 不依赖 thinking / GLM 低分纯属本体质量"。** 三模型同处 off **不能排除 GLM 对 thinking 依赖更高** (如 thinking-off 下 GLM 多步推导退化更甚)。当前**只能确认 GLM 在既定 thinking-off 配置下表现较弱 (hard_rate 0.5957)**；"缺 thinking → 多步算错" 是**待 probe 验证的假设**，不是已证因果。#62 所有"本体质量"表述受此约束。→ 已排轻量 thinking probe (独立脚本, 0 干扰运行实验) 验证 Flash/Pro 服务端 thinking 实态 + GLM 显式 thinking=true + 32768/65536 预算是否真被接受。

## HTTP Probe 实测 (2026-12-08, 用户批准, 独立脚本, 已落盘 #189 补充)

**脚本** `scripts/rq3_thinking_budget_probe.py` — 原始 urllib 直发, 绕过 qwen_backend 的 omit + 本地 min 钳, 确保大预算真发到服务端。**范围**: 仅配置/工程可行性, 不跑 100 题 A/B、不改冻结配置、不重跑 Evolver、未扰 PID 10556/107221。key 仅从 `configs/models_aimp.local.yaml` 读, 未打印。**产物**: `outputs/rq3/probe_thinking_budget.main.jsonl` + `outputs/rq3/probe_bigbudget_thinkoff.jsonl`。题: val 首题 (Flash/Pro capped_seed42 id12; GLM boltonsplit), S₀ initial.md, temp=0。

| 模型 | server_default | 显式 off | 显式 on | 大预算 32768/65536 (off) |
|---|---|---|---|---|
| **Flash** | reason=0, ct=145 | reason=0, ct=145 | reason=0, **ct=145** (on 无效) | OK, stop, ct≈145 |
| **Pro** | reason=0, ct=338 | reason=0, ct=258 | reason=0, ct=261 (**on 被忽略**) | OK, stop, ct≈300 |
| **GLM** | **超时 FAIL 304s** | reason=0, ct=158 | **超时 FAIL 180s+** | OK, stop, ct≈157 |

### 实测裁决 (升级原静态推断)
1. **Flash/Pro 服务端 = thinking OFF (直接实测)**: 三档 (server_default/off/on) **全部 reasoning=0**; 且 `enable_thinking:true` **不报错但完全不生效** → 即便下游强发 on 也拿不到 reasoning。**"三模型都拿不到 thinking" 不是配置遗漏, 是服务端/网关不支持或忽略**。
2. **GLM 显式 `enable_thinking:true` = 网关侧挂死超时** (off 5.2s 正常, on/server_default 180~304s 超时)。→ **GLM 当前无法诚实开 thinking**。与 #182 前 server_default 曾产出 reasoning 45k-56k 历史**不一致** (网关侧行为已变/仅特定 route 支持)。
3. **对因果边界的影响 (强化用户指正)**: Flash/Pro 被忽略、GLM 超时 → **本网关下"GLM 开 thinking 能否提升"工程上不可测** (拿不到干净 GLM-thinking-on 对照)。"缺 thinking→GLM 低分" **仍为未决假设**, 新增约束 = 该对照当前**工程不可行**。
4. **大预算 32768/65536 = 服务端接受 (实测)**: off 模式 5~12s 返回, finish_reason=stop, ct 145~328 远低于预算, **未报错未立即截断**。限于题目输出短, "触顶截断边界" 未测 (需长输出题, 范围外); 但"网关是否拒大预算" = **不拒**。
5. **Pro-on 偶发超时非确定性**: 首轮 299s FAIL, 短超时复测 10.3s OK → 网关间歇长尾, 单次超时≠必然失败, 但 reasoning=0 恒定。GLM on 两次超时更稳定 = GLM thinking 路径确实坏。

**一句话**: **本网关下, Flash/Pro 的 thinking 字段被静默忽略 (server 恒 OFF, on 不生效但拿到 response), GLM 的 thinking-on 路径挂死超时 (拿不到 response)。三模型都无法稳定进入 thinking-on → "GLM 是否因缺 thinking 而低分"在本网关工程上无法用对照实验回答, 仍是未决假设。32768/65536 大预算被接受, off 模式可正常发。** 无配置修改、未动运行中进程。

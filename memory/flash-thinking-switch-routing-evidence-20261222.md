---
name: flash-thinking-switch-routing-evidence-20261222
description: Flash Thinking 开关/路由/可复现性证据链 — ON/OFF 正确依据、共享网关 vs 专属路由区分、历史从未在 LiveMathBench 跑过 Flash OFF
metadata:
  type: project
---

# Flash Thinking 开关路由与可复现性证据 (2026-12-22)

## 核心结论
1. **当前 Phase B 跑的是 Thinking ON**; 之前 LiveMathBench 从未跑过 Flash Thinking OFF — 无历史 OFF 对照可复用, OFF 六臂 (Phase B2) 须从头跑。
2. **ON/OFF 开关正确** — 依据 `flash_thinking_verified_20261214.md` (手册引用的 Flash 代码库证据) + `flash_thinking_patch.py` 实现, 不是手册 §2.3 (那是专属路由, 参数体系不同)。
3. **手册本身未为"共享网关 + Flash"验过 OFF** (§10.3 行953 明说"未验证显式 OFF"), 探针补上了这个缺口。

## 路由-证据对应矩阵 (三条验收, 勿混)

| 出处 | 路由 | 开关参数 | ON 验过 | OFF 验过 |
|------|------|----------|---------|----------|
| 手册 §2.3 (行176-191) | Flash **专属路由** `aimp-deepseek-v4-flash` | `reasoning_effort: high/none` | ✅ A/C (tok 48/65) | ✅ B/D (0, null) |
| 手册 §10.3 (行870-953) | **共享网关** `llm-openai-api` (借 Pro 验, 同 deepseek_v4 部署) | `thinking:{type:enabled}` + 流式 | ✅ 候选F 两次 | ❌ 明说未验 OFF |
| `flash_thinking_verified_20261214.md` (Flash 代码库证据) | **共享网关** `llm-openai-api` + `deepseek-v4-flash` → 回显 `deepseek_v4` | `thinking:{type:enabled/disabled}` + 流式 | ✅ 行21 (798~3749 tok) | ✅ 行22 (空, 开关生效) |

**当前 Phase B = 第三行路由** (共享网关 + Flash), 不是 §2.3 的专属路由。手册 §10.3 行898 把共享网关验收挂到"Flash 代码库证据"上 (而非 §2.3)。

## 当前实验配置 (Phase B, Thinking ON)
- **路由**: `llm-openai-api` 共享网关, `deepseek-v4-flash`, 回显 `deepseek_v4`
- **开关**: `flash_thinking_patch.py` 行79 `p["thinking"]={"type":"enabled" if enable_thinking else "disabled"}` + 强制 stream + SSE 聚合
- **`unified_eval_3arm.py`**: `--thinking` 默认 `on`; orchestrator `phase_b()` 调用未传 `--thinking` → 九配置 (S0/SkillOpt/Evolver × 16K/32K/64K) 全 ON
- **ON 实测验证**: Phase B trace `trace_S0_32768` 第一行 `reasoning_content` 长度 1139 字符非空, `finish_reason=stop` → ON 真生效

## OFF 实测验证 (探针, 补手册缺口)
- **脚本**: `scripts/flash_study/thinking_switch_probe.py` (train 题, 非测试集, 同路由同 patch)
- **结果**: OFF `reason_chars=0` (3题全0), ON `reason_chars=25953~34286` → `thinking:{type:disabled}` 真关闭原生推理
- **11-04"关了仍长"澄清**: 当年用 `enable_thinking=false` (GLM 字段, 对 Flash 共享网关无效), 不是开关失效是用错字段
- **★ 部署行为 (手册 §2.3 行189 已记录)**: OFF 组正文仍含完整推导 (写进 content 不是 reasoning_content); 探针观察到 OFF 模式难题仍 `ct=8000` 截断 — 正常行为非 bug, 正式 OFF 评估须计入 "content 截断", 不可误读为"OFF 仍有原生推理"

## 历史溯源: LiveMathBench 从未跑过 Flash OFF (详见 [[flash-thinking-off-provenance-20261222]])
- 11-02~10 Flash AIME/LCB = OFF 但数据集不对 (且当年开关可能没真关)
- 11-26~29 LiveMath = V3.2 非 Flash
- 12-14 起 Flash LiveMath 全 ON
- → Flash + LiveMathBench + Thinking OFF 组合首次出现 = 当前 Phase B2 (待跑)

## 可复现性证据路径
- 开关实现: `scripts/flash_thinking_patch.py` 行71-79
- ON 直接证据: `docs/flash_thinking_verified_20261214.md` 行21-22 + `outputs/flash_thinking_study_20261216/unified_eval/trace_S0_32768/*.jsonl`
- OFF 探针证据: `outputs/flash_thinking_study_20261216/thinking_probe/probe_report.json`
- 手册: `docs/DeepSeek Flash 原生 Thinking 调用与验收手册.md` §2.3 (行176) / §10.3 (行870-953)
- 溯源矩阵: `memory/flash-thinking-off-provenance-20261222.md`

## 易误读点 (下次会话注意)
1. 勿把手册 §2.3 专属路由 (`reasoning_effort`) 的验收当成共享网关 (`thinking.type`) 的依据 — 两条路由参数体系不同。
2. 勿因 OFF 模式 content 仍长就判定"开关失效" — 部署正常把推导写进 content, 看 `reasoning_content` 是否为空才是判据。
3. "按手册验收"准确说法 = 按手册引用的 Flash 代码库证据 + patch 实现; 手册共享网关 Flash 的 OFF 缺口已由探针补上。

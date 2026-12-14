---
name: flash-thinking-rootcause-20261214
description: Flash V4.1 Thinking 全截断根因 = 模型自身推理长度(无skill也打满32K截断), 非skill/parser/配置; skill层无法解决
metadata:
  type: project
---

# Flash Thinking 全截断根因 (2026-12-14)

## 决定性对照: 无 skill vs S0 skill (同题, thinking 32K, effort=5)
| 题 | 条件 | ct | finish | content |
|---|---|---|---|---|
| 202512:25 | S0 skill | ~32K | length | 空 |
| 202512:25 | **无 skill** | 32768(满) | length | 空 |
| 202601:45 | **无 skill** | 32768(满) | length | 空 |

→ **无 skill 也打满 32K、全截断、content 空**。**根因 = 模型自身 (对 LiveMath 定理题的推理长度需求 >> 有限预算), 与 skill 无关。**

## 离线核查排除了其他因素
- 配置隔离: target/optimizer 都 thinking, 但候选 skill 输出干净(无 reasoning 污染)。
- Chat Template/Reasoning Parser: reasoning_content 正确分离, 非 parser 问题。
- 原始 Prompt: 结构正常。

## 结论
- Flash Failure-evo 与无 skill 对照共同证明: **skill 层无法解决 Flash 零作答**, 即便 evolver 找对策略, 模型预算内不收敛。
- 这与 [[runF-flash-thinking-direction-20261210]] 的 failure-evo 结论一致 (5候选0晋升)。
- 恢复作答需 (均需用户决策, 未执行): 更大预算(已否)/ 强制先答后证新机制 / 换模型(GLM S₀ 0.188 已可答)。

## 证据
- outputs/xmodel/_probe/flash_noskill_think.jsonl (2题)
- docs/flash_thinking_rootcause_20261214.md

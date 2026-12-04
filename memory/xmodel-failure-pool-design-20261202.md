# #23 动态失败池设计 — Pro/GLM 各自真实失败池 (2026-12-02, 0 API, 设计)

> 对应交接任务 4。各模型依据**自身真实失败**独立开展 Evolver; **Validation 失败绝不用于经验生成**。
> 本文是设计, 不实现、不发 API。

## 核心原则
1. **按模型独立**: Pro 用 Pro 的失败池, GLM 用 GLM 的失败池; 经验池/候选/门控互不共享。
2. **只用 Train785 上该模型 S₀ 的真实 fail**: Train785 live S₀ 跑完后, 取 `hard_v2==fail 且 agent_ok==True` 的题。
3. **排除三类非真实失败** (D2′ 审计 #154 教训):
   - **infra**: `agent_ok==False` (网关异常/超时/判分异常) → 重试, 不进池。
   - **坏题**: Train785 已排除的 5 坏题本不在分母。
   - **参考解 bad_ref / 评测口径假失败**: 参考解修路由后仍不过的 stdin 题记不可判; 仅保留参考解可全过而模型 fail 的题 (per D2′ "可判")。
4. **Val 失败不回流**: Val394 仅作门控/选择信号; 其失败**禁止**写入训练失败池或经验池。

## 流程
1. S₀ 跑完 Train785 → 按 §原则 得 `real_fail_ids[model]` (可判真失败)。
2. 失败诊断: 对 real_fail 生成失败归因 (错误类型/缺失子技能), **不手工改题**。
3. 经验生成 + 累积: 从失败蒸馏经验 → 经验池 (按模型分池)。
4. 候选搜索 (expand/overlay/facet_edit/crossover) + F0 有效性门 (文本变化 + 历史重复) 前置过滤。
5. 门控: 候选在 Val394 (排除 3011) 上配对评估, 与当前 best 比较 (实测 D4 当前 = 单次 temp0 贪心; 证据层升级见 D4 预注册)。
6. 迭代 G / iters 按预算文档。

## 预期可判失败规模 (参考 D2′)
- D2′ 重做观测: Pro train 可判真失败仅 ~3~6 道 (其余 stdin 不可判 / bad_ref); **数据规模假说未被否定**, 故本轮 S₀ 用 v2 evaluator + stdin 3-majority 重跑后**重新统计**, 以 v2 可判失败数为准。
- GLM train 历史 26/80 infra → 新版须重跑补齐 (infra 非模型失败)。

## 与停规则 S2 一致
- "不显著" 永不否决; 否决仅在 ≥3 独立 fp 的 val delta CI 整体 <0 且效应 ≥0.02 的明显有害场景。

## 产物 (待批准后)
- `outputs/rq3/<model>/evolver/run_<ts>/` + `_budget/xmodel_<model>_evolver.jsonl`。
- 本设计 0 API。

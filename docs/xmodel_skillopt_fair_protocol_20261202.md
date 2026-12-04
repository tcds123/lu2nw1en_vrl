# Pro / GLM SkillOpt 公平对照协议 (2026-12-02, 0 API, 预注册)

> 对应交接任务 2 (Pro/GLM SkillOpt 作为强竞争基线, 跑**完整**优化流程) 与任务 3 (公平对照协议)。
> SkillOpt = 自有优化器 (skill-text 优化), 不改其机制; 只把**数据范围 / 初始 skill / 评测契约**对齐三方法,
> 并**修复历史"优化评价集合与 Test 重叠"**问题。预算/选择/停止条件在此**预先确定**, 不可据 test 结果回改。

---

## 1. 公平性对齐 (与 S₀ / Evolver 共用)

| 维度 | 取值 | 与对齐对象一致 |
|------|------|---------------|
| 初始 skill | `skillopt/envs/appsplus/skills/initial.md` sha `40c8886cc6889c009f1dcfb0f163b497659bf1ce50a79debbbc7a917d671f4d2` | S₀ / Evolver / Flash 同文件 |
| 训练池 | Train785 (capped `train_size=80` = full 前 80, 与 S₀ 同) | 与 S₀ 一致 |
| selection/门控集 | Val 394 的**前 99 题** (split_dir = `appsplus_capped_seed42_valfix`, val 去 3011 保序, 取 `[:99]`) | Evolver val 门控 (394 无 3011) |
| 最终 test | **全量 Test2765 独立冻结** (不在优化循环内被评测/采样) | S₀ / Evolver 最终 test |
| 评测契约 | SkillOpt 自身 evaluator (`skillopt_evaluator` sha `b01ddbf6…`) | 保留其自身评测, 与 v2 同 split/eval 口径 |
| 优化器 | **保留 SkillOpt 原机制** (slow_update gate / analyst / merge / ranking) | 不改 |
| 评测能力 | S₀/Val394/Test2765 由 `appsplus_eval_v2` 复核 (与 S₀ 同判), 用于跨方法配对 | 同 v2 |

> 模型/后端: `model: deepseek-v4-pro` 或 `glm-5.2`; target=optimizer=同模型; `qwen_chat_enable_thinking` 按模型 (flash false; pro/glm server_default); cap 16384; temp 0.0。

## 2. 关键公平修正: 历史"优化评价集 ∩ Test"重叠

~ 历史 (V3.2 / 5-arm) 配置: `sel_env_num=100` 取 **val 文件序前 100** (含坏题 `3011`, 位于 val 第 4 位 idx3);
`test_env_num=300` 取 **test 文件序前 300** (`test[:300]` 文件序前缀)。问题:
1. **selection 含坏题 3011** → 门控被污染; 新协议用 valfix (val 去 3011 保序), selection = valfix 前 99 (= val394 前 99, 不含 3011)。
2. 历史曾以 `test[:300]` 作为"训练内评测"并在其上调选择 → 与正式**全量 test 2765 重叠** (前 300 ⊂ 2765)。
   - 新协议在**优化循环内不触碰 Test**: selection 仅用 val(99); 循环内**不做 test 评测** (`eval_test=false` 或 test_env_num=0)。
   - 最终 Test **仅在冻结后一次性全量 2765** 评测 (§5), 且 Test 反馈封存, **不回流**训练/选择/候选选择。
- 说明: 真 gap = val 难度高于 test (组成而非泄漏); 但 `test[:300]` 回流的**结构性污染**必须杜绝 → 新协议训练循环与 Test 完全隔离。

## 3. 预算 / 选择 / 停止 (预注册于任何结果前)

### 3.1 预算 (单模型)
- 配置: train_size=80, batch_size=40, accumulation=1, num_epochs=4 → `steps/epoch=ceil(80/40)=2` × 4 = **8 steps**。
- 每 step: rollout 40 (train) + selection eval 99 + analyst ~6 + merge 3 + ranking 1 ≈ 149 calls → ~**1192 calls / 8 steps**。
- **不做循环内 test 评测** (对比历史 flash+selection 8.82M 含 test:300 每步)。
- 完整流程**不会提前停止**: 跑满 8 steps (SkillOpt 无 early stop, 只按 num_epochs×steps). 这是"完整独立优化"。
- 预估 token: 以 flash 实测 rollout 平均 ~3195 tok/call 粗估 → ~3.8M / 单模型 (selection 99 比 100 略低); §预算文档据此上浮。

### 3.2 候选选择 (预注册)
- 主报告候选: 训练结束后 **在 Val99 上 argmax hard 的 step 候选** (与 S₀ 同 evaluator 复核)。
- 若 argmax 在 `n_eff` 不足或平局 (数值 tie): 记 tie, 报告全部平局候选 + 其 Val394 复核值, 选 Val394 hard 更高者; 仍平则按 step 序 (早者)。
- Test 报告: **baseline (initial skill) vs selected best** 两值 + 配对 McNemar。

### 3.3 停止
- 模型/网关 infra 失败率 >5% → 暂停查基础设施。
- 不据 Test 结果决定是否扩步/回改; Test 见一次。
- 预算耗尽 (BudgetGuard) → 停, 记 `BudgetExceeded` (infra abort, 非模型失败)。

## 4. 产物冻结 (任务 5)
- 冻结: 最终 skill 文本 (sha) / 完整 config / 完整优化轨迹 (每 step 的 skill + selection_hard) / 每题原始生成 response。
- 存于 `outputs/rq3/<model>/skillopt/run_<ts>/`; 冻结后不改。
- 提前完成 Test 时: **封存 Test 反馈**, 不用于后续 Evolver 研发/候选选择 (任务 5)。

## 5. 三方法比较钩子
- SkillOpt 产出的 final skill 在 **Val394** (与 S₀ 同 runner 口径) 复核, 与 S₀ 配对; 冻结后 **Test2765** 配对。
- 报: 性能 (pass rate + CI) / 救回 b / 回归 c / 净额 / McNemar p / calls & tokens。
- "不显著" 不解释为等价。

## 6. 待批准
- 本协议 0 API。运行前置: (a) 预算提案 APPROVED (§预算文档); (b) 新建 skillopt-pro/glm 配置 `configs/appsplus/default_pro.yaml` / `default_glm.yaml` (基于 default_flash, 改 model + sel 99 + 循环内 test 关)。
- 待批准后实现配置 + 0 API dry-run, 再并行跑 Pro/GLM。

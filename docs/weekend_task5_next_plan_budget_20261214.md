# Task 5: 下一阶段实验方案与预算测算 (2026-12-14)

## A. GLM-5.2 LiveMath 正式实验 (进行中) 规模与预算
- 配置: v2-full, 2 轮, n_parallel=4, eval_k=3, select71(train18+val53), 16K, Non-thinking, workers=8.
- S₀: 71×3 = 213 calls (进行中, 已 150).
- 每轮: 每轮 4 候选 × eval_paired(71题 k=3 base+71题 k=3 cand) + collect_failures 诊断(~8题×3) + expand/overlay.
  - eval_paired 单候选 ≈ 71×3×2 = 426 calls; 4 候选 ≈ 1700/轮; + 诊断/rewriter ~数百 → ~2000-2500 calls/轮.
- 2 轮 + S₀ ≈ **4500-5500 calls**, GLM 16K 每题较快(~10-40s) → 预计 **3-8h**.
- 参考: RunE-v2 历史 28,500 calls/17.7h (那是 more iters/更大 eval); 本 GLM 规模小得多 (2轮, select71).
- Unified Select: select71 历史择优 (非 test); 冻结后 test106 终测 (~636 calls).

## B. 已完成对照 (本周末)
- Task1 GLM Routed vs SkillOpt (APPS-Plus test 2761): routed +4.09pp strong; soft ≈0.
- Flash Thinking (6题探索): 全 0, 瓶颈=推理长度 vs 预算.
- 跨模型 S₀: Flash 0.000 vs GLM 0.202.

## C. 下阶段候选方案 (按 ROI 排序)
### 方案1 (最高 ROI): 完成 GLM LiveMath 闭环
- 成本: ~5k calls / 数小时 + test106 636.
- 产出: GLM 正式跨模型 Δ+CI, 形成 LiveMath 研究闭环 (论文核心).
- 决策: 已授权, 进行中.

### 方案2: 启用 rescue+regression guard (Task3) 于 GLM
- 若 GLM 正式 run 想省成本或防回归盲: 接入 rescue_regression_guard (240 vs 5040 calls/评测).
- 成本: 0 额外 (替代 eval_net); 需改 1 处调用 (需用户批准改运行代码).
- 风险: 改运行中代码, 当前不启用.

### 方案3: 候选生成多样性改进 (Task4)
- 强制 overlay/expand 配额 + 经验-失败对齐路由.
- 成本: 实现 ~0 API; 实验需新 run (~5k calls).
- 风险: 属新机制, 需消融验证.

### 方案4 (最低优先级): Flash Thinking 新一轮
- 除非找到"恢复作答最小修改"(根因研究), 否则不做.

## D. 预算总览
| 项 | calls | 状态 |
|---|---|---|
| GLM LiveMath S₀+2轮 | ~5k | 进行中 |
| GLM test106 终测 | ~636 | 待 Unified Select 后 |
| 方案2 guard 接入 | 0(替代) | 待批准 |
| 方案3 消融 | ~5k | 待定 |

## E. 结论
下一步最值得投入 = **完成 GLM LiveMath 闭环** (方案1, 已运行). 其余方案按需. 不为追求更好数字延长周期.

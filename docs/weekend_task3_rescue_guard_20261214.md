# Task 3: 救回驱动 + 真实回归保护 最小算法改进 (2026-12-14)

## 动机
现有三方案各有缺陷:
- `eval_on_routed` (纯 rescue): 只 S₀-fail 跑候选 → **regression 结构性=0 (盲)**, 净收益可能虚高。
- `eval_net` (A_net): 所有有效题跑候选 → regression 真观测, 但**成本=全量**。
- **本改进**: 救回驱动 (只 S₀-fail 全量) + 回归保护 (S₀-pass 抽样 + Wilson 上界护栏), 用中成本给出 net 点估计 + 保守上界。

## 实现
`rl/train/verl1/skill_evolution/rescue_regression_guard.py::eval_rescue_with_regression_guard` (独立新模块, 不改现有代码):
- rescue = #{S₀-fail→pass} (全量)
- regression_hat = 抽样回归率 × N_pass (外推)
- regression_upper = Wilson 95% 上界 × N_pass (保守)
- net_point = rescue − regression_hat; net_lower_guard = rescue − regression_upper
- regress_risk = net_lower_guard < eps (护栏)

## 与 A_net 的明确区别
| 方案 | fail 池 | pass 池 | 成本 | regression |
|---|---|---|---|---|
| routed | 全跑 | 不跑 | 低 | 盲(0) |
| A_net | 全跑 | **全跑** | 高 | 真 |
| **本改进** | 全跑 | **抽样(min 20/max 200)** | **中** | 抽样估计+上界护栏 |

## 离线 mock 验证 (0 API)
`test_rescue_regression_guard.py`: **V1-V5 全 PASS**
- V1 无回归: net=40, 护栏+30.3
- V2 真回归20%: regress_hat=20, net=20
- V3 成本: **240 calls vs A_net 5040** (抽样 max=200)
- V4 严重回归盲防护: rescue=10 但 regress_upper=59.6 → risk=True (routed 会盲报 +10)
- V5 infra 正确排除

## 状态
离线实现+验证完成。**未接入主循环** (需用户决策是否在正式实验中启用; 属算法机制修改, 不在当前冻结的 GLM/Flash 运行代码内)。

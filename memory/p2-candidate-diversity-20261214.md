# P2 候选多样性 (失败机制桶指派) — 设计+离线验证 (2026-12-14, 0 API)

## 动机 (Stage 4 M3)
valc2 4 候选高度冗余: 单候选独特救回贡献 3-10 题 (13-26%), sum-unique/union=39%, 两两 Jaccard 0.28。
=> 4 个候选都修同一批"易救"失败面。多样性是真瓶颈 (组合 oracle 已裁定为假象, 见 [[train-val-synergy-research-20261214]])。

## 改动 (0 API, 同 G 同预算)
`rollout_group` 的 variant hint 从泛化 "take a slightly different angle" 改为**显式失败机制桶指派**:
5 桶 INPUT&EDGE / ALGORITHM&COMPLEXITY / NUMERIC&TYPE / OUTPUT-FORMAT / ANTI-LOOP&ROBUSTNESS。
- g<=5: 前 g 个天然互异桶; g>5 循环复用。**仍 g 次调用, 预算不变**, 仅改写每槽 prompt 文本。
- 每个 hint 显式点名 sibling 桶 ("The other variations cover: X, Y; do NOT duplicate") → 交叉协调降冗余。
- 生成逻辑/晋升/评测不变; 失败回退 S₀ 等 D2 保护不变。

## 单测 (`test_diversity_hints.py`, 5/5 过)
同 G 同预算 / g<=nb 桶互异 / g>nb 安全循环 / 具体非泛化+sibling 点名 / 离线基线锁定 39% (区间 30-50%)。

## 基线 (P2b 对照锚)
| 指标 (valc2) | 旧 hint 现值 |
|---|---|
| union 救回 | 71 |
| sum unique / union | 39% |
| 单候选独特贡献 | 13% / 17% / 26% / 22% |
| 两两 Jaccard 均值 | 0.28 |

P2b 预注册判据 (沿用 plan): 新 hint union 救回 ≥ 旧 + 5 且 regress 不升 → 采纳。
注: 离线只能算 per_item 冗余代理; hint→候选文本的真实多样性需 P2b 实跑 (独立付费, 暂不启动)。

## 关联
[[train-val-synergy-research-20261214]] · [[resguard-gate-and-regression-finding-20261214]]

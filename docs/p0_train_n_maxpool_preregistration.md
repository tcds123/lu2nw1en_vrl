# P0-3 · `train_n` 截断告警 + `max_pool` 分层合并预注册 (2026-12-01, 0 API, 设计)

范围: **新实验配置层**。不改在跑的冻结算法 (`tf_global_v2_aime.py` 行为不变), 不影响已有输出目录可读性。
任何真正改变模型输入/训练行为的改动 = 新配置 + 新 run hash, 单独一轮实验验证。

## 1. `train_n` 语义: 从"静默截断"到"显式计量"

现状 (`tf_global_v2_aime.py:168 load_aime_split` + `:623 --train_n`):
- `random.Random(seed).shuffle` 后取前 `train_n` 道为 train, 余为 val; 默认 18/30。
- 无告警: 若数据池变大而 `train_n` 未同步, 多出来的题静默不参与训练。
- APPS-Plus 线用 790 train/395 val (2:1:7 seed42), 不走该函数, 但扩容后会出现同类"池大而 used 小"问题。

**预注册 (新配置)**:
- 启动时打印并落盘 `pool_n / used_n / dropped_n`, 落盘字段 `train_accounting`:
  `{split, pool_n, used_n, dropped_n, seed}`; 写进 `log["args"]` 旁的新键 `log["data_accounting"]`。
- `used_n != pool_n` 时 `print("⚠️ train 截断: used=%d/%d")` + log 级别 warning。
- **不改变**实际取哪道 = 行为等价; 仅可观测性改动, 可在当前线直接应用 (视为日志修复, 非配置变更)。
  若同时改 `train_n` 值本身 (实际多/少训练题) = 配置变更 → 新 hash。

## 2. `max_pool` 分层合并 (预注册, 不改冻结算法)

现状 (`:249 merge_failure_modes`): 每轮把"本轮 distill 候选 + 现有 pool"整体交给 LLM 重新合成, 受 `max_exp=20` 约束。
问题: LLM 自由裁量, **无"保留旧经验"下限**, 质量好的旧经验可能被新经验挤掉 (非单调)。

**预注册替换方案 (候选 A, 分层):**
- 输入分三桶: `P_keep`(现有 pool) / `C_pass`(本轮来自 pass_rate 中等题的候选) / `C_fail`(本轮纯失败候选)。
- 每轮保底保留 `P_keep` 中最近 `k_keep` 轮内 `hits` 最高的若干条 (hit = 该经验在后续失败中被引用)。
- `C_pass` 优先于 `C_fail` 进入 (半成功经验 > 纯失败经验), 二者按命中率排序;
  总条数 ≤ `max_pool`, 超限按 `(类别人工优先级, 命中率, 时效)` 裁剪。
- **单调性守卫**: `P_keep` 中连续 `m` 轮 hits 为 0 才允许淘汰; 保证旧高价值经验不会被单轮噪声淘汰。
- 落地前需对照实验 (A/B) 验证: 同一 S₀ + 同一 seed + 同一 train, 比较 `val delta` 与 pool 稳定性;
  **不依据 test 表现选方案**。

**候选 B (保守)**: 保留旧的"整体重合成", 但强制"top-k_keep 旧经验原文不变"注入 prompt。工程量小, 风险低, 作为 fallback。

## 3. 状态 / 优先级

| 项 | 类型 | 本轮 | 新实验验证 |
|----|------|------|-----------|
| `train_n` 计量日志 | 可观测性 | 可直接应用 | 不需要 (行为等价) |
| `max_pool` 分层合并 | 算法改动 | 仅预注册 | 需要 A/B + 单调性守卫 |

## 4. 依赖

- 分层合并落地前须先有: (a) 经验 `hits` 追踪机制 (当前无), (b) 稳定 val 基线 ([[p0-val395-s0-runner-20261201]])。
- 与 D4 证据层 (`docs/d4_gate_evidence_preregistration.md`) 正交: D4 是门控层, 本条是失败学习层。

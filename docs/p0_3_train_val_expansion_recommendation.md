# P0-3 训练/验证数据扩容评估与建议

日期: 2026-12-01 · 本轮 0 API 请求 · 只读已落盘证据 · 不重切分
证据: `scripts/p0_3_train_val_expansion.py` → `outputs/rq3/p0_3_expansion/expansion.json`
父记录: `memory/p0-baseline-reliability-20261201.md`

---

## 1. split manifest 核实 — 可信

| split | full (2:1:7 seed42) | capped (生产在用) | capped = full 精确前缀 | 跨 split id 重叠 (capped / full) |
|---|---|---|---|---|
| train | 790 | 80 | ✅ | 0 / 0 |
| val   | 395 | 395 | ✅ (全量) | 0 / 0 |
| test  | 2765 | 2765 | ✅ (全量) | 0 / 0 |

- capped manifest 自述: "train truncated to 80 (first 80 of seed42 ratio train); val/test kept full" — 与实测一致。
- full 三 split 并集 = 3950，无重复 id。
- **结论**: 不存在 split 泄漏；扩容 train 80→790 只是打开已被合法划分、但被截掉的后 710 道。

## 2. 扩容后的数据质量审计

### 2.1 题面样例泄漏（prompt-sample leakage）
题面的 Sample Input 里逐字包含了部分 test pair 的 stdin：

| split | 含泄漏题数 / 题数 | 泄漏 pair / 总 pair |
|---|---|---|
| train | 41 / 80 | 44 / 160 |
| val | 198 / 395 | 223 / 869 |
| test | 1487 / 2765 | 1697 / 6070 |

- item 级判分错误 = 0（答案仍由 test pair 逐点比对）。
- 这是**学习期点级泄漏**：模型若"记住"题面样例，只在那一两个点上占便宜。三个 arm 与 S₀ 看到同一题面，配对比较的不受影响；但绝对 pass rate 会系统性偏高。
- 处置：记录在案，不以此删题（删题的收益/风险不对称），报告 absolute 数字时注明。

### 2.2 近似重复（Jaccard ≥ 0.8, 去重后 token 集）
- train-val: 1 对（3953 ↔ 3011，参数化模板同族）
- train-test: 19 对
- val-test: 12 对
- 全部涉及 val 3011 / 同模板族；量级 <1%，且指标是点级 → 不会虚增 pass rate。配对 McNemar 仍有效，只是"有效独立 n"略小于名义 n。
- 扩容后的 train 仍会引入这些近重复（它们是模板题，属数据集固有），不另行剔除。

### 2.3 硬缺陷 / 守卫失败
- test: guarded_fail 15~18 道（口径见 P0-2）、hard_defect 0、路由歧义 0
- train: guarded_fail 2 道（5743, 6968）
- val: guarded_fail 3 道（1040, 3011, 3520）
- **扩容时必须做**: 扩到 full train 之前，对 710 道新增题先跑契约审计（0 API，`appsplus_contract_oracle`），把 guarded_fail / hard_defect **从失败池中排除**（它们不是模型失败），而不是靠后续敏感性分析扣掉。

## 3. 失败池容量 — 已知与未知

Flash 的实测证据只覆盖 capped 部分：

| 来源 | n | S₀ pass | fail | 其中 infra fail |
|---|---|---|---|---|
| Train80 S₀ cache | 80 | 53 | **27** (33.75%) | 0 |
| Val100 S₀ | 100 | 58 | 42 | 0 |
| Test2765 S₀ | 2765 | 2003 | 762 (27.6%) | 0 |

- 生产顺序 = 文件序（`first80 == order[:80]`，difficulty 全 interview，stable sort 不改序）→ 27 道失败就是**文件序前 80 道**里的失败，**不是随机抽样**。
- **Train790 对 Flash 旧失败池没有增量**: 27 道全部落在 first-80 内。扩 train 对 Flash 的价值不是"更多 Flash 失败"，而是给 Pro / GLM / 后续条件提供足够容量。
- Train790 / Val395 尚无 S₀ 评测 → 扩容后池规模只能**估计**（按 33.75% ≈ 267 道），不能声称确定。这需要下一轮 S₀ 评测（0 evolver 请求，但仍是付费推理请求）来定。

## 4. 预算与门控噪声（g=4, iters=3，与 Arm1 实跑参数一致）

每 iter 请求 = n_train_fail × (g + 2) + n_val_gated；门控噪声 sd = sqrt(0.25 / n_val)（最坏 p=0.5）。

| 场景 | n_train_fail | n_val | 请求/iter | 请求/轮(3 iter) | 门控 sd |
|---|---|---|---|---|---|
| 现状 Train80 / Val100 | 27 | 100 | 262 | 786 | 0.050 |
| Train790 @33.75% / Val395 | 267 | 395 | 1997 | 5991 | 0.0252 |
| Train790 @25% / Val395 | 198 | 395 | 1583 | 4749 | 0.0252 |
| Train790 @10% / Val395 | 79 | 395 | 869 | 2607 | 0.0252 |

- 成本涨 ~2.5~7.6 倍，换来门控噪声减半（0.050 → 0.025）。
- **更重要的限制不在 train 而在 val**: 生产 `eval_on_routed` 只用 `s0_cache_val` 的 S₀-fail 题做门控，而 val cache 只有 100 道（full val 395）。即便 n=100，门控噪声 0.05 = 5 pp，与我们要检测的效应（~2.7 pp）同量级 —— 门控本身的分辨率不够。在继续加 train 之前，**val cache 覆盖到全 395 的收益比 train 扩容更直接**。

### 4.1 "不是再次静默截断" — 逐条核查

| 位置 | 现状 | 扩容后 | 是否截断 |
|---|---|---|---|
| train 失败池 `fail_items_all` | `[it for it in train_all if hard==0]` 无上限 | Train790 全量 790 进候选 | 否 |
| `train_items = fail_items_all[: args.train_n]` (L1160) | train_n=80，池只有 27 → 不咬 | 若 train_n 仍是 80 → **会静默截掉 240 道** | **是，必须改** |
| `--max_pool` 经验池上限 12/iter | `merge_experiences` 每轮把 ~n 道题各自蒸馏的经验合并成 ≤12 条 | 输入从 27 份蒸馏稿变成 267 份 → 一次 merge 压缩比 ~22:1 | **是，且有损** |
| val 门控 | `s0_cache_val` 100 道 | 不扩 cache → 门控仍只在 100 道上 | **是**（覆盖不足） |
| rollout 无缓存 | 每题每 iter 必跑 g 次 rewriter | 扩容后 = 1997 请求/iter | 否（但成本线性涨） |

结论：**当前 Evolver 在 790 规模上会再次静默截断，且第一处就是 `train_n`。** 扩容必须同时改三处：
1. `train_n` 默认值与实验配置对齐到 790（或显式设 `--train_n 790`，并在 run log 记录 `train_fail_pool` vs `train_used`，两个数不同时打 warning）；
2. `max_pool` 随池规模调整（例如按 n_train_fail 的平方根或固定分位数），或改成**分层合并**（先按题型/签名聚类，每簇合并再总合并），避免 22:1 压缩把多数题的经验抹掉；
3. val 门控 cache 覆盖到 395。

## 5. 2:1:7 / 3:1:6 / 4:1:5 离线对比

现有数据只切过 **2:1:7 seed42** 一份；3:1:6 与 4:1:5 需要重新切分（本轮禁止）。下面是基于现有证据的离线推演，口径：总 3950 题，test 固定 2765 时，改变 train:val 比例意味着改变 val 大小或改变 test 大小。

| 方案 | train | val | test | Flash 预估失败池 | 每轮请求 (@33.75%, Val 全量) | 门控 sd (val) | Test 统计功效 |
|---|---|---|---|---|---|---|---|
| **2:1:7 (现状)** | 790 | 395 | 2765 | 267 | 5991 | 0.0252 | 最高（2765 题，2.68 pp 已显著） |
| 3:1:6 | 1185 | 395 | 2370 | 400 | 8922 | 0.0252 | Test 少 395 题，仍足 |
| 4:1:5 | 1264 | 316 | 2370 | 427 | 8904 | 0.0281 | val 变小 → 门控噪声涨 12% |

- **不推荐重切分**：3:1:6 多 133 道失败，代价 +50% 请求，而瓶颈是 val 门控分辨率与 `max_pool` 压缩，不是 train 题数。
- 4:1:5 的 val=316 会让门控更吵，且会**丢掉一份已经跑完的大量历史证据**（2765 题 Test 上的 S₀/Flash/SkillOpt/Arm1 全部作废），违反"不覆盖历史"。
- 若日后要重切分，优先级应是**增大总池**（而非改比例）+ 复用 seed42 的 test 部分作为 hold-out 锚点。

## 6. 决策

1. **保持 2:1:7 seed42，不重切分。**
2. 扩容 = 取消 train 80 截断（Train790）+ val S₀ 评测覆盖到 395。
3. 同步修 `train_n` 语义（不再静默截断）与 `max_pool` 压缩策略。
4. 训练失败池按各模型自己的**有效** S₀ 失败动态生成（排除 infra / 契约缺陷题），不设固定条数。
5. 不在本轮挑选训练题（不依据历史 Test 具体失败选 train，符合指令）。
6. 扩容后：先对 710 道新增 train 题 + 295 道未评测 val 题跑契约审计（0 API），再跑 S₀ 评测（下一轮 API 预算，见 P0-4 预注册文档）。

## 7. 待办（下一轮 API 前完成，0 API）

- [x] 710 道新增 train 题契约审计 + 失败池缺陷过滤 — 新增 710 严格坏题 0；790 合并排除 5 (Issue #151)。`outputs/rq3/p0_2_contract/new710_summary.json`
- [ ] `train_n` 截断告警（pool ≠ used 时 log warning），不改算法行为本身，只改日志与新实验配置
- [ ] `max_pool` 分层合并设计（预注册，不改在跑的冻结算法）
- [x] val 395 全量 S₀ 评测脚本就绪 — `scripts/p0_val395_s0_runner.py` (0 API: 缓存复用 100 道 E6 复判 65/99 与缓存一致；阶段1新跑 295 道)。
  Issue #152: 复判须先 `truncate_test_code`，否则 fncall 题静默退 stdin 假 fail。见 `memory/p0-val395-s0-runner-20261201.md`

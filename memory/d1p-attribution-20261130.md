# D1′ 回归归因实验 (185 道回归题两臂重生成) — 2026-11-30 起

**定位**: P0。目标是拿到**代码级证据**来判定 185 道历史回归题在重生成下的类别,
不是"重跑到正向"。脚本: `scripts/rq3_d_regress_attribution.py` / `scripts/rq3_d_run.sh`。
产物: `outputs/rq3/deepseek-v4-pro/d1p/` (items/ pairs/ calls.jsonl manifest.json d1p_report.json)。

> **2026-12-01 报告修订 (按用户裁定执行)**: 本版四处数字/定义更正, 均由 `pairs/*.json` 与
> 独立的 `items/*.json` 两路重算得到, **未假定任何一组旧数字正确**; 不重新开展 D1′ 实验。

## 预注册设计 (结果前固定)

| 项 | 值 |
|---|---|
| 模型 | deepseek-v4-pro, temp 0.0, max_tokens 16384, thinking server_default, rpm 12 |
| Arm A | 原 S₀ skill, sha 40c8886c… (1797 B) |
| Arm B | 原 Arm1 skill, sha 5be5cdf5… (3361 B), 与 meta 一致 |
| 题集 | 185 道回归 (S₀ pass & Arm1 fail, 有效配对 2676 的可复现交集) |
| 调用顺序 | 每题 A → B, 串行; 每 arm 完成即落盘 (items/{id}.{arm}.json) |
| 单 arm 超时 | 600 s 外框 (Popen+killpg); 超时 → Infra 记录, 不进四类 |
| 四分类 | reproduced / not_reproduced / flipped / both_fail; infra 单列 |

**适用边界 (必须随结果一起报)**: 185 题是按历史回归结果选出的诊断集合,
其重测结果**不能**用来估计 Evolver 在测试集上的总体退化率或总体效果;
对未复现的题, **不得**把新生成的错误强行解释为历史回归的原因。

## 进度

- [x] 工程验收批 20 题 (id 按号排序前 20, 结果前固定): 20/20 配对落盘
- [x] 剩余 165 题 (rest165.ids): 165/165 配对落盘, 结束于 2026-12-01 00:57
- [x] 报告 `--report` (185/185, missing=0)
- 调用量: 370 逻辑请求 = **344 合法 arm + 26 infra arm** (逐 arm 600 s 外框超时; 20 题至少一臂 infra, 其中 6 题两臂皆超时)

## 全量结果 (185 题, 从逐题记录重算)

### 四格表与边际 (非 infra 165 题)

| | 新 Arm1 pass | 新 Arm1 fail | 合计 |
|---|---|---|---|
| **新 S₀ pass** | 76 (both pass) | 49 (reproduced) | **125 (75.76%)** |
| **新 S₀ fail** | 20 (flipped) | 20 (both fail) | **40** |
| 合计 | **96 (58.18%)** | **69** | 165 |

- S₀ 125/165 = 75.76%; Arm1 96/165 = 58.18%; 净变化 = 救回 20 − 回归 49 = **−29**
- 不一致对 b=49, c=20 → McNemar 精确双侧 **p = 0.000636**
- infra 20 题单列, 不进上表 (另: 四分类里的 not_reproduced 即 both pass 76)

### 状态的明确区分 (避免 "not_reproduced" 一名双义)

| 状态 | n | 占 185 | 占 165 非 infra |
|---|---|---|---|
| 两臂皆 pass (历史回归**不成立**) | 76 | 41.1% | 46.1% |
| **回归复现** (S₀ pass / Arm1 fail) | 49 | 26.5% | **29.7%** |
| 两臂皆 fail | 20 | 10.8% | 12.1% |
| 翻转 (S₀ fail / Arm1 pass) | 20 | 10.8% | 12.1% |
| infra (至少一臂超时) | 20 | 10.8% | — |

**未复现 = 116/165 = 70.3%** (两臂皆 pass 76 + 两臂皆 fail 20 + 翻转 20)。
"未复现" 中只有 76 道能支持"skill 无害", 另 40 道里仍有 20 道 Arm1 pass 而 S₀ fail。

### 复现的 49 道: 通过率分布 (Arm1 当次 pass_rate)

| pass_rate | n | 占比 |
|---|---|---|
| 0.0 (完全失败) | **32** | **65.3%** |
| 0.33 | 4 | 8.2% |
| 0.67 | 13 | 26.5% |

⟹ 约 **1/3 是部分通过, 约 2/3 是完全失败** (此前写成"2/3 部分通过"系方向写反, 已更正)。
按 hard 口径: 49 道中 hard=0 的 45 道 (0.00×32 + 0.33×4 + 0.67×9), hard=1 的 4 道 (0.67×4)。

### flipped 与 both_fail 的 hard 值 (定义澄清)

- flipped 按定义 = 新 S₀ fail / 新 Arm1 pass ⟹ **Arm1 必为 hard=1** (20/20 实测 pass_rate=1.0)。
  此前 "flipped 的新 Arm1 全部 hard=0" 与定义冲突, 系对字段的误读: 为 hard=0 的是**同一题的 A_s0 臂**, 不是 B_arm1。
- both_fail 的 Arm1 pass_rate: 0.0×16 / 0.33×1 / 0.67×3 (均 hard=0)。
- 已核验 370 arm 整体 `hard=1 ⇔ pass_rate=1.0`: (1,1.0)=227, (0,0.0)=80, (0,infra)=26, (0,0.667)=24, (0,0.333)=12, (0,0.5)=1。

### fail_reason 与"输出值与历史不同"的来源说明

复现的 49 道按当次 Arm1 fail_reason: stdout mismatch 31 / nonzero 10 / RuntimeError 5 / timeout 3。

> **来源限制 (必须注明)**: 历史 Arm1 产物**没有 response、没有 fail_reason** (Issue #140 已确认,
> 见 `d3-interface-diagnosis-20261130.md` §A3)。因此"29 道输出值与历史不同、无一道逐字相同"这句话
> **无法与历史原始输出比对**, 其唯一可核验的表述是"当次 29 道 mismatch 之间互不相同"。
> ⟹ 不能据此排除 evaluator 波动, 也不能据此认定是模型算法差异。
> 同理: stdout mismatch 不必然 = 输出格式错误 (也可能是算法算错); RuntimeError 不必然 = 入口错误。

## 裁决 (2026-12-01 按用户修订口径)

| 假设 | 裁决 | 现状 |
|---|---|---|
| 模型生成波动 | **波动现象明确** | 两臂皆 pass 76 + 两臂皆 fail 20 + 翻转 20, 同 skill 同 temp 0.0 下方向不稳定 |
| — 波动是否为主因 | **主因归属未证实 (P0)** | 185 题是按回归挑选 + 条件选择 + 均值回归; 回归复现 49 > 翻转 20, 不能把 skill 的负效应完全归给随机性 |
| 输出格式经验过度泛化 | 存在可疑信号, **需代码证据 (P1)** | mismatch 31 道的实际代码未与 skill 条款逐条对照 |
| 算法逻辑负迁移 | **尚未排除 (P1)** | mismatch 同样兼容"算法错" |
| 失败池覆盖不足 | **尚未研究 (P0)** | 移交 D2′ |
| 经验相互干扰 | **尚未确定 (P1)** | 单 skill 重生成无法分离条款贡献 |
| 入口规范冲突 | 暂无充分支持证据 (P2) | RuntimeError 仅 5, 且不等同入口错误 |

## 下一步的问题形式 (D2′/D4 的共同前提)

把每题视为生成分布: p_i(S) = P(hard_i = 1 | S), 目标量 J(S) = (1/N) Σ p_i(S)。
单次生成只是 p_i 的一次 0/1 采样, 所以 185、2676 上的任何差值都是**噪声估计**。
四个风险区 (均为待验证的机制假设, 不是已确认缺陷):
1. 失败池构建 — 单次失败可能是噪声 (D2′-A/B);
2. 经验生成 — 从单个失败样本归纳 (D2′-C/D/E);
3. 候选评估 — 单样本打分 (D4 paired rescore / adaptive resampling);
4. 晋升门控 — 在噪声上做选择 (D4 success preservation / subgroup)。

## 验收批的分类结果 (仅工程验收, 不作为继续与否的依据)

| 类别 | n |
|---|---|
| not_reproduced | 13 |
| reproduced | 2 |
| flipped | 1 |
| both_fail | 1 |
| infra | 3 |

## 期间发现 (详见 `docs/phase2_issues_202611.md`)

- #141 子进程假死 — 已修
- #142 manifest 被 GLM 探针误覆盖 — 已恢复并留审计字段
- #144 长思考题 600 s 外框超时 — 记录为 infra, 不并入模型失败

# 候选有效性审计完整总结 (2026-12-01)

## 一、问题成因

### 观察到的现象
A/B/C/D/E 五个 run 反复暴露同一问题: Skill Evolver 能产生正向 delta 候选 (Δ>0), 但严格 CI>0 门控下大量候选被拒绝, best 长期停滞。Run C 运行 9 小时、6 轮迭代, iter6 产生 +0.061/+0.047/+0.042 三个高 delta 候选, 全部因 CI 卡零界被拒, best 始终停留在 S₀。

### 用户提出的核心判断
算法能产生正向候选, 但难以将其转化为持续性能提升。此前主要解决了算法结构问题 (E 的自主发现/结构扩展/策略继承), 现在应转向搜索效率与候选选择问题。不应简单降低 CI 门槛, 而应改变候选评估和进化资源分配机制。

### 审计发现的问题链条
```
overlay 算子系统性 no-op (83-100%)
  ↓ 根因
donor 池枯竭 (archive CI>0 节点: C=0, D=1)
  ↓ 根因
select_section_donors 的 val_ci>0 硬门 (skill_evolver_math.py:2491)
  + CI>0 晋升极少 (A2/B3/C0/D1) → donor 池几乎为空
  ↓ 后果
overlay 即使取到 donor, donor section 与 best 一致 → 重组文本=best → no-op
  ↓ 后果
no-op 候选被完整 API 评估 (71题×k=3×2=426 calls/个), 产出纯 A/A 噪声 delta
  ↓ 叠加
rescue_on_reject 死标志 (Issue #27) → CI≤0 的潜力候选无救援通道
  + archive 对潜力候选是 graveyard (存储但不消费)
  ↓ 最终
正向候选无法晋升, best 停滞, 搜索资源浪费在无效候选上
```

## 二、代码错误

### Bug #27: rescue_on_reject 在 math evolver 中是死标志
- **位置**: `skill_evolver_math.py` / `skill_evolver_math_e.py`
- **错误**: launch 脚本 `launch_livemath_runD_v32.sh` 传了 `--rescue_on_reject=True`, 但该 flag 在 math evolver 中**仅有 `add_argument` 定义, 无任何 `getattr(args, "rescue_on_reject")` 使用**。该机制仅在 `skill_evolver_aime_v2.py` 实现 (:3559, :3717, :4105, :4364), 从未移植到 math evolver。
- **影响**: Run D 的 34 个正向未晋升候选全部被严格 CI>0 门丢弃, 无任何救援。设计意图 (CI≤0 但子集信号正→救援晋升) 完全未执行。
- **记录**: docs/phase2_issues.md Issue #27

### 设计缺陷: select_section_donors 的 val_ci>0 硬门
- **位置**: `skill_evolver_math.py:2491` `if nd.val_ci <= 0: continue`
- **问题**: crossover/overlay 的 donor 选择硬性排除所有 CI≤0 的 archive 节点。archive 中 31 个 Δ>0 但 CI≤0 的潜力候选永不被选为 donor, 形成 "graveyard" (存储但不消费)。
- **影响**: donor 池枯竭 (C=0, D=1), overlay 无法获得有效 donor → 83-100% no-op。

### 设计缺陷: 复合算子准入门过严
- **位置**: overlay/expand/crossover 准入 `admitted = (pass>=base-0.06) and (ci>0)`
- **问题**: CI≤0 的复合候选直接丢弃, 不入 archive。实测 D archive 中 0 个复合节点 (overlay/crossover/expand attempted=6/0/6, admitted=0/0/0)。
- **影响**: 复合算子产出的潜力候选无保留路径。

### 缺失: Candidate Validity Gate (前置有效性检查)
- **问题**: 无任何前置检查过滤 no-op / 重复候选。no-op overlay 直接进入完整 API 评估, 浪费 ~7668 次调用。
- **修复**: 设计 V1 (文本变化) + V2 (历史重复) 前置 Gate, Gate 回放验证零误杀, 可节省 ~8094 calls/run。

## 三、最终输出的内容

### 审计产出文件
| 文件 | 内容 |
|------|------|
| `rl/train/verl1/outputs/diag_reeval_20261201/candidate_validity_audit_20261201.md` | 完整审计报告 (133行) |
| `rl/train/verl1/outputs/diag_reeval_20261201/prereg_candidates.json` | 修正后 8 候选预注册清单 (含 cand+parent 全文) |
| `rl/train/verl1/outputs/diag_reeval_20261201/prereg_candidates.json.orig` | 原始 8 候选 (含 no-op #2) |
| `rl/train/verl1/outputs/diag_reeval_20261201/prereg_amendment_log.md` | 候选资格修正记录 (非事后调整) |
| `rl/train/verl1/outputs/diag_reeval_20261201/diag_reeval.py` | 诊断复评脚本 (Mock 验证通过) |
| `rl/train/verl1/outputs/diag_reeval_20261201/reeval_results.json` | 复评结果 (运行中) |
| `docs/phase2_issues.md` Issue #27 | rescue_on_reject 死标志 bug |
| `docs/run_f_design_20261201.md` | Run F 设计文档 (分阶段验证) |
| `memory/candidate-validity-audit-20261201.md` | 审计 memory 记录 |

### Candidate Validity Gate 设计
```
V1. 文本变化检查: hash(cand.strip()) != hash(parent.strip())
    失败 → INVALID_NOOP, 跳过 API 评估 (零 API 成本)
V2. 历史重复检查: hash(cand) 未在本 run 已评估候选中出现过
    失败 → INVALID_DUP, 复用历史评估结果 (合法缓存)
V3. (可选) 结构完整性: cand 含必需 section
通过 V1+V2 → 进入正式 API 评估
```
Gate 回放验证: V1+V2 正确识别全部 19 个无效候选 (18 no-op + 1 重复), **零误杀**, 节省 ~8094 API calls/run。

## 四、导致的结果

### 实验数据: 全算子候选有效性汇总
| run | operator | eval | no-op | pos(Δ>0) | CI>0晋升 | CI≤0潜力 | neg |
|-----|----------|------|-------|----------|----------|----------|-----|
| A | facet_edit | 18 | 0 | 10 | 2 | 8 | 8 |
| B | facet_edit | 71 | 0 | 35 | 3 | 32 | 36 |
| B | expand | 6 | 0 | 4 | 0 | 4 | 2 |
| B | crossover | 1 | 0 | 1 | 0 | 1 | 0 |
| B | overlay | 6 | **5** | 3 | 0 | 3 | 3 |
| C | facet_edit | 18 | 0 | 12 | 0 | 12 | 6 |
| C | expand | 6 | 0 | 4 | 0 | 4 | 2 |
| C | overlay | 6 | **6** | 4 | 0 | 4 | 2 |
| D | facet_edit | 71 | 0 | 32 | 1 | 31 | 39 |
| D | expand | 6 | 0 | 0 | 0 | 0 | 6 |
| D | overlay | 6 | **6** | 3 | 0 | 3 | 3 |
| E | facet_edit | 24 | 0 | 12 | 1 | 11 | 12 |
| E | expand | 2 | 0 | 1 | 0 | 1 | 1 |
| E | overlay | 1 | **1** | 0 | 0 | 0 | 1 |

**结论**: facet_edit/expand/crossover 全有效 (0% no-op), **overlay 系统性失效 (83-100% no-op)**。

### 实验数据: A/A 零效应噪声分布 (18 个 no-op overlay)
- **n=18, mean=+0.0023, std=0.0280, range=[-0.0610, +0.0563]**
- **56% 正 delta (假阳性增益)** — 同 skill 对比自身, 超半数显示"正向"
- **|delta|>0.03: 5/18** — 最大假增益 +0.0563 (D iter5 overlay)
- 重复评估验证: D best-vs-best 5 iter range **0.080**; C S₀-vs-S₀ 6 iter range 0.047
- **CI 门控在 no-op 上未误判 (0/18 通过 CI>0)**

### 实验数据: 名义候选 vs 实际有效候选
| run | 名义EVALUATED | no-op | 重复 | 实际有效 | 有效率 |
|-----|---------------|-------|------|----------|--------|
| A | 18 | 0 | 0 | 18 | 100% |
| B | 84 | 5 | 4 | 75 | 89% |
| C | 30 | 6 | 5 | 19 | 63% |
| D | 83 | 6 | 4 | 73 | 88% |
| E | 27 | 1 | 0 | 26 | 96% |

### 实验数据: API 消耗浪费
- no-op 浪费: ~7668 次调用 (18×71×3×2), 占 60000 预算的 ~13%
- Gate 应用后可节省: ~8094 calls/run (B/C/D 各 ~2556)

### 实验数据: 评估口径一致性 (五 run 同口径)
- eval_k=3, split=livemathematicianbench_1-3-6_seed42, shuffle=0, n=71, EVAL_TEMP=0.3
- val_delta = cand_pass − parent(incumbent)_pass, 逐题聚合
- per_item_delta {qid:[单值]} len=1 (非 k 次采样)
- bootstrap_ci_lower: 2.5th percentile, n_boot=1000, seed=42, 题级(n=71) bootstrap

## 五、对研究方向的结论

### 1. overlay no-op 是 donor 池枯竭的表征, 非独立 bug
overlay 失效的根因是 `val_ci>0` 硬门 + CI>0 晋升极少 → donor 池空 → 无有效 donor。修复需放宽 donor 准入, 但这与 rescue_on_reject 是独立改动, 不应混合验证 (用户指令第9条)。

### 2. A/A 噪声 σ≈0.028 是统计瓶颈的量化
n=71/k=3 评估的 A/A 噪声 std=0.028, 单次可产生 ±5-8pp 假增益。预注册的 8 个潜力候选 (Δ+0.042~+0.061) 中, 部分增益可能由 A/A 噪声构成。k=6 (复评) 预期噪声降 √(3/6)≈0.71 → σ≈0.020, 可区分真实信号与噪声。

### 3. CI 门控本身在 no-op 上未误判
0/18 no-op 通过 CI>0 门, 说明 bootstrap CI 在 A/A 噪声上有一定保守性。但 facet_edit 重复候选 (B iter4/iter6 同文本, delta +0.005 vs -0.024) 显示 CI 门无法区分真实候选的采样波动。

### 4. 第二阶段应分两步
- **先解决无效候选** (Candidate Validity Gate, 零 API, 阶段0): 消除 no-op/重复浪费
- **再研究真实潜力候选的统计功效** (Run F 自适应评估, 需 API, 阶段1-3): 基于复评结论设计追加验证

### 5. 不降低 CI 门槛的理由成立
A/A 噪声 56% 假阳性 + 最大假增益 +0.056 证明: 降低 CI 门槛会大量放行噪声。正确方向是提高评估精度 (增 k) + 消除无效候选 (Gate) + 对真实潜力候选追加验证 (F), 而非放宽门控。

## 六、当前执行状态
- ✅ 零 API 审计完成 (候选有效性 + 机制审计 + Gate 回放验证)
- ✅ 预注册候选选择 + 修正 (8 候选, 含 no-op 排除)
- ✅ 诊断复评脚本编写 + Mock 验证通过
- ✅ F0 Candidate Validity Gate 已实现+提交 (branch f0-candidate-validity-gate, 70/70 回归测试通过)
- ⏳ 诊断复评执行中 (PID 131045, k=6, 8 候选, ~6816 calls, ETA ~2h)

### 复评进度 (更新中, k=6 vs 原 k=3)
| # | 来源 | iter | 算子 | facet | 原始Δ | 原始CI | 复评Δ | 复评CI | 收缩% | 判定 |
|---|------|------|------|-------|-------|--------|-------|--------|-------|------|
| 1 | C | 6 | facet_edit | Option Comparison | +0.0610 | +0.0000 | +0.0352 | -0.0070 | 42% | POTENTIAL |
| 2 | D | 2 | facet_edit | Option Comparison | +0.0563 | -0.0094 | +0.0164 | -0.0211 | 71% | NOISE |
| 3 | B | 4 | facet_edit | Option Comparison | +0.0563 | -0.0188 | -0.0070 | -0.0657 | 112%反转 | NOISE |
| 4 | B | 1 | facet_edit | Option Comparison | +0.0516 | -0.0047 | +0.0376 | -0.0000 | 27% | POTENTIAL |
| 5 | A | 1 | facet_edit | Hypotheses | +0.0469 | -0.0000 | +0.0258 | -0.0047 | 45% | NOISE |
| 6 | C | 6 | facet_edit | Theorem-Level Precision | +0.0469 | -0.0047 | +0.0305 | -0.0117 | 35% | POTENTIAL |
| 7 | B | 6 | crossover | xo:Option Comparison+Theorem-Level Precision | +0.0423 | -0.0188 | -0.0047 | -0.0540 | 111%反转 | UNCONFIRMED |
| 8 | E | 1 | expand | Meta-Option:Stronger-Result | +0.0423 | -0.0141 | +0.0047 | -0.0329 | 89% | UNCONFIRMED |

**复评完成 (8/8)**: 0 PROMOTE / 3 POTENTIAL / 5 UNCONFIRMED。
原始Δ均值+0.0505→复评Δ均值+0.0173, 整体收缩 66%。8/8 收益缩水, 2/8 符号反转 (#3/#7)。
全部 8 候选原始均未晋升 (orig CI≤0), 复评确认 CI 跨零判断无误 (无一 PROMOTE)。
3 个 POTENTIAL (#1/#4/#6) 保持 >+0.03 点估计 → 真信号可能存在但被统计检出力掩盖。
NOISE→UNCONFIRMED 改称 (用户要求2): 不据单次缩水断噪声, k=3→k=6 差异含选择偏差+向均值回归+精度变化, 不可单归因。
完整 7 项分析见 docs/reeval_supplemental_analysis_20261201.md。

⚠️ 用户补充要求 (见 docs/reeval_supplemental_analysis_20261201.md): NOISE 分类改 UNCONFIRMED (除非有充分噪声证据); 候选#8 ≠ E已晋升候选 (已核实); 不据单候选推断算子优劣; 区分四种效应。复评完成后按 7 项要求重新分析。

- ⬜ Run C L2/L3 正式评估 (待复评完成后排队)
- ⬜ Run F 阶段2/3 设计定稿 (待复评结论)

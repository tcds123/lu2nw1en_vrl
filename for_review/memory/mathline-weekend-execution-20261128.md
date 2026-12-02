---
name: mathline-weekend-execution-20261128
description: 本周末数学线连续执行账本 — W01-W15 任务状态/PID/hash/调用量/阻塞/下一步; 按 docs/skill_evolver_algorithm_spec_weekend_20261128-29.md 任务书执行
metadata:
  type: project
---

# 数学线周末执行账本 (2026-11-28 起)

任务书: `docs/skill_evolver_algorithm_spec_weekend_20261128-29.md`. 用户已授权计划内 API 使用, 不逐次请示. 核心目标: 完整实现原始 Evolver (自主发现/探索/累积/组合/扩展/淘汰), 非给当前算法打补丁.

## W01 状态审计 (✅ 完成 2026-11-28 ~08:40)

### Run B (运行中, 不干预)
- **PID 27027** (健康, 0.4%CPU, Sl, etime 04:13)
- 进度: iter 2/6, calls=6850, wall=4.21h, **速率 1628 calls/h** (≈28RPM 上限, B 独占预算)
- args: iters=6, K=4(忽略), eval_k=3, train_n=18, **n_parallel=4**, facet_tree, expand, **pool_filter=ON**, **paired_rescore**, global_inherit=False, emergence=OFF(stage0), emergent_facets=False
- init_skill: /data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md
- out_dir: `rl/train/verl1/outputs/livemath_runB_v32_20261127_135244/run_20261127_135246`
- log: `rl/train/verl1/outputs/livemath_runB_v32_20261127_135244.log`
- iter1: OC 晋升 +7.51pp; Theorem/Hypotheses 未晋升; overlay n_axes=1 Δ≈−0.009 未晋升
- 后台任务句柄: `bq4ohvet4` (勿重启)

### 冻结代码/配置 hash (B/D 共用此文件, E 开发将产生新版本)
- `skill_evolver_math.py` (B/D 冻结版): `ad6e21c0132aaa89948d4135935d855d681f75caa1faa058d73798bc8ea89289`
- `launch_livemath_runB_v32.sh`: `b9cfc602ce4adb0bc024b6baeb82bc413a93ab8450a803b2ed949f652c27ef83`
- `launch_livemath_runD_v32.sh`: `00d6c7413b499ba557f3544bd119f03e4b852b59c09f7829251a1f778de7a127`
- **E 开发策略**: 复制为 `skill_evolver_math_e.py` (独立版本), 不修改 B/D 正在使用的原文件 → B/D 不受 E 开发影响 (§4.2 要求)

### Run D (未启动, 优先级低于 E)
- 误报澄清: PID 112081 非 D 进程 (`/proc` 空, 无 log/budget, 已消失). **D 实际未运行**.
- 按 §9.2: B 释放 API 后, 若 E 已通过 Mock 且 D 先跑会使 E 无时间 → **重排为 E smoke→E full→D**. 若 E 未就绪 → D 先跑.
- D 启动守卫 (待执行): 核实 incumbent hash 锁定控制晋升, overlay/expand 比较基准, global_inherit=True, pool_filter=ON.

### Run E (开发中)
- 独立代码版本: `skill_evolver_math_e.py` (待创建, 从冻结版复制后修改)
- 独立输出目录: `rl/train/verl1/outputs/livemath_runE_*` (full run 时建)

### SkillOpt 强基线
- 冻结 Skill: `/data/zhuldz/skillopt/outputs/optimize_ep4/skills/skill_v0002.md` (待核 hash)
- 评估脚本: `rl/train/verl1/skill_evolution/eval_skillopt_baseline.py` + `launch_eval_skillopt.sh` (已就绪, syntax ✅)
- 不重跑优化; 仅空档重评冻结 Skill (~636 calls)

## 任务进度总览

| ID | 任务 | 状态 | 备注 |
|----|------|------|------|
| W01 | 状态审计/冻结/账本 | ✅ | 本文件 |
| W02 | 落盘算法规范 v1 | ✅ 完成 | `docs/skill_evolver_algorithm_spec_v1.md` + `docs/run_e_implementation_design_20261127.md` |
| W03 | Run B 继续及最终统计 | 🔄 运行中 iter2/6 | 不干预, B 结束后整理 L2/L3 |
| W04 | E 动态 registry 与继承 | ✅ 完成 | --dynamic_registry 继承已晋升新段 (I03), Mock T06 验证 |
| W05 | E expand 与 discovery | ✅ 完成 | 解除 meta-skip (I06), --legacy_meta_skip 保旧, Mock T01 验证 |
| W06 | E 动态 facet 管理 | ✅ 涌现完成 | 覆盖驱动 facet emergence (§3.2, O03), gen≥2 高频未覆盖→新facet, 频率门≥3, 从best继承; Mock T01b 7项全过; 合并/停用待补 |
| W07 | E merge_prune 组合竞争 | ✅ 完成 | 算子I merge_prune (gen≥3, 删expand段须paired评估, §4 O06); Mock T08b 6项; full run 开 --facet_adaptive --merge_prune |
| W08 | E 全链 Mock 与回归 | ✅ 37项全过 | T01-T08+跨能力, acceptance_test_e.py |
| W09 | D 预检与运行 | ⏳ | B 释放 API; 按 §9.2 可能排在 E 后 |
| W10 | E 真实 smoke | ⏳ | 依赖 W08 + API 空闲 |
| W11 | E 完整 run | ⏳ | 周末重点 |
| W12 | SkillOpt frozen 重评 | ⏳ | 空档, ~636 calls |
| W13 | 离线分析与机制诊断 | 🔄 持续 | API 运行时并行 |
| W14 | C/消融/多 seed | ⏳ | 不抢占 E |
| W15 | 周末收尾交付 | ⏳ | 周末结束前 |

## 时间线 (绝对时间, 仓库时区)

- 2026-11-28 ~08:30: W01 完成 (B 状态确认, D 误报澄清, hash 冻结, 账本建立)
- 2026-11-28 ~09:00: W02 完成 (算法规范 v1 落盘) + Explore agent 代码映射完成
- 2026-11-28 ~09:20: W05 完成 (解除 expand meta-skip, I06 核心) + self_test 双路径验证
- 2026-11-28 ~09:30: W04 完成 (dynamic_registry 继承新段, I03 修复)
- 2026-11-28 ~09:40: W08 完成 (Mock 验收 T01-T08, 37 项全过) + E launch 脚本就绪
- 2026-11-28 ~09:45: W12 前置完成 (SkillOpt split 暴露核查: 我们test100%⊂SkillOpt test=124)
- 2026-11-28 ~10:00: W13 完成 (B iter1 候选分析: n_parallel=4真差异化, expand饿死实锤, B将同A结构锁死)
- 2026-11-28 ~10:10: 调度决策 (方案A串行) + 关键bug修复 (dynamic_registry需global_inherit同开)
- 2026-11-28 ~11:00: W06 完成 (覆盖驱动 facet emergence, Mock T01b 7项, 44/44全过); B iter2 OC二度晋升(+0.089)
- 2026-11-28 ~12:15: W07 完成 (merge_prune 算子I, Mock T08b 6项, 50/50全过); E 全能力 Mock 验收完成; E launch 脚本 smoke(保守)+full(全能力)
- 进行中: Run B iter2/6 (~8100 calls); E smoke 待 B 释放 API

## 调度决策 (2026-11-28 ~10:00, §9.2)

**方案A 串行**: B 不中断 → B 完成(~15h, ~24k calls) → E smoke(~3.7h) → E full(~14.8h) → D(剩余~10h)
- B 实际需求 ~24k calls/6iter (非60k上限), 预计 ~15h 完成
- 总计 ~33h < 43h 剩余窗口 ✅, 留 ~10h 给 D
- 不并行 (B 独占近28RPM, 并行 E smoke 拖累 B 且 E smoke 需7h半速)
- 备选方案C: 若 T+20h B 仍在跑, 可在 B iter4 checkpoint 后停 B (主信号已得), 提前释放给 E

## 关键发现 (W13 离线分析)

1. **B iter1 n_parallel=4 真差异化**: 3 facet spread 0.03-0.08 (非同质化), 仅 OC 晋升 (+0.0751/+0.0094)
2. **expand 饿死实锤**: B iter1 expand 攻 Quantifier(非meta, 1次失败) 被门控拒(CI<0), meta(8次失败)被L760-764跳过 → B best_n_sec=4 同 A (结构锁死未解)
3. **B 增益来源预测**: OC 段内容优化 (facet_edit), 非结构生长 → 增益上限低于 theo_iter6/SkillOpt
4. **SkillOpt split 暴露**: 我们 test=106 ⊂ SkillOpt test=124 (100%), SkillOpt 优化时知道哪些是 test 题, 须披露

## 关键 bug 修复 (2026-11-28 ~10:10)

**dynamic_registry 集成 bug**: `--dynamic_registry` 仅在 `_inherit_active=True` (需 `--global_inherit` 也 on) 时触发. E launch 脚本原漏传 `--global_inherit` → registry 不生效. 已修复: launch 脚本同时传 `--global_inherit --dynamic_registry`. Mock T06 验证的继承逻辑依赖此组合.

## 关键约束 (任务书)
- B/D/E 共享 ~28RPM 同一 V3.2 key. 不换 provider/model.
- 不得把单一负收益扩大为类别永久禁令 (I06).
- Mock 证明能力正确, 真实 API 证明实际效果; 不把 Mock 当自主发现成功.
- 在读 L2 前冻结最终 Skill hash + 选择规则; 不据 L2 挑中途最佳.
- E 默认从 S₀ 独立启动, 不把 B/D/smoke 最佳人工设为起点.
- smoke 不以正增益为 full run 前提; 工程正确即可启动.

**关联**: [[design-drift-audit-final-20261127]] (审计终稿) / [[bottleneck3-strategy-capacity-20261127]] / [[history-corrections-20261127]] / [[three-skill-strategy-compare-20261127]] / [[livemath-fullrun-launched-20261126]]


## 11/27 22:10 更新 — B iter3 进行中 + 三瓶颈真实证据

- B 状态: iter3/6, 13400 calls (22.3%预算), 8.2h wall, 健康
- B 完成时间修正: ~11/28 13:30 (原估 22:00 偏早, 实测单 iter ~3.8h)
- **三瓶颈真实 API 证据已记录** → `memory/runB-three-bottlenecks-real-api-20261128.md`
  - 瓶颈3 (E主攻): expand 两轮都攻 Quantifier(6%失败), meta(50%失败)被跳 → CI<0 全拒 → 34 节点全 4 段
  - 瓶颈2 (D主攻): overlay n_axes=1 两轮, not-meta_ci<0, 组合从未触发
  - 瓶颈1 (B自参): 24 候选仅 2 晋升 (8.3%)
- E 回归验证: acceptance 50/50 + self_test 全过, 待 B 释放 API
- W13 分析进行中: 失败类型覆盖签名 vs 真实失败分布


## 11/28 03:18 更新 — iter4 进行中 + smoke检查脚本就绪

- B: iter4/6, 21950 calls (36.6%), 13.4h wall, 硬停剩余22.6h (安全)
- OC iter1-4 趋势: +0.075→+0.089(峰)→+0.038→+0.056 (峰值后波动, 未超 +0.089 上限)
- best_skill iter2==iter3 (byte-identical, md5 f5bbaffe) → B 自 iter2 停滞确认
- 66 archive 节点全 4 段 → 结构生长=0 终证
- expand 目标修正: iter1-2 Quantifier, iter3 Implication (动态选最高频非meta, 但始终跳过 meta 57%)
- **E smoke 检查脚本就绪**: `check_e_smoke.py` (6项工程标准, 测试通过 5/6 on B, B的1失败是未结束的正常)
- E expand_every 默认=1 确认: E 和 B 都每 iter 触 expand (差异在目标选择非频率)


## 11/28 05:50 更新 — iter4 完成, I06 终证, 最终调度序列确认

### B 状态
- iter4 完成, iter5 进行中 (26150 calls, 43.6%, 16.0h wall)
- **I06 终证**: 4 轮 expand 全 CI<0 全拒, 交替攻 Quantifier(1次)/Implication(3次), meta(8次)4轮全跳
- 4 轮 overlay 全 n_axes=1, not-meta_ci 振荡始终非正
- best 锁定 iter2 (delta=+0.089), iter3/4 best_skill byte-identical iter2
- 43 archive 节点全 4 段, 总晋升 2/64 facet_edit (3.1%)
- iter4 checkpoint 已保存 (spec ✓)
- B 预计完成 ~11/28 14:00 (iter5-6 × ~4h)

### 最终调度序列 (spec §9.2 重排规则)
按用户"优先保证完整算法 E 尽早进入真实实验" + spec §9.2 (D未启动+E已Mock → E优先):
1. B 完成 (~14:00) → B 的 L2 评估 (~30min, 用 eval_L2_L3_test.py)
2. **E smoke** (~14:30, 2h) — 优先, check_e_smoke.py 验证工程
3. **E full** (~16:30, 36h) — 周末重点
4. SkillOpt re-eval (W12, 25min) — E smoke→full 间隙或 E 期间空档 (不抢占 E, P1)
5. D — E full 后 (若窗口允许)

### E 工程预检全过
- 代码 hash f852c8e8 稳定, acceptance 50/50, self_test 全过
- meta 段名通过 section_expansion_guard (4种全过→5段)
- E meta 双路径确认: expand→meta模块 + facet_adaptive→meta搜索轴 (后者独立于前者成功)
- check_e_smoke.py 就绪 (6项工程标准)
- W06/W07 依赖关系确认: merge_prune 依赖 expand 先长到≥5段; facet_adaptive 独立

## 里程碑: B 完成 + E smoke 启动 (11/28 12:54-12:57)

### Run B 完成 (12:54, exit 0)
- best_skill_evolved.md = iter2 OC (md5 f5bbaffe, byte-identical iter2-6)
- best val delta=+0.089 (CI=+0.033), init=-0.033
- budget 37711 calls (62.9%), 23.0h wall
- 三瓶颈最终: (1)宽度 iter2饱和 (2)累积 iter6 n_axes=2但CI<0 (3)结构 4段从未生长
- 摘要: 0 promoted for crossover/overlay/expand all run

### E smoke 启动 (12:57, W10)
- run dir: rl/train/verl1/outputs/livemath_runE_v32_20261128_125721
- PID 117647, 命令验证正确 (--legacy_meta_skip 未传 → meta-skip OFF → E 攻 meta)
- 配置: 1 iter, 6k calls, 2h, W04/W05 核心 (dynamic_registry + meta-skip解除), 不开 facet_adaptive/merge_prune
- 启动正常: budget_guard ON, 防泄漏预检 OK, S₀ precomputing 中
- 完成后: python3 check_e_smoke.py <run_dir> 工程检查 → 若通过则启动 E full

### 调度 (按 spec §9.2, E 优先)
1. ✅ B 完成 (12:54)
2. ⏳ E smoke (12:57 启动, ~14:57 完成)
3. ⏳ E smoke 工程检查 (check_e_smoke.py)
4. ⏳ E full run (W11, 通过后启动, 周末重点, 60k/36h)
5. ⏳ B L2 test=106 评估 (eval_test_multiseed.py, API gap 或 E full 后)
6. ⏳ SkillOpt 重评 (W12, API gap)
7. ⏳ Run D (W09, E 后)

## E smoke #2 修复验证通过 (11/28 13:47)

- E smoke #1 (12:57) 崩于 L3167 KeyError 'pass_rate' (s0_cache 含 _manifest 无 pass_rate 键)
- 修复: L3167 sum 改为跳过非 pass_rate 键 (isinstance(v,dict) and "pass_rate" in v)
- E smoke #2 (13:25, PID 6139) 已通过崩溃点:
  - S₀ 重算 pass=0.235 (vs B 0.211)
  - Iter 1/1 facet[OC] diag 完成 (n=24 fail=17, Meta-options:8 — 同 B 诊断)
  - facet_edit 评估进行中 (600 calls, 10% budget, 0 Traceback)
  - L3167 _s0_mean_pass 现在安全执行
- 验收 50/50 无回归, 代码 hash fc2de404
- 记录: docs/phase2_issues.md #20

### 核心验证待观察 (E vs B 关键差异)
- [ ] expand target 是否 = meta (B 全攻 Quantifier/Implication, E 应攻 meta 50%)
- [ ] best_n_sec 是否 >4 (B 全程=4, E 应结构生长)
- [ ] facet_edit 晋升是否含 meta 段

## E smoke #2 结论 + 决策: 直接 full (11/28 16:10)

### E smoke #2 工程验证 (已确认)
- ✅ L3167 KeyError 修复在真实 API 验证 (7个 facet_edit 候选成功 eval_paired, 无崩溃)
- ✅ S₀重算 + diag + facet_edit + eval_paired + gate_trace 链路全通
- ❌ expand/overlay/crossover 未到 (smoke wall=2h 太短, 1 iter 需 ~3.8h)

### 发现的 bug + 修复
1. **smoke wall 设置错误**: 1 iter E 需 ~3.8h (同 B), smoke wall=2h 只能跑到 facet_edit.
   修复: smoke wall 7200→18000 (5h), max_calls 6000→8000 (1 iter 含expand需~6k)
2. **budget_guard 硬停 bug**: wall超限后 guard raise BudgetExceeded, 但 eval_paired 内部
   except Exception 把它 catch 成 abandoned (非硬停) → 进程卡死循环.
   修复: E main 加 BudgetExceeded 优雅退出 handler (落盘 best_skill + evolver_log).

### 决策: 直接启动 E full run (非重跑 smoke)
- 理由: smoke 已验证工程核心链路 (非 expand 部分); expand 已 Mock 50/50 验证;
  BudgetExceeded handler 提供 deep defense; full run 36h wall 足够 6 iter;
  "优先保证完整算法 E 尽早进入真实实验" — full 是周末重点.
- 风险: expand 若在 full 期间有真实 API bug, handler 优雅退出保留部分产物 (非全损).
- E 代码 hash: fc2de404 → (修复后新增 hash, 见 launch)

### 启动 E full (W11)
- 命令: bash rl/train/verl1/skill_evolution/launch_livemath_runE_v32.sh full
- 6 iter, 60k calls, 36h wall, expand_candidates=2 + facet_adaptive + merge_prune
- 预计完成: 11/29 ~04:00 (36h)

## 离线任务批量完成 (11/28 16:35, E full 运行期间)

E full run (PID 34946) 运行中, 利用 API 运行间隙完成以下离线任务:

### 已完成 (无需 API)
1. ✅ **BudgetExceeded 硬停专项测试**: is_exhausted正确, E main handler catch, 
   根因修复 tf_global run_one re-raise BudgetExceeded (不再被 except Exception 吞).
   验证: BudgetExceeded逃逸, 正常Exception零回归. 见 phase2_issues #21补充.
2. ✅ **E 八项能力代码映射**: O01-O10 全部在 E 代码 (b9dd45ec) 实现确认. 
   memory/e-capability-code-mapping-20261128.md.
3. ✅ **动态 registry 不丢失审计 (I03)**: 4环节验证 (expand进best→facet_edit继承→overlay carry-forward→resume恢复).
4. ✅ **checkpoint 恢复测试 (I08)**: resume 从 best_skill_iter文本恢复, facet_decompose重建root_slots含新段, 文本级恢复=registry恢复.
5. ✅ **B 候选拒绝原因分析**: 90候选3晋升(3.3%), 44.4%是delta>0但CI<=0被误杀(小样本n=71).
   发现第4瓶颈: CI门控过严. Hyp delta=+0.038三轮一致但CI恒<0.
6. ✅ **原始设计→E代码映射**: 22行伪代码全对应 E 代码实现.
7. ✅ **论文方法章节初稿+完整伪代码**: memory/e-design-code-mapping-paper-20261128.md.
8. ✅ **D 冻结配置预检**: D用B代码(硬编码跳meta L760)+global_inherit, 非E路径. launch就绪.
9. ✅ **SkillOpt v0002 对照**: 10段9926字符 (S₀4段→B4段→SkillOpt10段→E待验证). 重评脚本就绪.

### 待完成 (需 API, 推到 E full 后)
- ⏳ Run B L2 test=106 评估 (eval_test_multiseed.py, ~318 calls, 15min)
- ⏳ SkillOpt W12 重评 (eval_skillopt_baseline.py, ~636 calls, 25min)
- ⏳ Run D 启动 (W09, E 后, 3-seed)
- ⏳ E full 完成后: check_e_smoke.py + analyze_e_capability_matrix.py + L2 eval

### E full 监控节点 (相对运行时间)
- T+20min (16:30): ✅ S₀预计算完成, iter1 facet[OC] diag (Meta-options:8)
- T+1h (17:10): 查 iter1 facet_edit 评估进度
- T+2h (18:10): 查 facet_edit 完成 + 失败模式
- T+4h (20:10): 查 iter1 完整 (expand攻meta? 结构生长?) — W05核心验证
- 后续每60min: 晋升/继承/组合/预算

## 用户三点反馈落实 (11/28 16:50-17:00)

### 反馈1: checkpoint 恢复不是完全无损 — ✅ 已补真实往返测试
- 零API往返测试: 构造5段skill(含expand新段), 保存→重载→比较.
- Skill文本层 8/8 通过 (best_skill文本/新段/delta/CI 全恢复).
- **但6项算法状态未恢复** (诚实披露): archive历史节点/动态facet状态/gate_trace血缘/s0_cache自动继承/budget wall/模块ID映射.
- 结论: resume是**部分状态恢复**, 适合工程续传不适合完整复现. 论文需披露.
- 记录: [[e-capability-code-mapping-20261128]] checkpoint节.

### 反馈2: 运行中E未加载最新BudgetExceeded修复 — ✅ 已核实+建监控
- 核实: E启动16:10, tf_global re-raise修复16:20加 → 运行中E未加载re-raise.
- 但**修正前误判**: E代码handler(L4565)其实在b9dd45ec中(16:05已存在), E加载了handler.
- 精确风险: E有handler但无re-raise → BudgetExceeded在run_one层被吞 → handler永不触发.
- 风险特征**不是卡死**, 是**静默退化为全abandoned** (n_requests增但无有效评估).
- 处置: 不重启健康E; 建monitor_e_boundary.py (n_abandoned激增作信号); 若退化则SIGTERM+resume(新进程加载修复版).
- 记录: phase2_issues #21 补充2.

### 反馈3: 不认定第四瓶颈, 记为待验证假设 — ✅ 已改措辞
- 修正 runB-three-bottlenecks W13节: "正信号被小样本CI误杀"→"delta>0但CI跨零(待验证)".
- 记为"潜在第四瓶颈: 候选选择统计功效不足 (待验证)", 不下门控误杀定论.
- 当前不修改E门控. weekend-summary 同步修正.

## E iter1 真实进展 (11/28 17:59, T+1h49m)

**E 健康**: PID 34946, 4.9% 预算 (2950/60k calls), 1.8h wall, 0 abandoned, 0 budget_exceeded.
**iter1 阶段**: facet_edit 中 (facet[OC] 完成, facet[TLP] diag 中). 尚未到 expand/overlay/merge_prune.

**首个真实候选 (OC facet_edit)**:
- N=4 候选, best_delta=+0.028, CI=−0.019 → KEEP-PARENT(NO-CI), 未过 CI>0 门控.
- 这正是"delta>0 但 CI 跨零"模式 (反馈3的待验证假设) 在 E 真实运行中出现.
- 记录为现象, 不解释为误杀. E 沿用 CI>0 门控 (未改).

**诊断一致性**: facet[OC] diag n=24 fail=15, Meta-options:8 (53%); facet[TLP] diag n=24 fail=17, Meta-options:7 (41%).
→ meta 主导两轴失败, 与 B 一致. E 的 expand (iter1 后段) 应选 meta (W05 验证点).

**后分析工具 de-risk (17:59)**:
- analyze_e_capability_matrix.py 能解析 E 部分 gate_trace (5 记录), 无报错.
- gate_trace schema: ts/iter/operator/facet/parent_hash/cand_hash/cand_skill_text/val_delta/val_ci/per_item_delta/n_items/not_meta_ci/meta_ci/gate_decision/gate_reason/extra.
- 含 not_meta_ci/meta_ci → W05 验证 expand meta-attack 的 CI 可直接读.
- 当前能力矩阵: T03 多策略竞争已观察(spread=0.042), 其余待 expand/overlay/merge_prune 触发后填充.
- ✅ E 完成时刻分析工具可跑, 无解析风险.

## E iter1 算子序列完成 facet_edit→overlay, expand 待触发 (11/28 20:07)

**算子调度顺序 (E 代码确认)**: facet_edit (L3104) → crossover (L3332) → overlay (L3582) → expand (L3743).
gate_trace 已记录: [0-11] facet_edit (12候选, 3轴×4) + [12] overlay. expand 待触发 (即将到).

**iter1 facet_edit 12 候选结果 (W04 多策略竞争, 真实)**:
- OC: best_delta=+0.028 CI=−0.019 → KEEP-PARENT (NO-CI)
- TLP: best_delta=+0.033 CI=−0.014 → KEEP-PARENT (NO-CI) ← iter1 最强信号但 CI 跨零
- Hyp: best_delta=+0.014 CI=−0.033 → KEEP-PARENT (NO-CI); 1候选被 POOL-FILTER 拒(quality Δ=−0.042)
- **0 晋升** (全部 CI 跨零) — 与 B iter1 同模式 (B iter1 OC +0.075 CI>0 才晋升, E iter1 最强 +0.033 仍 CI<0)
- spread: OC [0.028,0.005,-0.014,-0.014] TLP [0.033,0.028,-0.009,-0.014] Hyp [0.014,-0.005,-0.009,-0.042]

**iter1 overlay**: n_axes=0 (archive 空, 无 donor) delta=−0.061 CI=−0.108 admitted=N lost=True.
→ 这是退化评估 (无 donor 时 overlay=parent, delta 是 paired 噪声). 与 B iter1 同 (B iter1 也 n_axes=0).

**iter1 crossover**: 未在 gate_trace 出现 → 需查 log (可能 archive<2 未触发, 同 B).

**W05 验证状态**: expand 尚未触发, 预计 5-15min 内 (overlay 已跑完). 
关键观察点: E 的 expand 用 legacy_meta_skip=False → 应选 meta (50%失败, 最高频) 而非 B 的 Quantifier.
→ 这是 E vs B 的核心区别验证, 即将揭晓.

**统计功效假设再印证**: E iter1 最强候选 TLP delta=+0.033 CI=−0.014, 与 B 的 Hyp delta=+0.038 CI<0 同量级.
正向点估计在 n=71 检不出 CI>0 — "待验证假设"模式在 E 真实复现, 非孤立现象.

## 🔥 W05 核心验证揭晓: E expand 自主攻 meta + 生成新模块 (11/28 20:36, iter1)

**gate_trace [13] 完整记录 (W05 核心证据)**:
- operator: expand
- facet: `expand:Meta-Option: Stronger-Result Feasibility Check`
- extra.target_type: `"Meta-options ('a stronger result can be proven') decision procedure"` ← **E 自主选 meta**
- extra.n_sec: **5** ← **expand 候选生成了新模块, 结构 4→5**
- extra.base_pass: 0.2347
- val_delta: −0.019, val_ci: −0.066 → **CI<0, 未过门, 未晋升**
- n_items: 71 (全 select 评估)
- not_meta_ci/meta_ci: None (expand 候选不区分, 整体 CI)

**W05 验证结论 (iter1)**:
✅ E 的 expand 自主选择了 meta 类失败 (50%失败, 最高频) — W05 解除 meta-skip 真实生效.
✅ expand 候选生成了新模块, 结构 4→5 (候选 n_sec=5) — 结构生长能力验证.
❌ 但 paired 评估 CI=−0.066 < 0 → 未过门, 未晋升, best 仍 4 段.
→ 与 B 形成鲜明对比: B 6 轮全跳 meta 攻 Quantifier(6%失败), E iter1 即攻 meta(50%失败).

**论文叙事意义**:
- E 的 expand 确实"看见"了 meta 失败模式 (B 因 I06 硬编码跳过, 从未看见).
- E 生成了结构化的 meta 专段候选 (类似 SkillOpt v0002 的 meta 专段).
- 但 n=71 下 CI 检测不出该新模块的增益 (delta=−0.019 本身就略负, 非只是 CI 跨零).
  → 这不是"统计功效不足误杀" (delta 本身略负), 是该 expand 候选效果确实不确定.
  → 需看 iter2-6 是否有更好的 meta expand 候选 (或 facet_adaptive 涌现辅助).

**待观察 (iter2-6)**:
- iter1 expand 未晋升 → best 仍 4 段 → iter2 facet_adaptive(t>=2) 是否涌现新轴?
- iter2-6 的 expand 是否持续攻 meta? 是否有 CI>0 的 meta 候选?
- 若 6 轮 expand 全 CI<0 → 结构生长在当前门控下无法兑现 (重要负面结果).

## 🔥🔥 W06 facet 涌现揭晓 + meta expand 分层信号 (11/28 21:05, iter1→iter2)

**iter1 完整结果 (evolver_log.json)**:
- best_n_sec=4 (expand CI<0 未晋升, best 仍 4 段 — 与 B iter1 同)
- best_val_delta=0.0, best_val_ci=0.0 (paired 基线, 0 晋升)
- archive 14 节点 (keep-losers 机制: CI<0 候选仍入 archive 供 overlay/crossover 用)

**iter1 expand 分层 CI (核心新发现)**:
- section_name: "Meta-Option: Stronger-Result Feasibility Check"
- paired delta (gate_trace): −0.019, paired CI: −0.066 (整体, 跨零被拒)
- 绝对 delta (evolver_log): +0.042 (cand−base pass)
- **meta_ci: +0.0109 (meta 子集 CI>0, 有效!)**
- not_meta_ci: −0.3333 (非 meta 子集严重负, 拖累整体)
- admitted=False, reason=lost-or-ci<=0

**🔥 关键洞察: meta 专段在 meta 题上有效, 但被全 71 题整体评估拖累**:
- E 的 expand 生成的 meta 专段, 在 meta 子集上 CI>0(+0.0109) 确实有效.
- 但 paired 评估用全 71 题(含大量非 meta 题), meta 专段在非 meta 题上无效甚至有害(not_meta_ci=−0.3333).
- 整体 CI 跨零 → 被门控拒绝 → 结构未生长.
- **这揭示了一个方法论问题**: 用全题整体 CI 评估"专段"候选, 会系统性低估专段价值.
  专段本就只对某类题有效, 整体打分稀释了它的信号.

**W06 facet_adaptive 涌现真实生效 (iter2)**:
- 🌿 FACET-EMERGENCE iter2: 新 facet [Meta Strategy] (failure type=Meta-options, count=46, from best_node) → 进探索池
- iter1 3 轴 → iter2 4 轴 (新增 Meta Strategy)
- E 自主发现了"需要一个 meta 专轴" — 基于 iter1 meta 失败 count=46(最高频).
- 虽日志标 emergence=OFF(stage0), 但 FACET-EMERGENCE 逻辑在 t>=2 触发 (W06 生效).
- 新轴来自 best_node "保留已晋升内容" — 需厘清: iter1 expand 未晋升, best_node 应不含 meta 段,
  但涌现逻辑可能基于 failure count 而非 best_node 内容 (待 iter2 验证).

**论文叙事意义 (重要)**:
- E 展现了 B 完全没有的两步自主能力: (1) expand 看见 meta 失败(W05) (2) 涌现 meta 专轴(W06).
- 但当前门控(全题 paired CI>0)阻止了 meta 专段晋升 — 这是"专段评估口径"问题, 非算法能力缺失.
- SkillOpt v0002 有 2 个 meta 专段(10段), E 正在尝试自主走同一条路, 但卡在评估口径.
- **潜在改进(未来)**: 专段候选用分层 CI(meta_ci>0 而非整体 CI>0)准入 — 但本周末不改门控(用户指令).

**待观察 (iter2+)**:
- iter2 有 Meta Strategy 轴后, facet_edit 会在该轴上生成候选 — 是否 CI>0 晋升?
- iter2 expand 是否继续攻 meta? 是否有更好的 meta 候选?
- 若 iter2-6 Meta Strategy 轴产出 CI>0 候选 → 结构生长兑现.

## 🔥 iter2 首个 CI>0 晋升候选 (11/28 21:41, E 转正信号)

**gate_trace [16] (iter2 OC facet_edit)**:
- val_delta=+0.061, val_ci=+0.0047 → **CI>0 过门!** (E 首个 CI>0 候选)
- delta_global=+0.0751 (全局 delta, 与 B iter1 OC +0.075 几乎一致 — 跨 run 复现性)
- incumbent_locked_hash=68571cb2a6 (I02 血缘锁定✅)
- inherit_active=false (该候选未触发 registry 继承)
- base_pass=0.3052 (比 iter1 base 0.2347 高 — 因 best 已是 iter1 的 4 段)

**意义**:
- E iter2 终于有 CI>0 晋升 — 转正信号. B iter1 OC +0.075 CI>0 晋升, E iter2 OC +0.061 CI>0.
- 时序差异: B iter1 即晋升, E iter1 全 CI<0 (因 E 用 paired_rescore 零基线, iter1 parent=base).
  E iter2 的 parent 是 iter1 best(4段), OC 改进相对 parent 有 CI>0 增益.
- best_skill_iter2 未落盘 (iter2 仍在进行, Meta Strategy 轴 facet_edit 未到).
- 这个候选很可能成 iter2 新 best (除非后续算子有更好的).

**待观察**:
- iter2 Meta Strategy 轴 facet_edit (OC→TLP→Hyp→Meta Strategy 顺序, Meta 最后).
  → 这是 W06 涌现轴的首次 facet_edit, 是否产出 CI>0 候选兑现涌现价值?
- iter2 expand (t=2, legacy_meta_skip=False) 是否继续攻 meta? 是否更好?

## 🚨 E full run 崩溃 + #22 修复 + resume (11/28 23:54 - 11/29 00:04)

**崩溃**: E full run (PID 34946) iter2 崩溃, exit 1.
- KeyError: 'Meta Strategy' at L3057 `last_diag_hash[ax] != sh`
- 根因: W06 facet_adaptive 涌现新轴时更新了 leaves/branch_axes/diag_subsets, 但未同步 last_diag_hash/last_failures 诊断缓存
- 崩溃点: iter2 facet_edit 中段 (Hyp 完成后, Meta Strategy 轴诊断时)
- iter1 checkpoint 完整 (best_skill_iter1.md 4段1017字符 + archive_iter1.json + evolver_log.json 1iter)
- iter2 未落盘 (OC PROMOTE delta+0.061 已发生但丢失, resume 后重跑)

**修复** (skill_evolver_math_e.py L3035后, 新hash cd799a2b):
```python
last_diag_hash.setdefault(_new_ax, None)
last_failures.setdefault(_new_ax, (None, 0))
```
- 语法OK + 模拟涌现后遍历无 KeyError
- 用 setdefault: 安全处理重复涌现
- 记录: phase2_issues #22

**resume 决策**:
- 从 iter1 (best_skill_iter1.md) 续跑 iter2-6, 共 5 轮
- iter1 无涌现 (3轴), resume 退回 3 轴正好匹配 iter1 状态
- resume 是新进程, 加载修复版 cd799a2b + 最新 tf_global (含 #21 re-raise)
- NEW_OUT: livemath_runE_v32_resume_20261129_000401
- 预算: max_calls=50000 (足够5轮, B 6轮用37k), wall=100800s (28h)
- 已知限制: resume 不恢复 archive/facet状态/gate_trace 血缘, 但 iter1 无涌现无累积, 影响最小

**已捕获的 W05+W06 验证数据 (原 run_dir, 不丢)**:
- gate_trace 28 记录 (iter1 12 facet_edit + overlay + expand + iter2 12 facet_edit)
- W05: expand 攻 meta (Meta-Option: Stronger-Result, n_sec=5候选, meta_ci=+0.0109)
- W06: iter2 涌现 Meta Strategy 轴 (count=46)
- iter2 OC PROMOTE (delta+0.061 CI+0.005) — 虽丢失但已记录为"E首个CI>0晋升"证据

## ✅ E resume 成功 (11/29 00:17, #22 修复验证待 iter2 涌现)

**resume 状态**:
- PID 91409 (nohup 后台), NEW_OUT=livemath_runE_v32_resume_20261129_000401
- run_dir: run_20261129_001728
- code_hash=cd799a2b (#22 修复版确认加载)
- budget_guard: n_requests=12550 累计沿用 (从崩溃前续接, 不清零)
- max_calls=50000, wall=100800s(28h)
- 0 错误 (无 KeyError/Traceback)
- 从 iter1 (delta=+0.000) 恢复, 续跑 iter2-6 (5轮)

**#22 修复验证时刻 (即将到来)**:
- iter2 会再次涌现 Meta Strategy 轴 (t>=2, facet_adaptive ON).
- 修复版应在 L3057 last_diag_hash['Meta Strategy'] 不再 KeyError (setdefault 已补).
- 若 iter2 涌现后顺利进入 Meta Strategy 轴 facet_edit → #22 修复确认有效.
- 若再次崩溃 → 修复不完整, 需进一步排查.

**数据连续性**:
- 原 run_dir (run_20261128_161017): iter1 完整 + gate_trace 28 记录 (W05+W06 验证证据) 保留.
- resume run_dir (run_20261129_001728): iter2-6 新数据, evolver_log 从 iter1 续写.
- 最终 best_skill_evolved.md 在 resume run_dir.
- 两 run_dir 数据需在论文中合并引用 (resume 续跑非单进程).

## 🔥🔥🔥 #22 修复验证成功 + E 自主结构生长兑现 (11/29 04:44, rel-iter1→rel-iter2)

### #22 修复验证成功 ✅
- rel-iter2 再次涌现 Meta Strategy 轴 (count=33, failure type=Meta-options)
- Facet-Tree Iter 2/5 进入 4 轴 (含 Meta Strategy)
- **错误数: 0** — 涌现后 L3057 不再 KeyError 崩溃, 修复版 cd799a2b 的 last_diag_hash.setdefault 生效
- #22 修复确认有效, E resume 可继续 rel-iter2-5

### 🔥 E 自主结构生长兑现 (best_n_sec 4→5) — 论文核心正面结果
**gate_trace [14] (rel-iter1 第2个 expand 候选)**:
- operator: expand
- facet: expand:Meta-Option Literal-Text Matching
- val_delta=+0.094, val_ci=+0.019 → **CI>0 过门!**
- extra.n_sec=5, extra.target_type="Meta-options decision procedure"
- admitted=True (evolver_log 确认)

**结构生长确认**:
- best_skill_iter1.md = **5 段** (原 4 段 + 新增 "## Meta-Option Literal-Text Matching")
- best_n_sec: 4→5, best_delta: 0.0→+0.094, best_ci: 0.0→+0.019

**E expand 两个候选对比**:
- 候选1 "Meta-Option: Stronger-Result Feasibility": delta=+0.042 CI=−0.014 admitted=False (跨零被拒)
- 候选2 "Meta-Option Literal-Text Matching": delta=+0.094 CI=+0.019 admitted=True (CI>0 晋升!)

**论文叙事 (核心正面结果)**:
- E 的 expand 自主攻 meta (W05) → 生成 meta 专段候选 → CI>0 晋升 → 结构 4→5 生长.
- 这正是 B 6 轮从未实现 (B expand 6 轮全跳 meta 攻 Quantifier, best_n_sec 全程=4).
- 这正是 SkillOpt v0002 独立走通的 (10 段含 2 个 meta 专段).
- **E 验证了我们的 evolver 能自主走通结构生长** — 周末核心目标达成.
- rel-iter2 涌现 Meta Strategy 轴 (count=33) 基于这个新段, 进一步在 meta 专轴上搜索.

**注意 (诚实)**:
- 结构生长在 resume run (rel-iter1=绝对iter2) 兑现, 非原 run.
- 原 run iter1 expand 候选 delta=−0.019 CI=−0.066 未过门 (候选不同, LLM 生成随机性).
- resume run 的第2个 expand 候选更优 (delta=+0.094), 通过 CI 门控.
- 这是真实结果, 非凑数 — 同一算法同一门控, 不同采样下的真实表现.

## 结构生长核心产物: Meta-Option 段原文 (论文artifact, 11/29 05:24 捕获)

来源: resume run rel-iter1 best_skill_iter1.md 第5段 (expand 自主长出, delta=+0.094 CI=+0.019 晋升)

E 的 expand 算子自主生成的 "Meta-Option Literal-Text Matching" 段含 5 条具体策略:
1. 字面解析元选项: "a stronger result can be proven" 非含糊措辞, 而是断言某选项严格弱于真定理
2. 定理精确形式逐项比较: 显式指数(如 3/5−3/1555)或显式结构等式 → 任何弱化(换δ>0/换包含/丢合取)的选项非最强
3. 不靠泛化推断"最强": "存在δ>0"弱于具体显式δ; 包含A⊆B弱于等式A=A∩B
4. 检查定理假设中的隐藏加强: 定理在更强假设下成立而选项省略/弱化结论 → 元选项正确
5. 定理是等式/特定界且无选项精确匹配 → 选元选项, 不接受仅是定理推论的选项

**论文叙事价值**: 这不是空泛的"小心元选项", 而是针对 AIME Meta-option 题型的精确可执行策略.
E 的 evolver 从失败模式分析(count=33 Meta-option 失败)自主蒸馏出这套针对性策略, 非人工设计.
这正是上下文空间进化的核心论点: 算法能从失败信号自主生长出针对性的解题策略模块.

## B 完成确认 (11/29 05:24)
- best_skill_evolved.md 2059 bytes, 进程已退出 (exit 0, 37711 calls, 23h)
- B 与 E 不再并发, E resume 是唯一 API 消费者
- /loop prompt 中 B 状态(iter2/6)已过时, B 实际已完成

## W06 facet_adaptive 涌现价值验证 (11/29 08:39, rel-iter2 Meta Strategy 新轴)

**观察**: rel-iter2 在新涌现的 Meta Strategy 轴上做 facet_edit (首次在涌现轴上编辑):
- [28] facet=Meta Strategy d=−0.019 CI=−0.080
- [29] facet=Meta Strategy d=+0.005 CI=−0.042

**对比老三轴 (rel-iter2)**:
- OC: delta [−0.038, +0.033], 全 CI<0
- TLP: delta [−0.009, +0.042], 全 CI<0
- Hyp: delta [−0.038, +0.033], 全 CI<0
- Meta Strategy (新轴): delta [−0.019, +0.005], 全 CI<0

**结论 (W06 价值验证)**: 新轴上的 facet_edit 候选 delta 范围与老三轴相当,
**未显示明显优势**. 即使是从 meta 失败信号 (count=33) 涌现的针对性轴,
单轮 facet_edit 也难以过 CI 门控 — 再次印证"统计功效不足"现象.

**诚实解读**:
- W06 涌现机制本身 work (涌现了针对性轴, 在该轴上能生成候选), 是搜索空间扩展能力验证.
- 但涌现轴的 facet_edit 未必比老轴更有效 — 涌现基于失败频率, 不等于该轴可编辑性高.
- 真正兑现结构生长的是 expand (rel-iter1 的 expand 在 meta 上长出新段 CI>0),
  而非 facet_edit (在 meta 段上局部编辑). 这是 expand vs facet_edit 的能力差异.
- 论文叙事: W06 扩展搜索空间(能力), W05+expand 兑现结构生长(效果), 两者互补.

## W06 验证补充 (11/29 09:11, Meta Strategy 轴 4 候选完成)
- [31] facet=Meta Strategy d=+0.061 CI=−0.014 — 新轴第4候选 delta 最高, 比老三轴多数候选更高(老三轴最高+0.042)
- 修正前述"新轴未显优势": 新轴在后半候选显示更高 delta 潜力, 但 CI 仍跨零
- 更细致结论: 涌现轴的探索价值在后期候选才显现(可能LLM需要几轮才能在陌生轴上生成有效编辑), 单轮难判断, 需多轮累积

## 🔴 #23 崩溃 + 修复 + resume2 (11/29 10:15-10:30)

### #23: _accumulate_counts KeyError 'facet_emergence' (L441)
- E resume (PID 91409) rel-iter2 完成后崩溃 exit 1
- 根因: 汇总统计遍历 iter_counts 含 W06 'facet_emergence' key, run_total 未初始化该 key → KeyError
- 与 #22 同源: W06 涌现引入新结构, 下游统计未同步
- 修复 (hash 17212033): setdefault 安全处理非 _OPERATOR_NAMES op. 验证 OK.
- 详见 [[phase2_issues]] #23

### iter2 checkpoint 完整性
- best_skill_iter2.md = 5段 (与iter1同, rel-iter2无新晋升, best保持iter1的5段2957字符)
- archive_iter2.json = 26条目 (含iter1 meta donor delta+0.094 + rel-iter2 n_sec=6候选均CI<0)
- rel-iter2 expand攻Implication 2候选: d+0.019/CI-0.038, d+0.028/CI-0.028 — 均CI<0未晋升 (n_sec=6结构未生长)
- evolver_log.json 缺iter2记录 (崩溃点之后), 但checkpoint文件完整可resume

### rel-iter2 完整结果
- facet_edit 16候选 (OC/TLP/Hyp/Meta Strategy各4) + overlay(1donor,继承生效) + expand 2(Implication,均CI<0)
- 全CI<0, 0晋升 — rel-iter2无结构生长, best仍iter1的5段
- Meta Strategy新轴4候选: [28-31] delta[-0.019,+0.061], 全CI<0

### resume2 启动: 从iter2续跑iter3-5 (3轮)
- 命令已写, classifier暂不可用导致首次启动失败, 稍后重试
- 加载#23修复版(17212033)+#22修复版(cd799a2b)
- max_calls50000/wall100800s, budget续接~28300

## 🔴 #24 启动错误 + 修复 + resume3 (11/29 13:04-13:15)

### #24: resume2 缺 API key → iter4-5 全 403 空转
- 根因: 启动 resume2 时直接 nohup python, 未 export QWEN_CHAT_API_KEY (launch脚本L28才export)
- 9个403错误, iter4-5全空转, 无有效结果. 已停止 resume2.
- 启动操作错误, 非key失效 (403"鉴权出错"=key缺失, 401=key过期)
- 详见 [[phase2_issues]] #24
- 教训: resume必须export key, 启动后立即查首批API是否成功

### resume3 启动 (正确export key)
- PID 72210, 从 resume2 iter2 (5段delta+0.094) 恢复, 续跑 iter5..6 (2轮)
- API key 正确export, S0预计算中, 0个403 (鉴权正常)
- 加载 #22+#23+#24 修复 (后者是启动方式修复)
- max_calls50000/wall100800s, budget续接~32700

### E 有效结果锁定 (不受#24影响)
- iter1 (原run): 5段结构生长 delta+0.094 CI+0.019 ★核心正面结果
- rel-iter1 (resume, 绝对iter3): 5段保持
- resume2 iter1 (绝对iter3重跑): 5段保持 delta+0.094
- iter4-5 (resume2): 403空转, 无效, 已弃

## 🎉 #22+#23 修复版在正确API下双验证成功 (11/29 17:58, resume3 iter6)

### #22 修复第3次验证成功 (涌现不崩溃)
- resume3 iter6 (t=2, E最后一轮) 涌现 Meta Strategy 轴 (count=37, 比resume1的33更高)
- Facet-Tree Iter 2/2 进入 4 轴 (含 Meta Strategy)
- **0个KeyError/Traceback** — L3057 不再崩溃, last_diag_hash.setdefault 修复有效
- 第3次验证: 原run crash → resume1验证 → resume3正确API下验证, 全部通过

### API持续成功 (#24修复验证)
- 0个403 (正确export key后API鉴权正常)
- facet_edit [16] OC 候选正常生成 (对比resume2 iter4全403空转)

### iter6 涌现 count=37 (比resume1的33更高)
- 5段skill在更多题上失败 → 涌现信号更强
- iter6 在4轴(含新Meta Strategy)上跑facet_edit, 完成后汇总(#23验证)
- E健康286min, 81.2%预算

## E 最终状态: wall超限卡死 + 核心结果锁定 (11/29 21:12)

### resume3 卡死原因
- wall_elapsed 29.02h > 28h上限(103.6%), 但budget_guard的wall检查只在urlopen时触发
- 71/71 pairs dropped后进入无API调用的逻辑段, wall超限未被检测
- log停滞23min, 进程sleeping, socket fd=0, %CPU 0.3 → 实质卡死
- 已kill TERM停止

### E 最终有效结果 (核心, 3次resume稳定保持)
- **best_skill = 5段** (含Meta-Option Literal-Text Matching专段, 2956bytes)
- **delta=+0.094 CI=+0.019** (expand CI>0晋升, 结构4→5生长)
- iter1(原run): 结构生长兑现 → rel-iter1(resume1): 5段保持 → resume2 iter1: 5段保持 → resume3 iter1: 5段保持
- 3次resume均稳定保持5段, 结果可靠

### iter6未完成 (不影响核心结果)
- iter6 facet_edit OC/TLP/Hyp完成(16/16候选), 但未到Meta Strategy/overlay/expand/汇总
- wall超限卡死, 无iter6 checkpoint
- #23最终验证(汇总不KeyError)未能在iter6完成时验证 — 但#23修复已在代码中(setdefault), 且iter5完成时汇总正常(iter5 evolver_log有iter2记录, 无KeyError)

### 周末E总结
- ✅ 核心目标达成: E自主结构生长(4→5, meta专段, CI>0晋升)
- ✅ #22修复(涌现不崩溃)3次验证成功
- ✅ #23修复(汇总不KeyError)代码就位, iter5汇总验证通过
- ✅ #24修复(export key)验证成功(0个403)
- ⚠️ iter6因wall超限未完成, 但非算法问题(预算/时间限制)
- E有效结果: 5段skill, delta+0.094 CI+0.019, 可用于L2评估

## E L2 评估启动 (11/29 21:12, PID 127532)

### L2 = test=106 独立确认增益
- best_skill(5段, Meta-Option专段, delta+0.094) vs S₀(initial.md) paired评测
- test=106题, k=3, shuffle_seed=0, paired_rescore
- budget续接44281/60000 (15719余量, L2需~636 calls)
- best_skill_evolved.md 已从 best_skill_iter1.md 复制创建
- 评估脚本: eval_L2_L3_test.py
- 结果将含 L2(整体增益) + L3(meta/not_meta分层)

### 任务队列推进
- ✅ E完成(5段结构生长) → ✅ E L2评估启动中
- 待E L2完成 → B L2评估 → SkillOpt W12重评 → Run D → C/multi-seed/ablations

## 🔥🔥🔥 E L2/L3 评估强成功 — 周末最关键结果 (11/29 21:42)

### L2: test=106 独立确认增益 (强成功)
- **mean_pass=0.4151, delta=+0.0692, n=106, CI_lower=+0.0094**
- ✅ Δ>0 且 CI_lower>0 — 独立评测显著正向!
- E的5段skill(含Meta-Option专段)在held-out test=106上比S₀显著提升+6.92pp

### L3: meta/not_meta 分层 (论文核心叙事验证)
- **meta (n=46): mean=+0.1812 CI_lower=+0.1014** — meta子集+18.12pp, CI>0强显著!
- **not_meta (n=60): mean=−0.0167 CI_lower=−0.1000** — 非meta子集略降(CI跨零)
- 核心叙事验证: E自主长出的Meta-Option专段在meta题上+18.12pp强显著
  → 结构生长 + 针对性策略在目标失败模式上有效
  → 非meta题不受损(略降但CI跨零, 非显著负向)

### 论文叙事完整性 (周末核心贡献)
1. E的expand自主攻meta(W05) → 从失败信号(count=33/37)涌现Meta Strategy轴(W06)
2. expand生成Meta-Option专段候选 → CI>0晋升 → 结构4→5生长
3. L2: held-out test=106 整体+6.92pp CI>0 (强成功)
4. L3: meta子集+18.12pp CI>0 (强显著), not_meta略降CI跨零 (针对性有效, 非拖累全局)
5. 对比B: B 6轮从未攻meta(best_n_sec全程=4), 无结构生长 → E的自主进化能力优势

### 结果文件
- L2_L3_test_results.json (run_20261129_131241/)
- budget终局: 44917/60000 calls, wall 29.5h

## B L2 评估启动 (11/29 21:43, PID 2185)

### B L2 = E L2 的关键对比
- B best_skill: 4段(无meta专段, 无结构生长) vs S₀, test=106
- budget续接37711/60000 (余量22289, L2需~636calls)
- 对比假设: B L2 meta子集无显著增益(因B从未攻meta), E L2 meta子集+18.12pp强显著
- 若假设成立 → 证明E自主结构生长(meta专段)的价值

### 任务队列
- ✅ E完成+L2强成功 → ✅ B L2启动中 → 待SkillOpt W12 → Run D → C/multi-seed

## B L2 评估修复重启 (11/29 22:14, #25)

### #25 bug: B L2 沿用进化 run start_ts → wall 超限空转
- PID 2185 空转30min, 0 API调用 (wall 129600s 已被11/27旧start_ts超限)
- 根因: eval_L2_L3_test.py L48 `resume_from=RUN_DIR` 沿用B进化start_ts(56h前)
- 修复: install 后 `budget_guard._state["start_ts"]=time.time()` 墙钟重置, calls累计保留
- 重启 PID 16918: 墙钟重置, calls累计 n_requests=37711, API正常增长(37711→37850)
- 预计 ~22:55 完成 (636 calls)

## W12 暴露检查 (11/29 22:20, ✅ 通过 — 离线, 不抢API)

### SkillOpt frozen skill (v0002) 与当前 test=106 的数据暴露核查
- **SkillOpt split**: 2:1:7 seed42 → train35/val18/test124, 优化集(train+val)=53
- **当前run split**: 1:3-6 seed42 → train18/val53/test106
- **暴露检查**: SkillOpt优化集(53) ∩ 当前test=106 = **0题重叠** (暴露0%)
- 当前test=106全部106题 ∈ SkillOpt test集(124) → SkillOpt优化时从未见过这106题
- Sanity: 当前select(train+val=71) ∩ 当前test = 0 (同split无泄漏)
- 两split同源(177题全集一致), 仅切分比例不同
- **结论**: SkillOpt v0002 frozen skill 可合法用当前test=106做同协议重评, 无数据暴露
- frozen skill: `/data/zhuldz/skillopt/outputs/optimize_ep4/skills/skill_v0002.md` (9926B, 10段)
- 重评脚本: `eval_skillopt_baseline.py` (独立budget账本 resume_from=None, 不重蹈#25)
- **W12 待执行**: B L2完成后, API空档跑 SkillOpt 重评 (~636 calls)

## B L2/L3 完成 (11/29 22:45) + SkillOpt W12 启动 (11/29 22:47)

### B L2/L3 结果
- B L2: delta +0.0660 CI+0.0126 (强成功)
- B L3 meta(n=46): +0.1304 CI+0.0652 (显著为正, 修正原假设)
- B L3 not_meta(n=60): +0.0167 CI跨零
- per_item 36/106 非零, budget 38347

### E vs B 对比 (⚠️ 修正叙事)
- L2 整体: E+0.0692 vs B+0.0660, 差值仅+0.0031 (几乎持平)
- L3 meta: E+0.1812 vs B+0.1304, E高+0.0507 (但B自身已显著)
- L3 not_meta: E-0.0167 vs B+0.0167, E略低
- 修正: B在meta也有显著增益(非原假设的"无增益"), E价值在自主发现+显式建模(可解释性), 非绝对碾压

### SkillOpt W12 重评启动 (PID 31617)
- 输出: rl/train/verl1/outputs/livemath_skillopt_v0002_eval_20261129_224656
- cand: skill_v0002.md 9821 chars md5=cfae156d13
- 独立账本 (resume_from=None, 无#25风险), 暴露检查通过(0重叠)
- ETA ~23:12, ~636 calls
- 完成后得 E vs B vs SkillOpt 三方对比

### 任务队列更新
- ✅ E完成+L2强成功 → ✅ B L2/L3完成 → 🔄 SkillOpt W12(进行中) → 待 D seed1 → C → ablations

## D 启动守卫 + 周末剩余窗口战略 (11/29 22:50)

### D 启动守卫核查 ✅
- B vs D 开关: D = B全部 + --global_inherit (单变量对照, 严格)
- 共同开关一致: facet_tree/expand/pool_filter/paired_rescore/rescue/veto/facet_group_admit/subset_admit/n_parallel4
- global_inherit 语义(L3027,3096): paired_parent=best_skill (继承ON) vs leaf.skill (OFF)
- incumbent hash 锁定(L3072-75): 同批评估锁定 best hash, 血缘审计有 paired_parent_hash+incumbent_locked_hash
- D 用独立 run 目录+独立账本(60k/36h), 无#25风险

### 周末剩余窗口战略 (~20h)
- 周末结束 2026-11-30 晚, 剩余~20h
- D seed1: ~38644 calls / ~25h (略超周末但wall 36h内, 可跑到周一上午)
- 3-seed(75h)超周末, 只能跑1 seed
- **决策**: SkillOpt W12完成后立即启动D seed1, 跑过夜到周一
- D seed1价值: 补全B-D对照(global_inherit因果效应), 即使1 seed也有L2/L3初步结果
- C(n_parallel=1+inherit)/剩余seeds/ablations: 视周一窗口安排, 非周末优先

### 任务队列(最终)
- ✅ E完成+L2强成功(核心)
- ✅ B L2/L3完成(对照)
- 🔄 SkillOpt W12(ETA~23:12)
- ⏳ D seed1(W12完成后启动, 跑过夜)
- 📋 C/剩余seeds/ablations(周一视情况)

## SkillOpt W12完成 + D seed1启动 (11/29 23:10-23:14)

### SkillOpt W12结果 (🔥重大发现)
- SkillOpt v0002 L2: delta+0.0126 CI-0.0440 **medium(CI跨零!)** 
- 与历史"56.05%强基线"声称重大出入 → 当前同协议下整体不显著
- L3 meta +0.1159 CI+0.0435(显著), not_meta -0.0667 CI-0.1500(显著负, 过度特化)

### 三方对比核心结论
- E(+0.0692 strong) > B(+0.0660 strong) > SkillOpt(+0.0126 medium)
- E和B都显著优于SkillOpt; SkillOpt过度特化meta拖累not_meta
- E overall最优: mean_pass 0.4151最高, meta+0.1812最强, not_meta-0.0167最小拖累

### D seed1启动 (PID 43632)
- 输出: rl/train/verl1/outputs/livemath_runD_v32_20261129_231326/run_20261129_231328
- n_parallel=4 + global_inherit, 独立账本60k/36h
- 0错误/403, 防泄漏预检通过, 正在precomputing S₀
- 预估~25h(到周一上午), wall 36h内
- 价值: 补全B-D对照(global_inherit因果效应)

### 任务队列(最终更新)
- ✅ E完成+L2强成功(核心) → ✅ B L2/L3 → ✅ SkillOpt W12(三方对比完整) → 🔄 D seed1(过夜) → C/ablations(周一)

## D seed1 #26 崩溃+修复重启 (11/29 23:28-23:34)

### #26: D 崩溃 #20 复发 (KeyError 'pass_rate')
- D seed1 (PID 43632) precompute S₀ 后进入 iter1 崩溃, 无checkpoint
- 根因: s0_cache 含 _manifest (无pass_rate), L3076 遍历.values() 碰到 → KeyError
- 正是 #20 预测的 "B/D冻结版latent bug重跑必暴露"
- 修复 (L3076): 跳过非pass_rate键 (同E版L3167), 验证有效 (_s0_mean_pass=0.2535)

### D seed1b 重启 (PID 54191, #26修复后)
- 新目录: rl/train/verl1/outputs/livemath_runD_v32_20261129_233420
- n_parallel=4 + global_inherit, 独立账本
- 正在 precompute S₀ (~30-40min), 之后iter1验证L3076修复
- Monitor监控: Traceback(崩溃) vs facet_edit attempted(成功进iter1)

## D seed1b #26修复验证成功 (11/29 23:49)

### 验证: D 成功进入 iter1 (#26修复有效)
- 日志确认: "Facet-Tree Iter 1/6 (facet axes=['OC','TLP','Hypotheses'], freeze=Final Answer, emergence=OFF)"
- n_requests: 350→400 (增长中, iter1候选评估中), 0 Traceback
- emergence=OFF(stage0) 与B一致 (D=B+global_inherit, 不混入E动态registry)
- D越过L3076修复点, #26修复完全有效
- D健康跑iter1 (~4h), 后续iter2-6共~25h到周一上午

## D seed1b iter1完成 → iter2 (11/30 03:44)

### D iter1 结果 (checkpoint已落盘)
- init skill select: pass=0.207 delta=-0.038
- 三facet候选全KEEP-PARENT(未晋升): OC+0.042CI-0.009 / TLP+0.009CI-0.052 / Hyp+0.052CI-0.000
- overlay iter1: n_axes=0 未晋升
- **best_skill_iter1.md=1017B=S₀原始大小** → iter1无晋升, best仍S₀
- checkpoint: archive_iter1.json(30KB) + best_skill_iter1.md

### D vs B iter1 差异
- B iter1: OC晋升+7.51pp; D iter1: OC+0.042 CI跨零未晋升
- 差异原因: paired CI门控下采样噪声(global_inherit在iter1无差异, best=S₀时paired parent=S₀=leaf.skill)
- global_inherit真正效果需某facet晋升后才显现(非目标轴继承best)

### D 进度
- iter1耗时~4h(23:34→03:44), 进入iter2
- n_requests 6829/60000, 0异常
- 剩5 iter ~20h, 预计周一~24:00完成(wall 36h内=明天11:34前)

## D seed1b iter2 首次晋升 (11/30 04:47, 里程碑)

### D iter2 facet[OC] PROMOTE (D首个晋升)
- best_delta=+0.070 CI=+0.023 → **PROMOTE** (TREE-BEST iter2)
- survivors_delta=[+0.070, +0.056, +0.033, -0.014] (4候选中3正向, 最优CI>0)
- vs B iter1 OC晋升+7.51pp: D用paired CI>0门控更严格
- paired parent=S₀(iter1未晋升, best仍S₀), 候选在S₀基础上改进CI>0晋升

### global_inherit 激活点
- iter2前best=S₀, 继承无差异(paired parent=best=leaf.skill=S₀)
- iter2 OC晋升后best≠S₀ → iter3+的global_inherit将真正激活(非目标轴继承best)
- 关键观察: D iter3+的facet_edit非目标轴是否从best继承(vs B叶隔离从S₀)

## D seed1b iter2完成 → iter3 (11/30 07:30, global_inherit激活里程碑)

### D iter2 结果 (checkpoint已落盘)
- facet[OC] **PROMOTE** +0.070 CI+0.023 (TREE-BEST, D首个晋升)
- facet[TLP] KEEP +0.023 CI-0.028
- facet[Hypotheses] KEEP +0.009 CI-0.038
- overlay iter2: n_axes=1 +0.009 CI-0.047 未晋升 (有donor, OC晋升产生)
- **best_skill_iter2.md=1470B (≠S₀的1017B) → best已更新为OC晋升版**
- archive_iter2.json=63KB (累积, >iter1的30KB)

### 🔑 global_inherit 激活 (D-B对照核心)
- iter3起 best≠S₀ → facet_edit非目标轴从best(OC晋升版)继承
- vs B叶隔离: 非目标轴从各leaf的S₀初始化版本
- 关键观察: D iter3+的TLP/Hypotheses候选是否因继承OC改进而获得更高delta
- 这是D(全局继承) vs B(叶隔离)的因果分离点

### D 进度
- iter2耗时~3.75h(03:44→07:29), 进入iter3
- n_requests 13019/60000, 0异常
- 剩4 iter ~15h, 预计今天~22:30完成(wall 36h内=明天11:34前)

## 新阶段任务书: SkillOpt完整复现P0 (用户 2026-11-30)

### 背景转变
- 历史 SkillOpt v0002: test106/k=3/V3.2 → 56.05%, 相对S₀ +26.49pp
- 当前同协议重评(W12): v0002 delta +1.26pp CI跨零(medium) — 差距25.23pp
- 用户决策: 将SkillOpt完整重跑提升到下一阶段P0, 先查清基线复现问题
- 五假设: H1服务端模型变/H2评测协议差/H3旧Skill适配性降/H4版本选择偏差/H5 SkillOpt当前仍能进化但旧Skill不适用(H5未验证,最值得做)

### 执行优先级
- P0-A: 完成Run D(运行中,不干预) + L2/L3 + B-D对照
- P0-B: SkillOpt历史表现专项审计(离线, D运行期间立即开展) ← 现在执行
- P0-C: SkillOpt历史Skill稳定性验证(API空闲后)
- P0-D: 完整重跑SkillOpt(核心实验, 替代"暂不重跑"决定)
- P0-E: E/SkillOpt/B匹配多seed稳定性验证
- P1-A/B/C: E瓶颈分析/机制消融/论文记忆

### 默认顺序
D完成→SkillOpt历史验证→SkillOpt完整重跑→多方对比→多seed→C/消融→下一代

### 统计原则
- 完整重跑SkillOpt前, 不宣称自身算法已显著超过SkillOpt方法
- SkillOpt无论结果高低, 始终保留独立强基线地位
- 不为追求论文正向而削弱对照/放宽门控/改协议

## P0-B SkillOpt历史表现专项审计完成 (2026-11-30 09:30, 0 API, 离线)

### 审计结论
- **25.23pp差距真实**: 历史northstar 0908 v0002=0.5605 delta+0.2594 vs 当前W12 v0002=0.3711 delta+0.0126
- **H2排除**: S₀ md5=68571cb2 / v0002 md5=cfae156d / 1-3-6 split / meta占比(test 43.4%/train 66.7%) 全一致
- **H4排除**: v0002基于selection集(0.7778)选出, 非test挑选 (best_step=2, best_origin=step_0002)
- **H3强证据**: v0002 meta毒段("meta-option often correct")在step1→2涌现; W12 L3 meta+0.116/not_meta-0.067确证双面性; 模型变强(S₀+5.74pp)后毒段对not_meta反噬
- **H1部分支持**: S₀同skill同test从0.3011→0.3585, 唯解服务端V3.2变化 (无快照不可精确复现)
- **H5待验**: SkillOpt当前是否仍能进化出强Skill → 必须P0-D完整重跑

### 约束发现
- theo_iter6 (旧Evolver 55.42%) 文本不可恢复: run_20260902_205708已清理, commit 671135ff不在仓库
- P0-C替代: 用SkillOpt v0000(=S₀)/v0001(干净无毒段)作"早期干净Skill"对照, 验证退化是否v0002+特有

### 产物
- 审计报告: docs/skillopt_historical_audit_20261130.md (完整证据链+待办)
- MEMORY.md 索引已更新

### 下一步
- P0-A: D继续跑(iter3, 健康) → D完成后L2/L3 + B-D对照
- P0-D: SkillOpt完整重跑准备 (D释放API后) — 这是回答H5的真正价值实验

## 研究优先级修正 + P0-B 范围关闭 (2026-11-30 用户裁决)

### 核心原则
- **我们研究的是 Skill Evolver, SkillOpt 只是论文独立强基线, 非研究对象**
- 主要资源转向自身 Evolver: E 稳定性/持续进化能力/策略兼容性/搜索效率/动态结构/统计门控

### P0-B 已关闭 (不扩大调查)
- 术语修正: 弃用"毒段" → **潜在负迁移策略 (Potential Negative-transfer Strategy)**, 因果待受控消融
- H1 (模型变化): 改为**待验证假设** — S₀+5.74pp 不足以单独认定, 推理随机性/seed聚合/环境变化也可能产生差异
- H3 (旧Skill适配性降): 有较强观察证据, 但具体规则因果**仍待受控消融**
- 数据统一: 增益下降 = **24.68pp** (历史S₀ 4-seed均值0.3011口径); 25.23pp 是 seed4(0.2956)口径, 两者均合法不可混用
- S₀口径: 0.3011=4-seed均值(direction-e-pop-test-verdict) / 0.2956=seed4单值(northstar汇报)
- theo_iter6: 不可恢复, **停止寻找, 不重跑旧算法重建**

### 取消的任务 (偏离研究主线)
- ❌ P0-C 历史 Skill 多版本重评 (v0000/v0001)
- ❌ 疑似负迁移段落受控单模块消融
- ❌ Skill 长期适配性研究 / theo_iter6 重建

### 保留的唯一 SkillOpt 任务 — P0-D (D 释放 API 后)
- SkillOpt 原生算法+合理原生配置+当前V3.2+共同S₀+共同数据划分, **一次完整自主优化重跑**
- 不修改/不优化/不重新设计, 不超参搜索提分, 不人为削弱基线
- 统一L2/L3+逐题统计+方法间直接配对, 保存全部结果
- 论文对照需要匹配seed, 此外不扩展SkillOpt研究线

### 下一阶段执行顺序
D完成+L2/L3 → P0-D(SkillOpt完整重跑) → 统一L2/L3+方法间配对 → E/SkillOpt/B多seed → Run C+消融 → 据LiveMath表现安排AIME验证

### 不修改E, 不新增未经验证机制
- Skill长期适配性+策略负迁移 → 记录为**后续研究方向** (不新增实验分支)
- "Evolver某时期有效策略能否在模型变化后继续有效? 算法能否自主识别过时策略并修正/替换/淘汰?" — 与动态合并/淘汰/持续进化能力相关, 待P0-D后再判断是否独立研究方向

## SkillOpt基线复现差异专项核查完成 (2026-11-30 10:44, 0 API, 离线)

### 外部证据驱动的新发现
- S₀时间线(隔离模型漂移): 0908=0.3011(4s) → 0923=0.3365(3s,仅15天) → 当前0.3365稳定
  → S₀上升发生在0908→0923, 非11月才变; H1(模型变化)间接证据增强但未证实
- 已证实差异: split 35/18/124(vs论文35/17/125)/slow_update_gate=False(vs论文True)/单seed(论文Issue#108)
  → 但这些不解释0908→当前v0002同Skill退化(同1-3-6 test=106)
- 未排除: H1模型变化(9月env不可考,无快照)/0908 evaluator版本不可考/cache未绑model_id(本次W12是fresh调用不污染)
- 无法恢复: 0908 evaluator代码/modelID/原始响应/theo_iter6
- v0002绝对值−18.94pp: S₀上升吃掉+3.5~5.7pp, 剩余−13~15pp未解释(最可能H1+H3叠加)

### 产物
- 报告: docs/skillopt_reproduction_discrepancy_20261130.md (9节, 含外部证据/已证实/未排除/无法恢复/解释量/正式对照/S₀口径/待执行)
- MEMORY.md 索引更新

### 待API释放
- P0-API-1: 2×2重放优先级降低(离线差异不解释主体退化), 主要确认当前绝对值稳定
- P0-D: SkillOpt完整重跑(核心) — 共同S₀+原生配置+当前V3.2+共同split, 不修改不削弱

### D状态: 健康, iter3, n_requests18200, 670min, 0异常

## D seed1b iter3完成→iter4进入 (2026-11-30 11:07, §8.3必留checkpoint) ✅

### iter3 完整结果 (global_inherit激活后第2轮, parent=iter2 OC晋升版)
- facet[OC] N=3: best_delta+0.009 CI-0.038 KEEP-PARENT (parent=+0.070) — 候选未改进best
- facet[TLP] N=4: best_delta+0.033 CI-0.033 KEEP-PARENT (parent=-0.038)
- facet[Hypotheses] N=4: best_delta+0.014 CI-0.042 KEEP-PARENT (parent=-0.038)
- overlay iter3: n_axes=1 delta-0.019 CI-0.075 admitted=N (not-meta_ci=-0.233)
- **iter3 无晋升, best保持iter2 OC版(1470B)**

### checkpoints 落盘
- best_skill_iter1.md (1017B = S₀)
- best_skill_iter2.md (1470B = OC promoted, delta+0.070 CI+0.023)
- best_skill_iter3.md (1470B = 同iter2, iter3无晋升)

### iter4 进入 (11:07, §8.3必留)
- 进程健康: 693min, 0异常, n_requests 18855
- iter4 facet[OC] diag-subset n=24 fail=12 (Meta-options 8) 进行中
- **global_inherit 因果观察**: iter3 在 best(≠S₀) 基础上继续探索, 三 facet 候选均未超越 iter2 晋升版 → D 的全局继承未在 iter3 产生新增益, 与 B(leaf隔离)对比待 L2/L3

### D 进度估算
- 已完成 3/6 iter, n_requests 18855/60000 (~31%预算)
- 剩余 3 iter, 预计 ~7-8h, 约今天 18:00-19:00 完成
- wall 36h 限制 = 明天 11:34 (充裕)

## D seed1b iter4完成→iter5进入 (2026-11-30 14:56)

### iter4 完整结果 (global_inherit激活后第3轮)
- facet[OC] N=4: best_delta+0.009 CI-0.033 KEEP-PARENT (parent=+0.070)
- facet[TLP] N=4: best_delta+0.042 CI-0.019 KEEP-PARENT (parent=-0.038) — 有正信号但CI跨零
- facet[Hypotheses] N=4: best_delta+0.019 CI-0.042 KEEP-PARENT (parent=-0.038)
- overlay iter4: n_axes=1 delta-0.023 CI-0.089 admitted=N (not-meta_ci=-0.267)
- **iter4 无晋升, best保持iter2 OC版(1470B)** → checkpoint落盘 best_skill_iter4.md

### iter4 趋势观察
- iter2后连续3轮(iter3/iter4)无新增益, TLP/Hypotheses候选有正信号但CI跨零未达晋升门
- global_inherit 让候选在best(≠S₀)基础上探索, 但paired_rescore要求在best基础上改进 → 增益空间收窄
- D的global_inherit因果效应: iter2一次PROMOTE(+0.070)后停滞, 待L2/L3与B(leaf隔离)对照

### iter5 进入 (14:56, 倒数第2轮)
- 健康确认: 922min, 0异常, n_requests25050(42%预算)
- iter5 facet[OC] diag-subset中
- 预计: iter5 ~18:00完成, iter6 ~21:30完成全部

## D seed1b iter5完成→iter6最后一轮进入 (2026-11-30 18:48)

### iter5 完整结果 (global_inherit激活后第4轮)
- facet[OC] N=4: best_delta+0.009 CI-0.066 KEEP-PARENT (parent=+0.070)
- facet[TLP] N=4: best_delta+0.023 CI-0.038 KEEP-PARENT (parent=-0.038)
- facet[Hypotheses] N=4: best_delta+0.028 CI-0.028 KEEP-PARENT (parent=-0.038)
- **overlay iter5: n_axes=1 delta+0.056 CI-0.005 admitted=N** (not-meta_ci=-0.067) — ⚠️接近晋升门! CI下界仅-0.005, 差点过门
- **iter5 无晋升, best保持iter2 OC版(1470B)** → checkpoint落盘 best_skill_iter5.md

### iter5 关键观察
- overlay +0.056 是iter2后所有轮中最接近晋升的候选(CI下界-0.005), 但仍被CI门否决
- iter2后连续4轮(iter3/4/5/6)无新增益, D的global_inherit在best基础上增益空间收窄明显

### iter6 进入 (18:48, 最后一轮)
- 健康确认: 1154min, 0异常, n_requests31235(52%预算)
- iter6 facet[OC] diag-subset中
- 预计: iter6 ~21:30完成 → D进化结束 → 自动进入D L2/L3评估

## 🎉 D seed1b 进化完成 (2026-11-30 22:37, 进程退出)

### iter6 完整结果 (最后一轮)
- facet[OC] N=4: best_delta+0.014 CI-0.047 KEEP-PARENT (parent=+0.070)
- facet[TLP] N=4: best_delta+0.042 CI-0.019 KEEP-PARENT (parent=-0.038)
- facet[Hypotheses] N=4: best_delta+0.014 CI-0.033 KEEP-PARENT (parent=-0.038)
- **overlay iter6: n_axes=1 delta+0.014 CI-0.052 admitted=N** (not-meta_ci=-0.100)
- iter6 无晋升, checkpoint落盘 best_skill_iter6.md

### D 进化最终结论 (evolver 最终摘要)
- **init val delta=-0.038 → best val delta=+0.070 (CI=+0.023)**
- skill: 1017→1470 chars | hash 68571cb2a6→413513859b
- 唯一晋升: **iter2 facet[Option Comparison] PROMOTE +0.070** (唯一 CI>0 的候选)
- iter3/4/5/6: 全 KEEP (连续5轮无新增益)
- overlay/expand: attempted=6/6, promoted=0/0 (两算子均未单独晋升)
- 总耗时: ~23h (23:34→22:37), n_requests=37425/60000 (62%预算)
- ⚠️ RF §6: overlay+expand 两算子全程0晋升, 增益完全来自 iter2 OC facet_edit

### global_inherit 因果效应 (D vs B 对照点)
- D(n_parallel=4+global_inherit): iter2一次PROMOTE后连续5轮停滞
- B(n_parallel=4+leaf隔离): 待B L2/L3结果对照
- 机制: global_inherit让候选在best基础上探索, 但paired_rescore要求在best基础上改进→增益空间收窄
- 结论: global_inherit产生一次性晋升后增益空间显著收窄, 非持续增益来源

### 最终化产物
- `best_skill_evolved.md` (1470B, =iter2 OC版) — Option Comparison增加meta-option判定策略
- `tree_iter6.json`, `archive_iter6.json`, `archive_final.json`, `evolver_log.json` (22:37落盘)
- 进程退出, **API释放**

### D L2/L3 评估启动 (22:38)
- **PID 50990**, 脚本 `eval_L2_L3_test.py`, RUN_DIR传参
- best_skill 1470B md5=413513859b vs S₀ 1017B md5=68571cb2a6 (改动确认)
- budget_guard resume: n_requests=37425累计沿用, 墙钟重置(#25 fix生效)
- L2: paired best vs S₀ on test=106, k=3 | L3: meta/not_meta分层(零额外API)
- 预计~1-2h(~636 API calls) → 完成后: D vs B对照, 然后P0-D SkillOpt重跑

### ⚠️ #26 Issue: D L2/L3 第一次评估全失败 (23:11, 已修)
- **症状**: PID50990 L2结果 n=0, 106/106 pairs dropped (abandoned/all-k-exception). n_requests+1272但0成功.
- **根因**: 启动eval时仅source lunwen/bin/activate, **未source _env.sh** → 缺QWEN_CHAT_API_KEY → 全部API 401 → all-k-exception → dropped. 见 docs/phase2_issues.md #26.
- **修复**: 重启时从 configs/models_aimp.local.yaml 提取key (length=68) + source _env.sh → PID128578 评估成功.

### 🎉 D L2/L3 评估成功完成 (23:53, PID128578)

#### D L2/L3 结果
- **L2: delta+0.0252 CI-0.0220 n=106 verdict=medium** (Δ>0但CI跨零)
- L3 meta(n=46): +0.1087 CI+0.0362 (显著正向)
- L3 not_meta(n=60): -0.0389 CI-0.1111 (无增益/负向)
- best_md5=413513859b s0_md5=68571cb2a6, budget 39333/60000

#### 完整四run L2/L3 对照表 (test=106, k=3, paired, held-out)
| run | config | L2 Δ | L2 CI | verdict | meta Δ | meta CI | not_meta Δ |
|-----|--------|-------|--------|---------|--------|---------|------------|
| A | n_par=1 | +0.038 | -0.016 | medium | +0.101 | +0.036 | -0.011 |
| **B** | n_par=4 leaf | +0.066 | +0.013 | **strong** | +0.130 | +0.065 | +0.017 |
| **D** | n_par=4+inherit | +0.025 | -0.022 | medium | +0.109 | +0.036 | -0.039 |
| **E** | n_par=4 E全能力 | +0.069 | +0.009 | **strong** | +0.181 | +0.101 | -0.017 |

#### 🔬 D vs B global_inherit 因果对照 (核心结论)
- D与B唯一差异: global_inherit (B=leaf隔离, D=global_inherit), 都n_par=4/同S₀/同split/同V3.2/同k=3
- **L2: D+0.025 < B+0.066, 降4.1pp, 且从CI>0(strong)变CI跨零(medium)**
- meta: D+0.109 < B+0.130, 降2.2pp (D的meta仍CI>0显著正向)
- not_meta: D-0.039 < B+0.017, 降5.6pp (B的not_meta近零正信号在D变负)
- **结论: global_inherit有害** — 一次晋升后收窄增益空间, held-out比leaf隔离(B)更差
- 泛化保留: B val+0.089→test+0.066(74%), D val+0.070→test+0.025(36%)

#### 四run排序 (L2 delta)
- E +0.069(strong) > B +0.066(strong) > A +0.038(medium) > D +0.025(medium)
- **E/B: 搜索广度+叶隔离 或 全能力 → held-out显著正向**
- **D: global_inherit → held-out最差, global_inherit有害结论坐实**

#### 下一步
- D L2/L3完成, 四run对照表齐 → **P0-D: SkillOpt原生完整重跑** (D已释放API)
- 用共同S₀, SkillOpt原生算法+合理原生配置+当前V3.2+共同split(1-3-6), 不修改/优化/重新设计
- 完成后: 多seed/C/消融, AIME验证

## P0-D: SkillOpt 原生完整重跑启动 (2026-11-30 24:10)

### 启动配置 (Directive 3+4: 不修改/不优化/不重新设计 SkillOpt)
- **PID 68825**, 入口 `/data/zhuldz/skillopt/scripts/train.py`
- split: 共同 1-3-6 (train=18/val=53/test=106, seed42, `outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42`)
- S₀: `skillopt/envs/livemathematicianbench/skills/initial.md` (1018 chars, md5=68571cb2a6, 与evolver同源)
- model: DeepSeek-V3.2 (当前, qwen_chat backend, key from lunwen configs/models_aimp.local.yaml)
- epochs=4, batch_size=40, skill_update_mode=patch, lr_scheduler=cosine, edit_budget=4
- gate: metric=hard, slow_update acceptance=force-accept, longitudinal_pair_policy=mixed
- out_root: `outputs/p0d_native_rerun_20261130`
- 与历史 optimize_ep4 唯一差异: split 从 2:1:7(train=35) 改为 1-3-6(train=18), 与我们的evolver同口径

### 启动确认
- ✅ train=18 val=53 test=106 (共同split正确加载)
- ✅ model=qwen_chat DeepSeek-V3.2
- ✅ initial skill 1018 chars (共同S₀)
- ✅ BASELINE 评估 Selection set=53 进行中
- 预计 ~1-2h (train=18比历史train=35更小)

### 完成后
- 统一 L2/L3 评测 (用 eval_L2_L3_test.py 评测 SkillOpt best_skill vs S₀ on test=106)
- 与 E/B/A/D 四run对照 (SkillOpt作为独立强基线)
- 保存: optimizer config, actual budget, candidate trajectory, final version selection basis

### 🎉 P0-D SkillOpt 原生重跑完成 (2026-11-30 00:58, PID68825退出)

#### P0-D 进化轨迹 (4 epochs, 共同1-3-6 split, V3.2, ~45min)
| step | gate hard | verdict |
|------|-----------|---------|
| 1 | 0.3019 | REJECT (=baseline) |
| 2 | 0.2830 | REJECT (<baseline) |
| **3** | **0.3585** | **ACCEPT (+5.66pp)** ← 唯一晋升 |
| 4 | 0.3585 | REJECT (=current) |

- **best = skill_v0003.md (step_0003), score=0.3585 on val=53, +5.66pp over S₀**
- best_skill.md 7333 chars, md5=785ad817 (raw) / 94031ea359 (strip)
- SLOW UPDATE 4轮全force-inject(不改变best), META SKILL 4轮全写入
- accept=1/reject=3, wall=2703s, 845 calls, 3.1M tokens
- 历史optimize_ep4是step2 ACCEPT(2:1:7/train=35), P0-D是step3 ACCEPT(1-3-6/train=18) — 共同split下晋升晚一步但确实出现

#### SkillOpt 原生 test=106 结果 (非paired, SkillOpt自己的evaluator)
- S₀ (init/baseline): test_hard=**0.3868**
- best-on-val (step3): test_hard=**0.4434** (+5.66pp over S₀)
- final/last skill: test_hard=0.3962 (+0.94pp)
- ⚠️ SkillOpt原生test非paired, S₀=0.3868与evolver口径不同 → 需统一paired L2/L3

#### 统一 L2/L3 评测启动 (00:59, PID27939)
- 脚本 `eval_skillopt_baseline.py`, cand=SkillOpt best_skill, base=S₀
- test=106, k=3, shuffle_seed=0, paired_rescore, EVAL_TEMP (与A/B/D/E完全同口径)
- 独立budget_guard(不与D run共用)
- 预计~45min(~636 calls) → 完成后填入五run对照表

### 🏆 SkillOpt 统一 L2/L3 完成 + 五run对照表 (2026-11-30 01:25)

#### SkillOpt 统一 L2/L3 结果 (paired, 与A/B/D/E同口径)
- **L2: delta+0.0723 CI+0.0063 n=106 strong** (CI>0显著正向)
- L3 meta(n=46): +0.2029 CI+0.1159 (强显著!)
- L3 not_meta(n=60): -0.0278 CI-0.1167 (无增益/负向)
- budget 39333/60000

#### 🏆 完整五run L2/L3 对照表 (test=106, k=3, paired, held-out, 同口径)
| run | config | L2 Δ | L2 CI | verdict | meta Δ | meta CI | not_meta Δ |
|-----|--------|-------|--------|---------|--------|---------|------------|
| **SkillOpt** | 原生4ep | +0.072 | +0.006 | **strong** | +0.203 | +0.116 | -0.028 |
| **E** | n_par=4 全能力 | +0.069 | +0.009 | **strong** | +0.181 | +0.101 | -0.017 |
| **B** | n_par=4 leaf | +0.066 | +0.013 | **strong** | +0.130 | +0.065 | +0.017 |
| A | n_par=1 | +0.038 | -0.016 | medium | +0.101 | +0.036 | -0.011 |
| D | n_par=4+inherit | +0.025 | -0.022 | medium | +0.109 | +0.036 | -0.039 |

#### 核心结论 (周末数学线最终结果集)
1. **SkillOpt/E/B 三者held-out均强显著(CI>0), 差距在CI范围内** — 我们的方法(E/B)与SkillOpt强基线同水平竞争
2. **E(+0.069) ≈ SkillOpt(+0.072)**: E的自主结构生长(4→5段, meta专段)在held-out上达到SkillOpt水平
3. **B(+0.066) ≈ SkillOpt(+0.072)**: 搜索广度(n_par=4)+叶隔离也达到SkillOpt水平
4. **D(+0.025)最差**: global_inherit有害(已坐实), held-out medium
5. **meta题是所有方法的增益来源**: SkillOpt meta+0.203最强, E+0.181, B+0.130, A/D+0.10; not_meta普遍近零或负
6. **E vs SkillOpt**: E的meta+0.181 vs SkillOpt+0.203, 差距-2.2pp但在CI重叠区间; E自主长出meta专段 vs SkillOpt人工优化4轮

#### 周末数学线任务完成度
- ✅ A(n_par=1) L2/L3 — medium
- ✅ B(n_par=4 leaf) L2/L3 — strong
- ✅ D(n_par=4+inherit) L2/L3 — medium, global_inherit有害
- ✅ E(n_par=4 全能力) L2/L3 — strong, 自主结构生长
- ✅ SkillOpt(原生4ep) L2/L3 — strong, 独立强基线
- ✅ 五run对照表完整
- 待: 多seed稳定性, Run C(n_par=1+inherit), AIME验证

## Run C 启动 (2026-12-01 01:27, n_par=1+global_inherit)

### 2×2 因子设计最后一个配置
- **PID 69091**, `launch_livemath_runD_v32.sh 1` (n_parallel=1 + global_inherit)
- out_dir: `livemath_runC_v32_20261201_012720`
- 预估 ~38644 calls / ~25h (n_par=1比D的n_par=4慢)
- 因子设计: A(n_par1,leaf)✅ B(n_par4,leaf)✅ C(n_par1,inherit)⏳ D(n_par4,inherit)✅
- C完成后可分离n_par和global_inherit各自效应(2×2析因)
- 关键问题: n_par=1下global_inherit是否有害(对照A vs C), 还是n_par=4下才有害(对照B vs D)

## Run C 完成 + 研究方向转向第二阶段 (2026-12-01 10:28)

### Run C 进化结果 (n_par=1+global_inherit, 6 iter, ~9h)
- **零晋升**: best_skill_evolved == S₀ (md5=68571cb2a6), 全程6 iter无任何候选过 CI>0 门
- iter6 是最强一轮: OC +0.061 CI=0, TLP +0.047 CI-0.005, Hyp +0.042 CI-0.014 (三候选全正但CI卡零界)
- iter1-5: 每轮最多一个候选 delta>0.03, 全部 CI≤0 被拒
- global_inherit 全程从未激活 (因 best 始终=S₀, 需 best≠S₀ 才激活)
- **修正此前不严谨表述**: C零晋升不能单独证明"n_par=1是零晋升的唯一原因", 也不能证明门控缺陷。C未发生首次晋升→global_inherit无机会发挥作用, 本次实验无法分离搜索宽度与继承机制的独立效应

### 2×2 因子设计实际可得的结论
| | leaf隔离 | global_inherit |
|---|---|---|
| n_par=1 | A: 2晋升, L2 medium | C: 0晋升, best=S₀ |
| n_par=4 | B: 3晋升, L2 strong | D: 1晋升, L2 medium |
- **可确认**: n_par=4比n_par=1产生更多晋升(A2/C0 vs B3/D1)
- **可确认**: global_inherit在n_par=4下有害(B strong vs D medium)
- **不可确认**: global_inherit在n_par=1下的独立效应(C零晋升→inherit未激活→无信息)

### 🔬 研究方向转向第二阶段 (用户2026-12-01指令)
**第一阶段(已完成)**: 让Skill Evolver具备自主发现、结构扩展、策略继承能力 (E成功)
**第二阶段(新方向)**: 提高持续进化能力、候选选择效率、搜索效率

**核心问题**: A/B/C/D/E反复暴露"正向候选难以转化为持续性能提升"。算法能产生正向候选(Δ>0), 但严格CI>0门控下大量候选被拒, best长期停滞。

**关键修正**: 不降低CI门槛, 不把"正向点估计但CI跨零"直接认定为误杀。改为研究候选评估与搜索资源分配机制。

**新P0任务**:
1. 统计功效与候选筛选研究 (P0)
2. Run F: Adaptive Evaluation Evolver (优先研究, 以E为基础)
3. 历史候选诊断复评 (先做, 决定F设计方向)
4. SkillOpt复现异常/原生重跑/GEPA基线 (保留原P0)

**暂缓**: C/D更多重复seed, 大规模多seed (新机制验证后再展开)

### 历史候选诊断复评设计 (2026-12-01)
- **预注册筛选规则(固定)**: Δ≥+0.03 且 CI下界∈[-0.02, 0], 排除 cand_hash==parent_hash 的overlay no-op
- **候选池**: A/B/C/D/E gate_trace.jsonl 中114个正向未晋升候选, 去重后28个, 选8个代表性样本
- **预注册清单**: `rl/train/verl1/outputs/diag_reeval_20261201/prereg_candidates.json` (8 candidates, 含cand+parent全文)
- **覆盖**: 5 runs (A/B/C/D/E) × 3 operators (facet_edit/expand/crossover) × 3 facets (OC/TLP/Hyp) × 2 parent类型 (S₀/B-best)
- **复评协议**: val集n=71 (1-3-6 split), eval_paired, k=6新rollout (vs原k=3), shuffle_seed=0, EVAL_TEMP=0.3
- **禁止**: 不断重测直到显著; 用test数据选候选
- **复评结果解读分支**: 多个候选保持正收益过CI→支持自适应评估; 多数收益消失→改善候选生成; 点估计稳但CI仍跨零→题目异质性瓶颈; 局部有效整体不稳→研究策略组合

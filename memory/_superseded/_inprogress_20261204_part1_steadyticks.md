# (归档) _inprogress 夜间巡检 #1~#12 (2026-12-06 20:xx ~ 2026-12-07 01:xx, Evolver 启动前稳态段)
# 自 memory/_inprogress_20261204.md 拆分于 2026-12-07 09:22, 内容原样保留。

---
name: inprogress-20261206
description: Weekend experiment status — E-enhanced LiveMath run from cabf910, 6 iter full mode
metadata:
  type: project
---

## LiveMath Run E — 2026-12-06 启动

### 启动参数

- **Commit**: cabf910 (B11 repair, 36/36 acceptance)
- **S₀**: initial.md, hash `9af736315893408170b31b30afa2906c`, 1018 bytes
- **代码树**: /tmp/livemath-b11-experiment (独立 worktree, detached)
- **运行目录**: /data/zhuldz/lunwen/outputs/livemath_runE_v32_20261206_181514
- **启动时间**: 2026-12-06 18:15 CST

### 配置

- Iters: 6, max_calls: 60000, wall: 129600s
- eval_k=3, train_n=18, n_parallel=4, expand_candidates=2
- paired_rescore, pool_filter, global_inherit, dynamic_registry, facet_adaptive, merge_prune
- 模型: DeepSeek-V3.2 (aimpapi.midea.com)

### 基线

- init_skill pass=0.263, delta=+0.019, CI=-0.033 (vs S₀ snapshot)
- PAIRED_RESCORE ON, best_val_delta 重置为 0.0

### 当前状态 (启动 ~15min)

- Iter 1/6, facet[Option Comparison] 诊断: 24题中16失败, 主要是 Meta-options
- API: ~650/60000 calls

### 最小启动检查

- [x] C-L、C-G 比较对象正确（batch context 锁定 incumbent 和 G）
- [x] 两路竞争独立（leaf 失败不阻断 global）
- [x] _op_commit 验证 actual_reference_hash == locked_global_hash
- [x] eval_on/eval_paired 排除 n_error>0 的 transport error qid
- [x] MIN_COVERAGE=1.0 要求
- [x] s0_cache manifest 校验（不匹配则现场重算）
- [x] prune 使用 best_skill 而非 _round_g["skill"]

**Why:** 实验正在运行，关键代码路径已确认正确
**How to apply:** 继续监控实验，并行推进剩余修复

## 2026-12-06 18:45 夜间全链编排就绪 (用户授权 "坚持跑一晚上")
- **目的**: 夜间无人值守推进 GLM 全链 (S₀→Val→SkillOpt→失败池→net_gate Evolver) + 监控 Pro net_gate 至完成冻结。
- **编排脚本**: `scripts/overnight_orchestrate.sh` (幂等, 每 tick 探测产物, 仅缺失时启动下一阶段)。
  阶段 marker: `_skillopt_launched` / `_evolver_launched` 防重复启动; val/evolver 用产物文件判完成。
  串行约束: GLM 各阶段串行 (共享网关); Pro 独立长跑不受影响。
- **★GLM SkillOpt thinking-off 修复 (关键, 0 API)**: `xmodel_skillopt_launch.py` 原仅走 stream patch,
  **未装 thinking-off** → GLM SkillOpt 会重蹈 #182 content-starvation (与 S₀ 口径不一致, 不公平)。
  修复: L2c 在 stream patch 之后装 `glm_thinking_off_patch.install(qb_mod, enable_thinking=False)` (仅 glm-5.2)。
  skillopt 流式函数 `body=dict(payload)` 忠实转发 → 注入的 chat_template_kwargs 进到出站 body。
  **mock 端到端**: stream→thinking_off 后出站 `stream=True & chat_template_kwargs={enable_thinking:False}` → PASS。
- **新建** `configs/appsplus/default_glm.yaml` (镜像 default_pro.yaml): Train785/Val99/20步/eval_test=false,
  model=glm-5.2, temp 0, max 16384; thinking-off 由 launcher 注入非 config 字段。
- **预算**: GLM SkillOpt proposal APPROVED cap 3800 (之前批准未跑); GLM Evolver APPROVED cap 3500。
- 当前: GLM train 128/785 (PID 18311, rpm 12); Pro net_gate PID 93890 alive [5/70]。
- 下一步: 自调度循环 (~25-30min/tick) 驱动编排, 每阶段转写本文件 + MEMORY。

## 2026-12-06 夜间巡检 #1 (~20:00) — pgrep 自匹配 bug 修复 (关键)
- **状态快照**: GLM train 594/785 (PID 18311, rpm 12); Pro net_gate PID 93890 alive [13/70]; driver PID 36837 alive。
- **★pgrep 自匹配假阳性 (关键 bug, 已修)**:
  - 症状: 巡检时 orchestrate 一次性报 `val_run=Y skillopt_run=Y evo=Y`,
    但实际唯一在跑的是 GLM train。原因: `pgrep -f "<pattern>"` 会匹配到调用它的
    bash/grep 命令行本身 (命令行里含 pattern 文本) → 假阳性。
  - 后果(若不修): 编排误判 val/skillopt/evolver 已在跑 → train 完成后 **跳过启动后续阶段 → 流水线停滞**。
  - 修复: 锚定 `python[0-9.]* [^ ]*<pattern>`, 仅匹配 argv[0] 为 python 的真进程。
    - `overnight_orchestrate.sh` L21 `running()` 已修, **实测** 现正确读 `train_run=Y val_run=N skillopt_run=N evo=N`。
    - `_overnight_driver.sh` L12/L14 同样锚定, `bash -n` 通过, 实测 glm_any=1 (仅 train)。
- **外部实验 (勿碰)**: `/tmp/livemath-b11-experiment/` 的 `skill_evolver_math_e.py` (deepseek-v3.2)
  正在跑, 写 `outputs/livemath_runE_v32_*`; 与我的 GLM/Pro 共享网关, 占用 rpm 影响吞吐。
  **不触碰/不干预**, 仅记录 (本快照时未检出, 可能已结束)。
- 下一步: 继续定时巡检; train 完成 → val394 自动启动。

## 2026-12-06 19:51 夜间巡检 #2 — GLM 阶段转换: Train785 ✅ → Val394 运行中
- **★里程碑: GLM S₀ Train785 完成 (785/785)**, agent_ok=785, **infra=0**, hard_pass=459/785=**0.5847**
  (thinking-off + 16384 + 流式新基线; 合法可用基线, 0 题污染)。
- **阶段自动转换生效**: driver 19:44:53 检测 train 完成 → 自动启动 Val394 (PID 69277, rpm 12, thinking-off)。
  验证 pgrep 修复有效: 不再误判, `train_run=N val_run=Y` 准确 → val 正确启动。
  Val 进度: 80/394 (val_s0_cache.json 完成 390+ 才写盘)。
- Pro net_gate PID 93890 alive, [19/70] (推进中)。
- 下一步: val394 完成 → 编排自动启 SkillOpt (thinking-off, cap 3800) → 失败池 → net_gate Evolver。

## 2026-12-06 20:22 夜间巡检 #3 — 阶段转换: Val394 ✅ → SkillOpt 启动
- **GLM S₀ Val394 完成**: rows=394, agent_ok=394 (**infra=0**), **hard_pass=227/394=0.5761**。
  (注意: 此 0.5761 为全 394 题口径; 选定集 sel_env_num=99 的基线分由 SkillOpt 内部另算。)
- **SkillOpt 自动启动** (PID 78483, marker `_skillopt_launched` 已建, 20:21)。
  **补丁顺序确认正确**: launch log = `[stream-patch]` → `[stream] enabled` → `[thinking-off] installed` →
  `[budget] cap=3800`。即 #182 修复生效, GLM SkillOpt 与 S₀ 同口径 (thinking-off+16384+流式)。
- out_root: `outputs/skillopt_appsplus_glm-5.2_20261206_202150`; 进度: 已进入 BASELINE selection 评测 (99 items), 正常推进。
- Pro net_gate PID 93890 alive, [20/70]。
- 下一步: SkillOpt 20 步 → 失败池 → net_gate Evolver。

## 2026-12-06 20:51 夜间巡检 #4 — 无转换 (稳态运行)
- GLM SkillOpt PID 78483 运行中: 处于训练步编辑流水 (analyst→aggregate→SELECT→UPDATE skill 2371→4929→EVALUATE 99)。
  budget 397/cap3800。驱动正常。
- Pro net_gate PID 93890 [24/70]。
- 无阶段转换, 无报错。

## 2026-12-06 21:21 夜间巡检 #5 — 无转换 (SkillOpt 健康推进)
- GLM SkillOpt PID 78483: **STEP 5/20** 进行中。best selection hard: step1 base 0.4343 → step3 0.4444 (accept) → step4 0.4646 (accept)。
  budget 742/cap3800。每步 ~700s (rollout 124 / reflect 43 / aggregate 142 / evaluate 400)。
- Pro net_gate PID 93890 [25/70]。
- 无阶段转换, 无报错。

## 2026-12-06 21:26 夜间巡检 #6 — 外部 LiveMath Run E (deepseek-v3.2) 确认存活
- **★ LiveMath Run E PID 99070 确认运行中**: 已跑 3h10min, API 5150/60000 (8.6%).
  Iter 1/6, 处于 facet 评估阶段。facet[Option Comparison] 4 候选 vs L 完成 (best delta=+0.038, CI=-0.038 → KEEP-PARENT)。
  日志因 stdout 缓冲到文件慢, 但 budget_ledger 正常递增确认进程活跃。
- 1 轮 debug test 完成 (PID bde4s22mj), 确认 main()→_run_facet_tree 完整路径无 crash。
  Debug 结果: iter 1 3 分支全 KEEP-PARENT, overlay 未通过, best = init_skill (未变)。
- Pro net_gate PID 93890 [25/70]; GLM SkillOpt PID 78483 STEP 5/20。
- 预算: LiveMath E 60k; GLM SkillOpt 3800 (已用 742); GLM Evolver 3500 提预留。

## 2026-12-06 21:33 夜间巡检 #7 — LiveMath Run E v1 静默停止，v2 重新启动
- **⚠️ v1 PID 99070 于 ~21:24 静默退出** (无 OOM, 无 BudgetExceeded, 无 Python traceback)。
  最后 gate_trace: facet[Theorem-Level Precision] cand#1 evaluated (21:13 UTC). 日志仅 18 行。
  API 5150/60000, wall_elapsed 11302s. s0_cache manifest 不匹配导致现场重算 S₀ 消耗 ~213 calls.
  根因未明 (可能 API 连接中断导致的静默退出), 但非资源耗尽或 OOM。
- **★ v2 重新启动** (PID 107281, 21:32 CST): 复用 v1 的 s0_cache (manifest 校验通过, 省 213 calls).
  新运行目录: `outputs/livemath_runE_v32_20261206_213244`. 基线: pass=0.221 delta=-0.023 CI=-0.070.
  tee 输出保证实时日志 + 完整 stderr 捕获.
  监控脚本在后台 (bjsr8i3ia, 每 2min 巡检进程存活+预算递增).
- **E 版 Cat 9a 同步修复完成** (b11-fix-v1 tree): select_section_donors 按 evidence-ref 分组排序;
  _ArchiveNode 支持 evidence 参数。commit 待推送。
- Pro net_gate PID 93890 [~25/70]; GLM SkillOpt PID 78483 STEP 5/20 推进中。
- 下一步: 持续监控 v2, 等进入 Iter 2 或首轮晋升。

## 2026-12-07 07:07 CST 早间巡检 #9 — Iter 1 完整晋升轨迹分析
- **★ Iter 1 已完整结束，进入 Iter 2**:
  运行 11h36min, API 18750/60000 (31.2%). 详细分析见 `outputs/.../iter1_analysis.md`.

### Iter 1 G 演进链 (3 次全局晋升)
```
G₀ = 68571cb2a6 (S₀, init_skill)
  ↓ OC TREE-BEST — cand#2 全局赢家 (vsG=+0.085, CI=+0.028)
G₁ = 987b015dfc (保留了 OC 的规则改进)
  ↓ TP TREE-BEST — cand#3 全局赢家 (vsG=+0.070, CI=+0.009)  
G₂ = 89c7e17765 (叠加了 TP 的规则)
  ↓ HY TREE-BEST — cand#4 全局赢家 (vsG=+0.061, CI=+0.005)
G₃ = d60bba73bf (叠加了 HY 的规则)
```

### 关键发现
1. **叶竞争 vs 全局竞争分离**: 同一 batch 内 L 赢家 ≠ G 赢家可能不同。OC: 叶赢家 458623bc4e 但全局赢家 987b015dfc。全局晋升优先级高于叶更新。
2. **跨轴规则继承确认正确**: Iter 2 OC candidates 的 parent = d60bba73bf (G₃), inherit_active=True.
   global_inherit 从 best_node 继承了所有已晋升轴 (OC+TP+HY) 的段.
3. **pool_filter 正常工作**: HY 2 候选被质量关 (Δ<-0.02) 拒绝入 archive.
4. **facet_emergence**: Iter 2 新 facet "Meta Strategy" 从最高频失败类型涌现, 从 best_node 继承.
5. **overlay/expand**: Iter 1 overlay 未通过 (CI=-0.103); 2 expand 候选评估但未晋升.
6. **crossover/strengthen**: 未触发 (gen<2 / strengthen_per_type off).

### 预算
- 已用: 18750/60000 (31.2%)
- L2 终局预留: 800 (test=106 paired, 含重试余量)
- 搜索剩余: 40450, 5 轮 × ~8k/轮 → ✅ 充足

### 下一步重点追踪
- Iter 2 的 Meta Strategy 新分支表现
- TP 日志中 "vsL" 标签是否表示实际数据混淆
- 每轮结束后的 best_skill_evolved.md 快照
- crossover 在 gen≥2 时是否触发

## 2026-12-07 02:48 CST 夜间巡检 #8 — v2 仍在运行 (关键纠正)
- **★ v2 PID 107326 仍在运行!** 已跑 5h06min, API 8400/60000.
  之前的"进程停止"判断是误报: bash wrapper PID 107281 退出, 但 python 子进程 107326 存活。
  v2 确认 Iter 1 已有 2 个 facet 晋升 (Option Comparison +0.085 CI+0.028, Theorem-Level Precision +0.070 CI+0.009).
- **对实验树添加了 crash 保护**: _run_facet_tree 调用处现有 catch-all Exception → 写 CRASH.log 文件。
  此改动不影响正运行的 v2 (旧进程), 仅在下次 v3 启动时生效.
- Pro net_gate 应接近完成; GLM SkillOpt 应持续推进。下次巡检确认。

## 2026-12-06 21:52 夜间巡检 #6 — 无转换 (稳态)
- GLM SkillOpt PID 78483: **STEP 7/20**。best selection hard 保持 0.4646 (step5/6 reject)。budget 1100/cap3800。
- Pro net_gate PID 93890 [29/70]。
- 无阶段转换, 无报错。

## 2026-12-06 22:21 夜间巡检 #7 — 无转换 (稳态)
- GLM SkillOpt PID 78483: **STEP 9/20**。best selection hard: step7 reject → step8 **accept new best 0.4848**。budget 1423/cap3800。
- Pro net_gate PID 93890 [35/70] (提速中)。
- 无阶段转换, 无报错。

## 2026-12-06 22:51 夜间巡检 #8 — 无转换 (稳态, SkillOpt 过半)
- GLM SkillOpt PID 78483: **STEP 11/20**。best selection hard: step9 **accept 0.4949** → step10 reject 保持。budget 1720/cap3800 (45%)。
- Pro net_gate PID 93890 [42/70]。
- 无阶段转换, 无报错。

## 2026-12-06 23:21 夜间巡检 #9 — 无转换 (稳态, SkillOpt 末段)
- GLM SkillOpt PID 78483: **STEP 14/20**。best 保持 0.4949 (step11-13 均 reject)。budget 2042/cap3800 (54%)。
- Pro net_gate PID 93890 [46/70]。
- 无阶段转换, 无报错。

## 2026-12-06 23:52 夜间巡检 #10 — 无转换 (稳态, SkillOpt 末段)
- GLM SkillOpt PID 78483: **STEP 16/20**。best selection hard: step15 **accept 0.5354** (↑ from 0.4949)。budget 2368/cap3800 (62%)。
- Pro net_gate PID 93890 [52/70]。
- 无阶段转换, 无报错。(注: 前一次 tick 因 classifier 超时短暂失败, 已重试成功)

## 2026-12-07 00:21 夜间巡检 #11 — 无转换 (稳态, SkillOpt 临近完成)
- GLM SkillOpt PID 78483: **STEP 18/20**。best 保持 0.5354 (step16-17 reject)。budget 2666/cap3800 (70%)。
- Pro net_gate PID 93890 [54/70]。
- 无阶段转换, 无报错。剩 2 步即完成 → 编排将转失败池+Evolver。

## 2026-12-07 00:51 夜间巡检 #12 — 无转换 (稳态, SkillOpt 最后一步)
- GLM SkillOpt PID 78483 alive: **STEP 19/20**。best 保持 0.5354 (step16-18 reject)。budget 2932/cap3800 (77%)。
- Pro net_gate PID 93890 [60/70]。
- 无阶段转换, 无报错。剩 1 步 (step 20) → 完成后写 summary.json → 编排转失败池+Evolver。


---
name: pro-skillopt-complete-20261224
description: Pro SkillOpt完成——test 0.2453→0.5377(+0.2925), 5accept/7reject, 27.8h; Pro Evolver 2c启动失败
metadata:
  type: project
---

# Pro SkillOpt 完成 + Pro Evolver 启动失败 (2026-12-24)

## Pro SkillOpt 最终结果

- **S₀ baseline test_hard**: 0.2453
- **Best-on-val (step 10) test_hard**: 0.4906 (Δ+0.2453)
- **Final/last skill test_hard**: 0.5377 (Δ+0.2925)
- **优化轨迹**: baseline 0.189 → 0.245 → 0.264 → 0.302 → 0.359 → 0.472 (val best)
  - STEP 1,2,4,9,10 ACCEPT (5次); STEP 3,5,6,7,8,11,12 REJECT (7次)
- **资源**: 12 steps, wall=99907s (~27.8h), 30.6M tokens, 1283 calls
- **best_skill.md**: `outputs/flash_thinking_study_20261216/pro_3arm/skillopt_best_skill.md` (8282 bytes, hash=8279c)
- **run目录**: `outputs/flash_thinking_study_20261216/pro_3arm/skillopt_run/run_20261222_235207/`

## Pro vs Flash SkillOpt 对比

| 指标 | Flash | Pro |
|------|-------|-----|
| S₀ test | 0.349 | 0.245 |
| SkillOpt test | 0.557 | 0.538 (final) / 0.491 (best-on-val) |
| Δ | +0.208 | +0.293 (final) / +0.245 (best-on-val) |
| val best | 0.509 | 0.472 |
| steps | 12 (5 accept) | 12 (5 accept) |
| wall | 19.2h | 27.8h |

Pro 的 S₀ baseline 更低 (0.245 vs 0.349), 但 SkillOpt 提升更大 (+0.293 vs +0.208).

## Pro Evolver 2c 启动失败 (Bug)

- **症状**: 2c Pro Evolver 3 秒内"完成", run 目录为空
- **根因**: `launch_pro_evolver.sh` 传了 `--shuffle_seed 0`, run_f.py 不识别此参数 (由内部 line 180 注入). Flash 脚本有注释说明, Pro 脚本复制时遗漏.
- **次因**: S0_32768_select71_cache.json 不存在, Evolver 无 cache 可用
- **修复**: 已删除 `--shuffle_seed 0` 参数
- **影响**: Pro 三臂退化为两臂 (S₀ + SkillOpt), Evolver test eval 跳过
- **详见**: `docs/phase2_issues.md` 2026-12-24 条目

## 2d SkillOpt test106 eval 完成 (2026-12-24 09:27)

- **统一 eval mean_pass = 0.5283** (vs S₀ 0.2987, Δ+0.230)
- trunc = 23/106 (21.7%), wall=17490s (~4.9h)
- 注意: SkillOpt 内部 test 评估 final=0.5377, 统一 eval=0.5283 (略低, 采样差异)
- Evolver eval 因 evolver_final_skill.md 不存在被跳过

## Phase 2 Pro 最终总结

| 臂 | test mean_pass | vs S₀ | 截断率 | 状态 |
|----|---------------|-------|--------|------|
| S₀ (2a) | 0.2987 | — | 44.4% | ✅ |
| SkillOpt (2b+2d) | 0.5283 | +0.230 | 21.7% | ✅ |
| Evolver (2c) | — | — | — | ❌ 启动失败 |

Pro 三臂退化为两臂 (S₀ + SkillOpt). Pro Evolver 需手动补跑.

## 待决策

1. 是否手动重启 Pro Evolver (已修复脚本)? 需考虑 Pro API 并发 (2d eval 正在用 12 workers)
2. Pro Evolver 无 S0 cache, 需从 S₀ 开始, 耗时更长 (~20-30h)
3. 是否接受 Pro 两臂结果 (S₀ + SkillOpt), 不跑 Evolver?

关联 [[overnight-phase2-status-20261222]] [[flash-offline-audit-20261223]] [[skillopt-gain-audit-20261223]]

# LiveMathBench 周末实验 RUNBOOK (Agent-B)

> 本文件记录所有查看/恢复命令，供会话断开后接续使用。

## T₀ 与截止

- **T₀**: 2026-12-25 17:44:00
- **截止**: 2026-12-27 17:44:00 (48h)
- **W 目录**: `/data/zhuldz/lunwen/outputs/weekend_20261226/livemath/`

## 核心资产路径

| 用途 | 路径 |
|---|---|
| 编排器 | `scripts/flash_study/weekend_complement_orchestrator.py` |
| 完整性校验 | `scripts/flash_study/evolver_ar_integrity_check.py` |
| Stage D 评价 | `scripts/flash_study/evolver_ar_stageD_eval.py` |
| AR2 生成 | `scripts/flash_study/evolver_ar_generate_ar2.py` |
| Append 消融 | `scripts/flash_study/evolver_ar_append_ablation.py` |
| 离线统计 | `scripts/flash_study/weekend_offline_stats.py` |
| 最终报告 | `scripts/flash_study/weekend_final_report.py` |
| 统一评测 | `scripts/flash_study/unified_eval_3arm.py` |

## 关键数据

| 数据 | 路径 | 状态 |
|---|---|---|
| 父本技能 | `outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md` | SHA=37d2bfcc, 1823B |
| AR1 候选 | `outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR1.md` | SHA=2071eb06, 6953B |
| 父本 Val53 | `outputs/flash_thinking_study_20261216/evolve_v2/EvolverParent_val53_32768.jsonl` | 75/159 |
| AR1 Val53 | `outputs/flash_thinking_study_20261216/evolve_v2/AR1_val53_32768.jsonl` | 进行中 |
| Meta 标签 | `outputs/flash_thinking_study_20261216/meta_set_full177.json` | 85题 |

## 查看命令

```bash
# 实时状态
cat outputs/weekend_20261226/livemath/STATUS.md

# 事件日志
tail -30 outputs/weekend_20261226/livemath/events.jsonl

# 编排器日志
tail -30 outputs/weekend_20261226/livemath/orchestrator.log

# AR1 评测进度
grep -c . outputs/flash_thinking_study_20261216/evolve_v2/AR1_val53_32768.jsonl   # 应=53才完成
tail -3 outputs/flash_thinking_study_20261216/evolve_v2/AR1_val53_eval.log

# 当前进程
ps aux | grep -E "orchestrator|unified_eval|skill_evolver" | grep -v grep

# 论文表格
ls outputs/weekend_20261226/livemath/reports/
cat outputs/weekend_20261226/livemath/WEEKEND_REPORT.md
```

## 恢复命令

```bash
cd /data/zhuldz/lunwen && source lunwen/bin/activate

# 1. 如果编排器未运行, 重新启动
nohup python3 -I scripts/flash_study/weekend_complement_orchestrator.py \
  > outputs/weekend_20261226/livemath/orchestrator.log 2>&1 &

# 2. 如果 AR1 评测进程 (25819) 已结束但 jsonl < 53, 续跑 (--append)
python3 -I scripts/flash_study/unified_eval_3arm.py \
  --arm AR1 --skill outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR1.md \
  --budget 32768 --k 3 --split val --thinking on --route flash \
  --out outputs/flash_thinking_study_20261216/evolve_v2/AR1_val53_32768.jsonl \
  --samples-out outputs/flash_thinking_study_20261216/evolve_v2/AR1_val53_32768.jsonl.samples.jsonl \
  --trace-dir outputs/flash_thinking_study_20261216/evolve_v2/trace_AR1_val53 \
  --workers 12 --append

# 3. 手动跑完整性校验
python3 -I scripts/flash_study/evolver_ar_integrity_check.py \
  outputs/flash_thinking_study_20261216/evolve_v2/AR1_val53_32768.jsonl \
  outputs/flash_thinking_study_20261216/evolve_v2/EvolverParent_val53_32768.jsonl \
  outputs/flash_thinking_study_20261216/evolver_ar/candidate_AR1.md \
  outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_flash_stage1_evolver/blobs/a650639fd7.md

# 4. 手动跑离线统计
python3 -I scripts/flash_study/weekend_offline_stats.py

# 5. 手动跑最终报告
python3 -I scripts/flash_study/weekend_final_report.py
```

## 决策树 (任务书 §3.2)

```
AR1 Val53 完成 (53行 + 完整性校验通过)
├─ n_pass > 75 → 冻结 AR1 → Test106×3 → Append消融 → 离线统计 → 报告
└─ n_pass <= 75 → 生成 AR2 (从父本E, 复用Train18诊断)
    ├─ AR2 Val53 完成 + n_pass > 75 → 冻结 AR2 → Test106×3 → Append消融 → 统计 → 报告
    └─ AR2 Val53 <= 75 → 保留父本 → 离线统计 → 报告 (停止搜索)
```

## 晋升规则

- **严格点估计**: n_pass > 75 (整数总正确次数, /159)
- CI 记录但不作为门控 (已去除未授权的 ci_lower>0 门)
- 最低晋升点 = 76/159

## 已停用的旧进程

- **PID 14699** (run_evolver_ar_stageDE_chain.sh): 已停用, 由编排器统一接管
- **PID 25819** (AR1 Val53 unified_eval): 保留, 不中断
- **PID 91404** (Pro Evolver): 保留, 不中断

## 数据隔离红线

| 数据 | AR诊断 | AR修订 | Val评价 | Test终评 |
|---|---|---|---|---|
| Train18 题面/轨迹 | ✓ | ✓ | ✗ | ✗ |
| Val53 题面 | ✗ | ✗ | ✓ | ✗ |
| Test106 | ✗ | ✗ | ✗ | ✓ |
| SkillOpt/R 技能 | ✗ | ✗ | ✗ | ✗ |
| 人工规律 | ✗ | ✗ | ✗ | ✗ |

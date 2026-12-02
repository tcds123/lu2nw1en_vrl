#!/usr/bin/env bash
# Launch LiveMath Run E on V3.2 (原始完整设计恢复与补全, 2026-11-28).
# Run E = 论文完整方法候选 (spec §5.3): 恢复被削弱的进化能力 + 补全从未实现的自主能力.
#
# E 核心变更 (相对 B/D 冻结版, spec §4.1):
#   1. 解除 expand 无条件 meta-skip (I06): --legacy_meta_skip 不传 = 默认 off = expand 对所有
#      合法失败类型 (含 meta-option, LiveMath 98% 失败) 判覆盖并生成新模块候选.
#      质量由 paired/CI/veto/pool_filter 门控保障, 非硬编码类别预禁.
#   2. --dynamic_registry: 新模块晋升后进可继承全局结构, 跨轴编辑不回退 S₀ (I03 修复).
#   3. E 独立代码版本 skill_evolver_math_e.py (hash 见 memory), 不影响 B/D 冻结版 (I10).
#
# 保留的 B/D 新机制 (优势, 不回退): paired_rescore / CI / veto / pool_filter / subset_admit.
# E 保持 test-blind (只用 select=train+val=71 搜索, test=106 不参与) — 相对 SkillOpt 的方法论优势.
# E 默认从 S₀ 独立启动, 不把 B/D/smoke 最佳人工设为起点 (spec §8.4).
#
# 三边界 (与 B/D 一致): ① 预算硬停 60k/36h ② L2 test=106 不参与候选选择 ③ 成功标准不临时改.
# iter4 checkpoint 必留. per_item_delta 全算子落盘.
#
# Usage:
#   bash launch_livemath_runE_v32.sh smoke   # 1-2 轮 smoke (W10, 有限预算核实工程链路)
#   bash launch_livemath_runE_v32.sh full    # 6 轮完整 run (W11, 周末重点)
#
# Key 自动从 configs/models_aimp.local.yaml 提取 (deepseek-v3.2).
# ⚠️ 付费 API (用户授权: 计划内 API 使用, 不逐次请示).
set -euo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['deepseek-v3.2']['api_key'])")
source rl/train/verl1/skill_evolution/_env.sh
mkdir -p rl/train/verl1/outputs

MODE="${1:-full}"

OUT=rl/train/verl1/outputs/livemath_runE_v32_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
echo "out_dir: $OUT"
echo "log: ${OUT}.log"
echo "mode: $MODE"

# ── smoke 配置 (W10): 1 轮, 有限预算, 核实 discovery/expand/registry/overlay/eval 链路 ──
# 工程通过标准: 关键能力可达 + 候选有效 + 基准正确 + 日志完整 + 状态可恢复 + 无严重错误.
# 不以正增益为 full run 前提 (spec §8.4). smoke 保守: 只开 W04/W05 核心 (registry + meta-skip 解除).
if [ "$MODE" = "smoke" ]; then
  ITERS=1
  MAX_CALLS=8000
  WALL=18000
  EXPAND_CAND=2
  E_EXTRA_FLAGS=""  # smoke 保守: 不开 facet_adaptive/merge_prune (先验证核心链路)
  echo "SMOKE: 1 iter, 8k calls, 5h, expand_candidates=2 (核实调度+生成+评估链路; 核心 W04/W05)"
# ── full run 配置 (W11): 6 轮, 完整预算, 全 E 能力 ──
elif [ "$MODE" = "full" ]; then
  ITERS=6
  MAX_CALLS=60000
  WALL=129600
  EXPAND_CAND=2
  E_EXTRA_FLAGS="--facet_adaptive --merge_prune"  # full: 开 W06 涌现 + W07 合并淘汰
  echo "FULL: 6 iter, 60k calls, 36h, expand_candidates=2 + facet_adaptive + merge_prune (完整 E)"
else
  echo "Usage: $0 {smoke|full}"; exit 1
fi

# 记录 E 配置 + 代码 hash (可追溯)
python3 -c "
import hashlib, json
h=hashlib.sha256(open('rl/train/verl1/skill_evolution/skill_evolver_math_e.py','rb').read()).hexdigest()
cfg={'mode':'$MODE','code_hash':h,'iters':$ITERS,'max_calls':$MAX_CALLS,'wall':$WALL,
     'expand_candidates':$EXPAND_CAND,'legacy_meta_skip':False,'dynamic_registry':True,
     'global_inherit':True,'n_parallel':4,'paired_rescore':True,'pool_filter':True,
     'test_blind':True,'init_skill':'S0 (initial.md, 独立启动)'}
json.dump(cfg, open('$OUT/e_config.json','w'), indent=2)
print('E config saved. code_hash=',h[:16])
"

exec python -u rl/train/verl1/skill_evolution/skill_evolver_math_e.py \
  --init_skill /data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md \
  --iters $ITERS --K 4 --eval_k 3 --train_n 18 \
  --n_parallel 4 \
  --facet_tree --expand --expand_candidates $EXPAND_CAND \
  --global_inherit --dynamic_registry $E_EXTRA_FLAGS \
  --pool_filter \
  --paired_rescore \
  --rescue_on_reject --veto_upper_bound --veto_skip_n1 \
  --facet_group_admit --subset_admit \
  --max_calls $MAX_CALLS --wall_seconds $WALL \
  --out_dir "$OUT" \
  > "${OUT}.log" 2>&1

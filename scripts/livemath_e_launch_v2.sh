#!/usr/bin/env bash
# LiveMath Run E experiment v2 — 从 S₀ 启动，6 轮 full run。
# 重用已计算的 s0_cache，避免浪费 API。
set -euo pipefail

EXPERIMENT_TREE="/tmp/livemath-b11-experiment"
LUNWEN_ROOT="/data/zhuldz/lunwen"
DT=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
EXP_DIR="${LUNWEN_ROOT}/outputs/livemath_runE_v32_${DT}"
S0_CACHE="/tmp/livemath_s0_cache_reuse.json"

mkdir -p "$EXP_DIR"

echo "================================================"
echo "LiveMath Run E v2 — 6-iter full run"
echo "Commit: cabf910"
echo "Experiment tree: $EXPERIMENT_TREE"
echo "Run dir: $EXP_DIR"
echo "Start: $(TZ=Asia/Shanghai date '+%F %T %Z')"
echo "================================================"

cd "$LUNWEN_ROOT"

# 激活环境
source lunwen/bin/activate
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['deepseek-v3.2']['api_key'])")

# 设置 PYTHONPATH
export PYTHONPATH="$EXPERIMENT_TREE/rl/train/verl1/skill_evolution:$EXPERIMENT_TREE:/data/zhuldz/skillopt:${PYTHONPATH:-}"
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-deepseek/v1"
export QWEN_CHAT_MODEL="/model/DeepSeek-V3.2"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="4096"
export QWEN_CHAT_TEMPERATURE="0.0"
export QWEN_CHAT_ENABLE_THINKING="false"
export QWEN_CHAT_TIMEOUT_SECONDS="600"
export QWEN_CHAT_MAX_RPM="28"
export QWEN_CHAT_BURST="2"

# 保存 manifest
python3 -c "
import json, hashlib
h=hashlib.sha256(open('$EXPERIMENT_TREE/rl/train/verl1/skill_evolution/skill_evolver_math_e.py','rb').read()).hexdigest()
cfg={
    'experiment': 'E-enhanced-v2', 'commit': 'cabf910', 'code_hash': h,
    's0_cache_reused': '$S0_CACHE',
    'mode': 'full', 'iters': 6, 'max_calls': 60000, 'wall': 129600,
    'n_parallel': 4, 'eval_k': 3, 'expand_candidates': 2,
    'paired_rescore': True, 'pool_filter': True, 'global_inherit': True,
    'dynamic_registry': True, 'facet_adaptive': True, 'merge_prune': True,
    'model': 'DeepSeek-V3.2', 'timestamp': '$DT',
}
json.dump(cfg, open('$EXP_DIR/manifest.json','w'), indent=2)
print('Manifest saved')
"

# Run — 捕获所有输出
python -u "$EXPERIMENT_TREE/rl/train/verl1/skill_evolution/skill_evolver_math_e.py" \
  --init_skill /data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md \
  --s0_cache "$S0_CACHE" \
  --iters 6 --K 4 --eval_k 3 --train_n 18 \
  --n_parallel 4 \
  --facet_tree --expand --expand_candidates 2 \
  --global_inherit --dynamic_registry \
  --facet_adaptive --merge_prune \
  --pool_filter \
  --paired_rescore \
  --rescue_on_reject --veto_upper_bound --veto_skip_n1 \
  --facet_group_admit --subset_admit \
  --max_calls 60000 --wall_seconds 129600 \
  --out_dir "$EXP_DIR" \
  > >(tee "${EXP_DIR}/run.log") 2>&1

RC=$?
echo "Exit code: $RC"
echo "End: $(TZ=Asia/Shanghai date '+%F %T %Z')"

# 如果非正常退出，记录错误
if [ $RC -ne 0 ]; then
    echo "ABNORMAL EXIT: code=$RC" >> "${EXP_DIR}/run.log"
fi
exit 0
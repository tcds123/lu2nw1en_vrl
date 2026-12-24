#!/usr/bin/env bash
# Pro Evolver 优化 — 从 S₀ 独立进化, Thinking ON, facet_tree, deadline=0 (无弃题)
# 共享网关 + thinking:{type:enabled} + 流式 (同 Flash 部署, 用 flash_thinking_patch)
# 独立 Evolution Tree, 不移植 Flash skill.
# Usage: bash scripts/flash_study/launch_pro_evolver.sh
set -euo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true

LUNWEN=/data/zhuldz/lunwen
SE="$LUNWEN/rl/train/verl1/skill_evolution"
PRO_BASE=outputs/flash_thinking_study_20261216/pro_3arm
mkdir -p "$PRO_BASE/evolver_run"

MODEL="deepseek-v4-pro"
K=3
TRAIN_N=18
ITERS=2
N_PAR=2
MAX_TOKENS=32768
WORKERS=12
SPLIT="/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
ARM="pro_evolver"
TREE="$LUNWEN/outputs/xmodel/evolution_tree_${ARM}"
OUT="$PRO_BASE/evolver_run/run_$(date +%Y%m%d_%H%M%S)"
S0_CACHE="$PRO_BASE/S0_32768_select71_cache.json"

# 路由/环境
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_TEMPERATURE="0.3"
export QWEN_CHAT_ENABLE_THINKING="false"
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="$WORKERS"
export TF_CAPTURE_REASONING="1"
export TF_RUN_ONE_MAX_TOKENS="$MAX_TOKENS"
export TF_RUN_ONE_TIMEOUT="1800"
export PYTHONPATH="$LUNWEN/scripts:$SE:$SE/runf_lib:/data/zhuldz/skillopt:${PYTHONPATH:-}"
# ★ 关键: 禁用批级 deadline (修复 5400s 弃题偏差)
export EVAL_DEADLINE_S="0"

ARGS=(--fresh --v2-full --iters "$ITERS" --n_parallel "$N_PAR" --eval_k "$K" --train_n "$TRAIN_N"
      --split_dir "$SPLIT"
      --tree-root "$TREE" --out_dir "$OUT" --branch-id "$ARM")
# 注: --shuffle_seed 由 run_f.py 内部注入 (line 180); 此处不再传, 否则 parse_args 报 unrecognized
if [ -f "$S0_CACHE" ]; then ARGS+=(--s0_cache "$S0_CACHE"); fi

echo "[pro-evolver] model=$MODEL budget=$MAX_TOKENS k=$K train_n=$TRAIN_N iters=$ITERS deadline=0"
echo "[pro-evolver] tree=$TREE out=$OUT"
mkdir -p "$OUT"; cd "$SE"

python3 -u - <<PY 2>&1 | tee "$OUT/launch.log"
import sys
sys.path.insert(0, '$LUNWEN/scripts'); sys.path.insert(0, '$SE'); sys.path.insert(0, '$SE/runf_lib')
sys.path.insert(0, '/data/zhuldz/skillopt')
from skillopt.model import qwen_backend
# ★ Pro 共享网关回显 deepseek_v4, 与 Flash 同部署 → flash_thinking_patch 适用
import flash_thinking_patch
flash_thinking_patch.install(qwen_backend, enable_thinking=True)
# 确保预算上限
qwen_backend.TARGET_CONFIG.max_tokens = $MAX_TOKENS
sys.argv = ['run_f.py', *'${ARGS[*]}'.split()]
import run_f
run_f.main()
PY

# 提取最终 skill
FINAL=$(find "$OUT" -name "best_skill_iter*.md" 2>/dev/null | sort -V | tail -1)
[ -z "$FINAL" ] && FINAL=$(find "$OUT" -name "best_skill*.md" 2>/dev/null | head -1)
if [ -n "$FINAL" ] && [ -f "$FINAL" ]; then
  cp "$FINAL" "$PRO_BASE/evolver_final_skill.md"
  H=$(python3 -c "import hashlib;print(hashlib.sha256(open('$PRO_BASE/evolver_final_skill.md','rb').read()).hexdigest()[:10])")
  echo "[pro-evolver] final_skill → $PRO_BASE/evolver_final_skill.md (hash=$H)"
else
  echo "[pro-evolver] ⚠ 未找到 final skill, 检查 $OUT"
fi

#!/usr/bin/env bash
# Flash Thinking study — Stage1 short Evolver with full per-call trace (RQ1).
# 复用 xflash_evolve_launch.sh 的 env + flash_thinking_patch; 加 TRACE_DIR 全程落盘.
# 短轮 (iters=2, n_par=2, train_n=18, k=3) 控制 API 成本, 足以画像各阶段计算瓶颈.
# 真开关 = thinking:{type:enabled} + 流式 (flash_thinking_patch 注入); 路由 llm-openai-api.
# 用法: bash scripts/flash_study/launch_evolver_traced.sh
#   S0_CACHE=... 指定 S₀ cache (复用 s0_ledger 产物); DRY=1 仅校验不启动
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
SE="$LUNWEN/rl/train/verl1/skill_evolution"
MODEL="deepseek-v4-flash"
DRY="${DRY:-0}"
K="${K:-3}"
TRAIN_N="${TRAIN_N:-18}"
ITERS="${ITERS:-2}"
N_PAR="${N_PAR:-2}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
WORKERS="${WORKERS:-10}"
ARM="${ARM:-flash_stage1_evolver}"

cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="$MAX_TOKENS"
export QWEN_CHAT_TEMPERATURE="0.3"
export QWEN_CHAT_ENABLE_THINKING="false"    # 真开关由 patch 注入
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="$WORKERS"
export TF_CAPTURE_REASONING="1"
export TF_RUN_ONE_MAX_TOKENS="$MAX_TOKENS"
export TF_RUN_ONE_TIMEOUT="1800"
export PYTHONPATH="$LUNWEN/scripts:$SE:$SE/runf_lib:/data/zhuldz/skillopt:${PYTHONPATH:-}"

SPLIT="/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
TREE="$LUNWEN/outputs/flash_thinking_study_20261216/stage1_evolver/evolution_tree_${ARM}"
OUT="$LUNWEN/outputs/flash_thinking_study_20261216/stage1_evolver/${ARM}_$(date +%Y%m%d_%H%M%S)"
TRACE="$OUT/trace"
S0_CACHE="${S0_CACHE:-$LUNWEN/outputs/flash_thinking_study_20261216/s0/s0_cache_k${K}.json}"
export TRACE_DIR="$TRACE"
mkdir -p "$OUT" "$TRACE"

echo "=== Flash Thinking Stage1 Evolver (RQ1 compute profile, full trace) ==="
echo "  model=$MODEL max_tokens=$MAX_TOKENS k=$K train_n=$TRAIN_N iters=$ITERS n_par=$N_PAR"
echo "  tree=$TREE out=$OUT trace=$TRACE"
echo "  s0_cache=$S0_CACHE  DRY=$DRY"

if [ "$DRY" = "1" ]; then echo "DRY=1 — 不启动."; exit 0; fi

# S₀ cache 不存在则用 s0_ledger 先产 (保证 evolver/skillopt 起点一致)
if [ ! -f "$S0_CACHE" ]; then
  echo "  ⚠ S₀ cache 不存在, 先跑 s0_ledger (k=$K)..."
  python3 -u "$LUNWEN/scripts/flash_study/s0_ledger.py" \
    --k "$K" --max-tokens "$MAX_TOKENS" --workers "$WORKERS" \
    --out "$LUNWEN/outputs/flash_thinking_study_20261216/s0/s0_k${K}.jsonl" \
    --trace-dir "$LUNWEN/outputs/flash_thinking_study_20261216/s0/trace" \
    --cache "$S0_CACHE" \
    --samples-out "$LUNWEN/outputs/flash_thinking_study_20261216/s0/s0_k${K}.jsonl.samples.jsonl" 2>&1 | tee "$OUT/s0_pre.log"
fi

ARGS=(--fresh --v2-full --iters "$ITERS" --n_parallel "$N_PAR" --eval_k "$K" --train_n "$TRAIN_N"
      --split_dir "$SPLIT"
      --tree-root "$TREE" --out_dir "$OUT" --branch-id "xf_${ARM}")
# 注: --shuffle_seed 由 run_f.py 内部注入 (line 180); 此处不再传, 否则 parse_args 报 unrecognized
if [ -f "$S0_CACHE" ]; then ARGS+=(--s0_cache "$S0_CACHE"); fi
ARGS+=("$@")

cd "$SE"
python3 -u - <<PY 2>&1 | tee "$OUT/launch.log"
import sys, os
sys.path.insert(0, '$LUNWEN/scripts'); sys.path.insert(0, '$SE'); sys.path.insert(0, '$SE/runf_lib')
sys.path.insert(0, '/data/zhuldz/skillopt')
from skillopt.model import qwen_backend
import flash_thinking_patch
flash_thinking_patch.install(qwen_backend, enable_thinking=True)
qwen_backend.set_trace_dir('$TRACE')
sys.argv = ['run_f.py', *'${ARGS[*]}'.split()]
import run_f
run_f.main()
PY

echo "=== Stage1 profiler ==="
python3 -u "$LUNWEN/scripts/flash_study/stage_profiler.py" \
  --trace-dir "$TRACE" --out "$OUT/stage_profile.json" --group-prefix --min-n 1 2>&1 | tee -a "$OUT/launch.log"
echo "OUT=$OUT"

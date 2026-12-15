#!/usr/bin/env bash
# Three-arm Flash + Thinking (deepseek_v4, thinking:{type:enabled}, SSE) — Evolver arm launcher.
# 2026-12-14. Truth: docs/flash_thinking_verified_20261214.md
#   开思考字段 = top-level `thinking:{type:enabled}` (chat_template_kwargs/reasoning_effort 被忽略);
#   必须流式; 模型在定理题上推理数千~数万 tokens, 难则打满预算 (length)。
# 用法: DRY=0 bash scripts/xflash_evolve_launch.sh [extra run_f args...]
#   S0_CACHE=... 复用 Plateau 产出的 S₀ cache (缺省自动用 outputs/xmodel/xflash_s0_cache_k5.json)
# 每臂独立从原始 S₀ 出发, 独立 Evolution Tree。不碰 test106 (probe_ids=train18+val53 = select71)。
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
SE="$LUNWEN/rl/train/verl1/skill_evolution"
DRY="${DRY:-1}"
MODEL="deepseek-v4-flash"
K="${K:-5}"                 # eval 投票次数
TRAIN_N="${TRAIN_N:-18}"    # 1-3-6 train 全量
ITERS="${ITERS:-2}"
N_PAR="${N_PAR:-2}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
WORKERS="${WORKERS:-10}"
ARM="${ARM:-xflash_evolver}"
SPLIT="/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"

cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="$MAX_TOKENS"
export QWEN_CHAT_TEMPERATURE="0.3"          # EVAL_TEMP; run_one 评测若未 set_temp 则用此
export QWEN_CHAT_ENABLE_THINKING="false"    # chat_template_kwargs off (被忽略); 真开关由 patch 注入 thinking
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="$WORKERS"
export TF_CAPTURE_REASONING="1"
export TF_RUN_ONE_MAX_TOKENS="$MAX_TOKENS"
export TF_RUN_ONE_TIMEOUT="1800"
export PYTHONPATH="$LUNWEN/scripts:$SE:$SE/runf_lib:/data/zhuldz/skillopt:${PYTHONPATH:-}"

TREE="$LUNWEN/outputs/xmodel/evolution_tree_xflash_think_${ARM}"
OUT="$LUNWEN/outputs/xmodel/${ARM}_$(date +%Y%m%d_%H%M%S)"
S0_CACHE="${S0_CACHE:-$LUNWEN/outputs/xmodel/xflash_s0_cache_k${K}.json}"

ARGS=(--fresh --v2-full --iters "$ITERS" --n_parallel "$N_PAR" --eval_k "$K" --train_n "$TRAIN_N"
      --split_dir "$SPLIT" --shuffle_seed 0
      --tree-root "$TREE" --out_dir "$OUT" --branch-id "xf_${ARM}")
if [ -f "$S0_CACHE" ]; then ARGS+=(--s0_cache "$S0_CACHE"); echo "  s0_cache: $S0_CACHE"; else echo "  s0_cache: (缺省 → 现场重算 S₀)"; fi
ARGS+=("$@")

echo "=== Flash+Thinking Evolver arm ($ARM) ==="
echo "  model=$MODEL max_tokens=$MAX_TOKENS k=$K train_n=$TRAIN_N iters=$ITERS n_par=$N_PAR workers=$WORKERS"
echo "  tree=$TREE out=$OUT"
echo "  argv: run_f.py ${ARGS[*]}"
if [ "$DRY" = "1" ]; then echo "DRY=1 — 校验不启动."; exit 0; fi

mkdir -p "$OUT"; cd "$SE"
python3 -u - <<PY 2>&1 | tee "$OUT/launch.log"
import sys
sys.path.insert(0, '$LUNWEN/scripts'); sys.path.insert(0, '$SE'); sys.path.insert(0, '$SE/runf_lib')
sys.path.insert(0, '/data/zhuldz/skillopt')
from skillopt.model import qwen_backend
import flash_thinking_patch
flash_thinking_patch.install(qwen_backend, enable_thinking=True)   # thinking:{type:enabled} + SSE 聚合
sys.argv = ['run_f.py', *'${ARGS[*]}'.split()]
import run_f
run_f.main()
PY

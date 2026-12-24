#!/usr/bin/env bash
# Flash Thinking study — S₀ ledger launcher (Stage 0/2/4).
# 路由 (用户锁定): llm-openai-api 共享网关 + deepseek-v4-flash + thinking:{type:enabled} + 流式.
#   真开关由 flash_thinking_patch 注入 (chat_template_kwargs/reasoning_effort 被该部署忽略).
# 复用 xflash_evolve_launch.sh 的 env 口径, 保证与既有有效 S₀ (23.66%) 同部署可比较.
# 用法:
#   SMOKE=1 bash scripts/flash_study/launch_s0_ledger.sh        # 单题 1-API 冒烟 (验证台账)
#   K=5 MAX_TOKENS=32768 bash scripts/flash_study/launch_s0_ledger.sh   # select71 全量
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
MODEL="deepseek-v4-flash"
SMOKE="${SMOKE:-0}"
K="${K:-5}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
WORKERS="${WORKERS:-20}"
RUN_TAG="${RUN_TAG:-s0}"
BASE="$LUNWEN/outputs/flash_thinking_study_20261216/s0"
OUT="$BASE/s0_${RUN_TAG}_k${K}_mt${MAX_TOKENS}_$(date +%Y%m%d_%H%M%S)"
TRACE="$OUT/trace"

cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
# 密钥从 configs/models_aimp.local.yaml 读取 (不写入仓库)
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="$MAX_TOKENS"
export QWEN_CHAT_TEMPERATURE="0.3"          # EVAL_TEMP (tf_global_v2_math.EVAL_TEMP=0.3)
export QWEN_CHAT_ENABLE_THINKING="false"    # 真开关由 patch 注入; 此处 off 防双重注入
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="$WORKERS"
export TF_CAPTURE_REASONING="1"
export TF_RUN_ONE_MAX_TOKENS="$MAX_TOKENS"
export TF_RUN_ONE_TIMEOUT="1800"
export TRACE_DIR="$TRACE"
export PYTHONPATH="$LUNWEN/scripts:$LUNWEN/rl/train/verl1/skill_evolution/runf_lib:/data/zhuldz/skillopt:${PYTHONPATH:-}"

mkdir -p "$OUT" "$TRACE"
ITEMS_ARG=""
if [ "$SMOKE" = "1" ]; then
  ITEMS_ARG="--items 202601:45"   # 历史题, 冒烟验台账落盘
  K=1
fi

echo "=== Flash Thinking S₀ ledger (RUN_TAG=$RUN_TAG SMOKE=$SMOKE) ==="
echo "  model=$MODEL base_url=$QWEN_CHAT_BASE_URL max_tokens=$MAX_TOKENS k=$K"
echo "  out=$OUT  trace=$TRACE"
echo "  items=$ITEMS_ARG"
python3 -u "$LUNWEN/scripts/flash_study/s0_ledger.py" \
  --k "$K" --max-tokens "$MAX_TOKENS" --workers "$WORKERS" \
  --out "$OUT/s0.jsonl" --trace-dir "$TRACE" \
  --cache "$OUT/s0_cache_k${K}.json" --samples-out "$OUT/samples.jsonl" \
  $ITEMS_ARG 2>&1 | tee "$OUT/launch.log"

echo "=== profiler ==="
python3 -u "$LUNWEN/scripts/flash_study/stage_profiler.py" \
  --trace-dir "$TRACE" --out "$OUT/stage_profile.json" --group-prefix --min-n 1 2>&1 | tee -a "$OUT/launch.log"
echo "OUT=$OUT"

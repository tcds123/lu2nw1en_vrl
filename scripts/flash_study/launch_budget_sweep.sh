#!/usr/bin/env bash
# Flash Thinking study — Stage2 budget sweep (RQ2).
# 同题对照不同 max_tokens 下的性能/完成率/截断/实际消耗. 用 S₀ skill, select71, k=3.
# 复用 s0_ledger.py (逐样本台账) + stage_profiler + samples_profiler.
# 预算序列: 先 16K → 32K → 64K (据结果再向两端扩展 8192/131072).
# 用法: BUDGETS="16384 32768 65536" K=3 bash scripts/flash_study/launch_budget_sweep.sh
#   单预算: BUDGETS=16384 bash scripts/flash_study/launch_budget_sweep.sh
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
MODEL="deepseek-v4-flash"
K="${K:-3}"
WORKERS="${WORKERS:-20}"
BUDGETS="${BUDGETS:-16384 32768 65536}"
BASE="$LUNWEN/outputs/flash_thinking_study_20261216/budget_sweep"

cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_TEMPERATURE="0.3"
export QWEN_CHAT_ENABLE_THINKING="false"
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="$WORKERS"
export TF_CAPTURE_REASONING="1"
export TF_RUN_ONE_TIMEOUT="1800"
export PYTHONPATH="$LUNWEN/scripts:$LUNWEN/rl/train/verl1/skill_evolution/runf_lib:/data/zhuldz/skillopt:${PYTHONPATH:-}"

echo "=== Flash Thinking Stage2 budget sweep (RQ2) ==="
echo "  budgets=$BUDGETS  k=$K  workers=$WORKERS"

for MT in $BUDGETS; do
  OUT="$BASE/mt${MT}_k${K}_$(date +%Y%m%d_%H%M%S)"
  TRACE="$OUT/trace"
  export QWEN_CHAT_MAX_TOKENS="$MT"
  export TF_RUN_ONE_MAX_TOKENS="$MT"
  export TRACE_DIR="$TRACE"
  mkdir -p "$OUT" "$TRACE"
  echo ""
  echo "=== budget=$MT  out=$OUT ==="
  # 注意: budget sweep 不产 s0_cache (cache 需固定 max_tokens=32768 口径); 只出 jsonl+samples+trace
  python3 -u "$LUNWEN/scripts/flash_study/s0_ledger.py" \
    --k "$K" --max-tokens "$MT" --workers "$WORKERS" \
    --out "$OUT/s0.jsonl" --trace-dir "$TRACE" \
    --samples-out "$OUT/samples.jsonl" 2>&1 | tee "$OUT/launch.log"
  python3 -u "$LUNWEN/scripts/flash_study/samples_profiler.py" \
    --samples "$OUT/samples.jsonl" --out "$OUT/samples_profile.json" 2>&1 | tee -a "$OUT/launch.log"
  echo "  → $OUT/samples_profile.json"
done

echo ""
echo "=== budget sweep DONE. 汇总: ==="
echo "see $BASE/mt*_k${K}_*/samples_profile.json"

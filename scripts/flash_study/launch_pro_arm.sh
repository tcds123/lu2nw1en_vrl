#!/usr/bin/env bash
# Pro 三臂评估启动器 — test106 k=3 @32K Thinking ON (共享网关 + thinking:{type:enabled})
# 与 Flash 同路由 llm-openai-api, 同开关 thinking.type, 同 split, 独立 skill.
# Usage: bash scripts/flash_study/launch_pro_arm.sh --arm S0 --skill <path> --budget 32768 --out <path> --trace-dir <path>
set -euo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true

ARM=""; SKILL=""; BUDGET=32768; OUT=""; TRACE_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --arm) ARM="$2"; shift 2;;
    --skill) SKILL="$2"; shift 2;;
    --budget) BUDGET="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --trace-dir) TRACE_DIR="$2"; shift 2;;
    *) shift;;
  esac
done
[ -z "$ARM" ] || [ -z "$SKILL" ] || [ -z "$OUT" ] && { echo "用法: --arm --skill --budget --out --trace-dir"; exit 1; }
mkdir -p "$(dirname "$OUT")" "$TRACE_DIR"

# 路由/环境: 共享网关 (与 Flash 同), thinking.type 由 patch 注入
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['deepseek-v4-pro']['api_key'])")
export QWEN_CHAT_MODEL="deepseek-v4-pro"
export QWEN_CHAT_TEMPERATURE="0.3"
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="12"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="12"
export TF_CAPTURE_REASONING="1"
export TF_RUN_ONE_MAX_TOKENS="$BUDGET"
export TF_RUN_ONE_TIMEOUT="1800"

echo "[pro-arm] $ARM @${BUDGET} Thinking ON test106 k=3"
echo "[pro-arm] skill=$SKILL"

# Pro 共享网关回显 deepseek_v4, 与 Flash 同部署 → flash_thinking_patch 适用
python3 -u scripts/flash_study/unified_eval_3arm.py \
  --arm "$ARM" --skill "$SKILL" --budget "$BUDGET" --k 3 \
  --out "$OUT" --trace-dir "$TRACE_DIR" --workers 12 --thinking on \
  || echo "[pro-arm] ⚠ $ARM 评估有异常, 检查 $OUT"
echo "[pro-arm] $ARM 完成: $(wc -l < "$OUT" 2>/dev/null||echo 0)/106"

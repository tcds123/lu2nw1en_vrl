#!/usr/bin/env bash
# GLM 三臂评估启动器 — test106 k=3 @16K Thinking OFF (aimp-glm/v1 + enable_thinking=False)
# GLM 用不同路由和开关字段: aimp-glm/v1, enable_thinking (非 thinking.type)
# 历史口径: thinking-off + 16384 + 流式 (12-14 基线)
# Usage: bash scripts/flash_study/launch_glm_arm.sh --arm S0 --skill <path> --budget 16384 --out <path> --trace-dir <path>
set -euo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true

ARM=""; SKILL=""; BUDGET=16384; OUT=""; TRACE_DIR=""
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

# GLM 路由/环境: aimp-glm/v1, enable_thinking=False (历史口径)
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-glm/v1"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['glm-5.2']['api_key'])")
export QWEN_CHAT_MODEL="glm-5.2"
export QWEN_CHAT_AIGC_USER="midea"
export QWEN_CHAT_TEMPERATURE="0.3"
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="8"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="8"
export TF_CAPTURE_REASONING="1"
export TF_RUN_ONE_MAX_TOKENS="$BUDGET"
export TF_RUN_ONE_TIMEOUT="1800"
# GLM Thinking OFF: enable_thinking=False (chat_template_kwargs)
export QWEN_CHAT_ENABLE_THINKING="false"

echo "[glm-arm] $ARM @${BUDGET} Thinking OFF test106 k=3"
echo "[glm-arm] skill=$SKILL"

# GLM 不用 flash_thinking_patch (那是 thinking.type 体系)
# unified_eval_3arm.py 的 --thinking off 路径: enable_thinking=False, 不装 flash patch
# 但需要流式补丁 (GLM 长题非流式会超时 #182)
python3 -u scripts/flash_study/unified_eval_3arm.py \
  --arm "$ARM" --skill "$SKILL" --budget "$BUDGET" --k 3 \
  --out "$OUT" --trace-dir "$TRACE_DIR" --workers 8 --thinking off --route glm \
  || echo "[glm-arm] ⚠ $ARM 评估有异常, 检查 $OUT"
echo "[glm-arm] $ARM 完成: $(wc -l < "$OUT" 2>/dev/null||echo 0)/106"

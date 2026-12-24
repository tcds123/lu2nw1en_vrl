#!/usr/bin/env bash
# 六臂对照: Thinking OFF × {S0, SkillOpt, Evolver} @32K test106 k=3
# 复用当前冻结的三个 Skill (不重新训练). 与 Phase B (Thinking ON) 同口径, 仅切 thinking off.
# 正式评估在 Phase B + Phase D 完成后启动 (不争抢并发).
# Usage: bash scripts/flash_study/launch_unified_eval_off.sh [--resume]
set -euo pipefail
cd /data/zhuldz/lunwen

# ── 冻结的三个 Skill (与 Phase B ON 完全相同) ──
S0_SKILL=/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md
SKILLOPT_SKILL=outputs/flash_thinking_study_20261216/stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md
EVOLVER_SKILL=outputs/flash_thinking_study_20261216/stage1_evolver/flash_stage1_evolver_20261216_192116/run_20261216_192118/final_evolved_skill.md

BUDGET=32768
K=3
OUT_BASE=outputs/flash_thinking_study_20261216/unified_eval_off
mkdir -p "$OUT_BASE"

# ── 路由/环境: 与 Phase B 完全一致 (共享网关) ──
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['deepseek-v4-flash']['api_key'])")
export QWEN_CHAT_MODEL="deepseek-v4-flash"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_TEMPERATURE="0.3"
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="15"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="15"

RESUME_FLAG=""
[[ "${1:-}" == "--resume" ]] && RESUME_FLAG="--append"

echo "[off-eval] 六臂 Thinking OFF 评估: 3 arms × @32K × k=3 × test106"
echo "[off-eval] S0=$S0_SKILL"
echo "[off-eval] SkillOpt=$SKILLOPT_SKILL"
echo "[off-eval] Evolver=$EVOLVER_SKILL"

declare -A SKILLS=( ["S0"]="$S0_SKILL" ["SkillOpt"]="$SKILLOPT_SKILL" ["Evolver"]="$EVOLVER_SKILL" )
ARMS=("S0" "SkillOpt" "Evolver")

for arm in "${ARMS[@]}"; do
  skill="${SKILLS[$arm]}"
  out="$OUT_BASE/${arm}_${BUDGET}.jsonl"
  echo ""
  echo "[off-eval] === $arm @${BUDGET} Thinking OFF ==="
  python3 -u scripts/flash_study/unified_eval_3arm.py \
    --arm "$arm" --skill "$skill" \
    --budget "$BUDGET" --k "$K" \
    --out "$out" --workers 15 --thinking off $RESUME_FLAG \
    || echo "[off-eval] ⚠ $arm 失败, 继续下一臂"
done

echo ""
echo "[off-eval] 六臂 OFF 评估完成. 产物: $OUT_BASE/"

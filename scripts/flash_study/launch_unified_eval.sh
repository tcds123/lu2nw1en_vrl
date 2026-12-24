#!/bin/bash
# Flash Thinking study — 三臂统一评估启动器 (Phase B)
# 在 test106 上对 S₀/SkillOpt/Evolver 三臂 × 16K/32K/64K 三预算统一评估
# 支持 --append 断点续跑
#
# 用法:
#   bash scripts/flash_study/launch_unified_eval.sh           # 全量跑
#   bash scripts/flash_study/launch_unified_eval.sh --resume  # 断点续跑

set -euo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true

# ── Flash 路由 env ──
MODEL="deepseek-v4-flash"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_TEMPERATURE="0.3"
# Thinking 开关由 flash_thinking_patch.install(enable_thinking=True) 在传输层硬注入
# (top-level thinking:{type:enabled}), 此 env 仅影响 chat_template_kwargs 路径 (被 patch 覆盖).
# 设 true 保持语义一致, 避免误导.
export QWEN_CHAT_ENABLE_THINKING="true"
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="15"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="15"

RESUME_FLAG=""
if [ "${1:-}" = "--resume" ]; then
  RESUME_FLAG="--append"
  echo "[launch] 断点续跑模式 (--append)"
fi

# ── 路径 ──
BASE=outputs/flash_thinking_study_20261216/unified_eval
mkdir -p "$BASE"
S0_SKILL=/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md
SKILLOPT_SKILL=outputs/flash_thinking_study_20261216/stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md
# Evolver skill 路径: iter2 完成后从产物目录提取 TREE-BEST
# 此路径由 Evolver 完成后手动或自动填入
EVOLVER_SKILL="${EVOLVER_SKILL:-outputs/flash_thinking_study_20261216/stage1_evolver/flash_stage1_evolver_20261216_192116/final_evolved_skill.md}"

if [ ! -f "$EVOLVER_SKILL" ]; then
  echo "[launch] ⚠ Evolver skill 不存在: $EVOLVER_SKILL"
  echo "[launch] Evolver 尚未完成或 skill 路径未设置。跳过 Evolver 臂。"
  ARMS=("S0:$S0_SKILL" "SkillOpt:$SKILLOPT_SKILL")
else
  ARMS=("S0:$S0_SKILL" "SkillOpt:$SKILLOPT_SKILL" "Evolver:$EVOLVER_SKILL")
fi

BUDGETS=(16384 32768 65536)
K=3

echo "[launch] 三臂统一评估: ${#ARMS[@]} 臂 × ${#BUDGETS[@]} 预算 × test106 × k=$K"
echo "[launch] 输出: $BASE"

for arm_pair in "${ARMS[@]}"; do
  ARM="${arm_pair%%:*}"
  SKILL="${arm_pair#*:}"
  if [ ! -f "$SKILL" ]; then
    echo "[launch] ⚠ 跳过 $ARM: skill 不存在 ($SKILL)"
    continue
  fi
  for BUDGET in "${BUDGETS[@]}"; do
    OUT="$BASE/${ARM}_${BUDGET}.jsonl"
    TRACE="$BASE/trace_${ARM}_${BUDGET}"
    echo ""
    echo "=========================================="
    echo "[launch] $ARM @ ${BUDGET} → $OUT"
    echo "=========================================="
    # 单配置失败不阻断其余配置 (set -e 下用 || true 容错, rc 记到日志)
    python3 -u scripts/flash_study/unified_eval_3arm.py \
      --arm "$ARM" --skill "$SKILL" \
      --budget "$BUDGET" --k "$K" \
      --out "$OUT" --trace-dir "$TRACE" \
      --workers 15 $RESUME_FLAG || echo "[launch] ⚠ $ARM @ ${BUDGET} 失败 (rc=$?), 继续下一个配置"
  done
done

echo ""
echo "[launch] 全部完成! 汇总:"
python3 -u scripts/flash_study/unified_eval_summary.py --base "$BASE"

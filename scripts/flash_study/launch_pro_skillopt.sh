#!/usr/bin/env bash
# Pro SkillOpt 优化 — 从 S₀ 独立优化, Thinking ON, select71, deadline=0
# 仿 launch_skillopt_flash.sh: 直接装 flash_thinking_patch (Pro 共享网关回显 deepseek_v4, 同部署)
#   + runpy train.py, 不用 xmodel_skillopt_launch.py (它不装 thinking patch)
# 独立从 S₀ 进化, 不移植 Flash skill.
# Usage: bash scripts/flash_study/launch_pro_skillopt.sh
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
SKILLOPT=/data/zhuldz/skillopt
cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true

PRO_BASE=outputs/flash_thinking_study_20261216/pro_3arm
mkdir -p "$PRO_BASE/skillopt_run"

MODEL="deepseek-v4-pro"
TARGET_MAX=32768
OPT_MAX=32768
EPOCHS=4
BATCH_SIZE=6
TRAIN_SIZE=18
SEL_ENV_NUM=71
WORKERS=12
MAX_API_WORKERS=8
MAX_STEPS=30
ARM="pro_skillopt"

S0="$SKILLOPT/skillopt/envs/livemathematicianbench/skills/initial.md"
SPLIT="$SKILLOPT/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
CONFIG="$SKILLOPT/configs/livemathematicianbench/default.yaml"
OUT="$PRO_BASE/skillopt_run/run_$(date +%Y%m%d_%H%M%S)"
TRACE="$OUT/trace"
export TRACE_DIR="$TRACE"
mkdir -p "$OUT" "$TRACE"

# ── Pro 路由 env (共享网关, 同 Flash 部署) ──
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_TEMPERATURE="0.3"
export QWEN_CHAT_ENABLE_THINKING="false"   # 真开关由 patch 注入
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="2"
export QWEN_CHAT_STREAM_ON_LONG="1"
export TARGET_QWEN_CHAT_ENABLE_THINKING="false"
export OPTIMIZER_QWEN_CHAT_ENABLE_THINKING="false"
export TARGET_QWEN_CHAT_MAX_TOKENS="$TARGET_MAX"
export OPTIMIZER_QWEN_CHAT_MAX_TOKENS="$OPT_MAX"
export TF_RUN_ONE_MAX_TOKENS="$TARGET_MAX"
export TF_RUN_ONE_TIMEOUT="1800"
export TF_CAPTURE_REASONING="1"
export EVAL_DEADLINE_S="0"
export PYTHONPATH="$LUNWEN/scripts:$SKILLOPT:$LUNWEN/rl/train/verl1/skill_evolution:$LUNWEN/rl/train/verl1/skill_evolution/runf_lib:${PYTHONPATH:-}"

echo "[pro-skillopt] model=$MODEL target_max=$TARGET_MAX epochs=$EPOCHS train_size=$TRAIN_SIZE"
echo "[pro-skillopt] out=$OUT trace=$TRACE"

# ── 装 flash_thinking_patch (Pro 同 deepseek_v4 部署) + runpy train.py ──
python3 -u - <<PY 2>&1 | tee "$OUT/launch.log"
import sys, os, runpy
sys.path.insert(0, '$LUNWEN/scripts')
sys.path.insert(0, '$SKILLOPT')
sys.path.insert(0, '$LUNWEN/rl/train/verl1/skill_evolution')
sys.path.insert(0, '$LUNWEN/rl/train/verl1/skill_evolution/runf_lib')
from skillopt.model import qwen_backend
import flash_thinking_patch
flash_thinking_patch.install(qwen_backend, enable_thinking=True)
qwen_backend.set_trace_dir('$TRACE')
print(f"[pro-skillopt] flash_thinking_patch installed (thinking=on), trace_dir=$TRACE", flush=True)
sys.argv = [
    os.path.join('$SKILLOPT', 'scripts/train.py'),
    '--config', '$CONFIG',
    '--num_epochs', '$EPOCHS', '--train_size', '$TRAIN_SIZE', '--batch_size', '$BATCH_SIZE',
    '--split_dir', '$SPLIT', '--sel_env_num', '$SEL_ENV_NUM',
    '--shuffle_choices', 'true',
    '--cfg-options', f'env.max_completion_tokens=$TARGET_MAX', 'env.exec_timeout=1800',
    '--max_steps', '$MAX_STEPS',
    '--out_root', '$OUT', '--workers', '$WORKERS', '--max_api_workers', '$MAX_API_WORKERS',
    '--backend', 'qwen_chat', '--target_backend', 'qwen_chat', '--optimizer_backend', 'qwen_chat',
    '--target_model', '$MODEL', '--optimizer_model', '$MODEL',
    '--target_qwen_chat_base_url', '$QWEN_CHAT_BASE_URL', '--optimizer_qwen_chat_base_url', '$QWEN_CHAT_BASE_URL',
    '--target_qwen_chat_max_tokens', '$TARGET_MAX', '--optimizer_qwen_chat_max_tokens', '$OPT_MAX',
    '--skill_init', '$S0',
]
print(f"[pro-skillopt] argv: {' '.join(sys.argv[:4])} ... (len={len(sys.argv)})", flush=True)
runpy.run_path(os.path.join('$SKILLOPT', 'scripts/train.py'), run_name='__main__')
PY

# 提取 best_skill
BEST=$(find "$OUT" -name "best_skill.md" 2>/dev/null | head -1)
if [ -n "$BEST" ] && [ -f "$BEST" ]; then
  cp "$BEST" "$PRO_BASE/skillopt_best_skill.md"
  echo "[pro-skillopt] best_skill → $PRO_BASE/skillopt_best_skill.md"
else
  LAST=$(ls -t "$OUT"/skill_v*.md 2>/dev/null | head -1)
  [ -n "$LAST" ] && cp "$LAST" "$PRO_BASE/skillopt_best_skill.md" && echo "[pro-skillopt] 回退取最后checkpoint → $PRO_BASE/skillopt_best_skill.md"
fi

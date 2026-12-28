#!/usr/bin/env bash
# GLM SkillOpt 优化 — Thinking OFF, select71, 复用历史 S₀ cache, deadline=0
# 仿 launch_skillopt_flash.sh: runpy train.py + 装流式补丁(#182) + glm_thinking_off_patch
# GLM 用 aimp-glm/v1 + enable_thinking=False (非 thinking.type)
# Usage: bash scripts/flash_study/launch_glm_skillopt.sh
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
SKILLOPT=/data/zhuldz/skillopt
cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true

GLM_BASE=outputs/flash_thinking_study_20261216/glm_3arm
mkdir -p "$GLM_BASE/skillopt_run"

MODEL="glm-5.2"
TARGET_MAX=16384
OPT_MAX=16384
EPOCHS=4
BATCH_SIZE=6
TRAIN_SIZE=18
SEL_ENV_NUM=71
WORKERS=8
MAX_API_WORKERS=5
MAX_STEPS=30
ARM="glm_skillopt"

S0="$SKILLOPT/skillopt/envs/livemathematicianbench/skills/initial.md"
SPLIT="$SKILLOPT/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
CONFIG="$SKILLOPT/configs/livemathematicianbench/default.yaml"
OUT="$GLM_BASE/skillopt_run/run_$(date +%Y%m%d_%H%M%S)"
TRACE="$OUT/trace"
export TRACE_DIR="$TRACE"
mkdir -p "$OUT" "$TRACE"

# ── GLM 路由 env ──
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-glm/v1"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="midea"
export QWEN_CHAT_TEMPERATURE="0.3"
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

echo "[glm-skillopt] model=$MODEL target_max=$TARGET_MAX epochs=$EPOCHS train_size=$TRAIN_SIZE"
echo "[glm-skillopt] out=$OUT trace=$TRACE"

# ── 装流式补丁(#182) + glm_thinking_off_patch, 然后 runpy train.py ──
python3 -u - <<PY 2>&1 | tee "$OUT/launch.log"
import sys, os, runpy
sys.path.insert(0, '$LUNWEN/scripts')
sys.path.insert(0, '$SKILLOPT')
sys.path.insert(0, '$LUNWEN/rl/train/verl1/skill_evolution')
sys.path.insert(0, '$LUNWEN/rl/train/verl1/skill_evolution/runf_lib')
from skillopt.model import qwen_backend
# 1. 流式补丁 (#182: GLM 长题非流式超时)
from xmodel_skillopt_patch_stream import install_stream_patch
install_stream_patch()
print(f"[glm-skillopt] stream patch installed", flush=True)
# 2. glm_thinking_off_patch (必须在 stream patch 之后: 该流式函数 body=dict(payload) 转发注入的 chat_template_kwargs)
import glm_thinking_off_patch
glm_thinking_off_patch.install(qwen_backend, enable_thinking=False)
print(f"[glm-skillopt] glm_thinking_off_patch installed (enable_thinking=False), trace_dir=$TRACE", flush=True)
qwen_backend.set_trace_dir('$TRACE')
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
print(f"[glm-skillopt] argv: {' '.join(sys.argv[:4])} ... (len={len(sys.argv)})", flush=True)
runpy.run_path(os.path.join('$SKILLOPT', 'scripts/train.py'), run_name='__main__')
PY

# 提取 best_skill
BEST=$(find "$OUT" -name "best_skill.md" 2>/dev/null | head -1)
if [ -n "$BEST" ] && [ -f "$BEST" ]; then
  cp "$BEST" "$GLM_BASE/skillopt_best_skill.md"
  echo "[glm-skillopt] best_skill → $GLM_BASE/skillopt_best_skill.md"
else
  LAST=$(ls -t "$OUT"/skill_v*.md 2>/dev/null | head -1)
  [ -n "$LAST" ] && cp "$LAST" "$GLM_BASE/skillopt_best_skill.md" && echo "[glm-skillopt] 回退取最后checkpoint → $GLM_BASE/skillopt_best_skill.md"
fi

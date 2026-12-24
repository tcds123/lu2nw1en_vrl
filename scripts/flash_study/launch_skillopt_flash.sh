#!/usr/bin/env bash
# Flash Thinking study — Stage4 SkillOpt arm (RQ3).
# 从相同 S₀ 独立出发, Flash Thinking ON, 32K Solver 预算 (与 Evolver 一致), 提高运行上限.
# 关键: 用 flash_thinking_patch.install (顶层 thinking:{type:enabled}+SSE), 非 native reasoning_effort (flash 忽略).
# 用 base SPLIT (train18+val53=select71), 与 Evolver/S₀ 同口径.
# 全程 TRACE_DIR 落盘逐调用台账.
#
# 用法: bash scripts/flash_study/launch_skillopt_flash.sh
#   EPOCHS=4 BATCH_SIZE=6 TRAIN_SIZE=18 ... 覆盖; DRY=1 仅校验
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
SKILLOPT=/data/zhuldz/skillopt
MODEL="deepseek-v4-flash"
DRY="${DRY:-0}"
K="${K:-3}"                 # 未直接用 (SkillOpt gate 内部 k), 保留口径
TARGET_MAX="${TARGET_MAX:-32768}"   # Solver 预算, 与 Evolver 一致
OPT_MAX="${OPT_MAX:-32768}"          # Optimizer 预算, 提至与 Evolver 一致 (用户: 提 cap)
EPOCHS="${EPOCHS:-4}"
BATCH_SIZE="${BATCH_SIZE:-6}"
TRAIN_SIZE="${TRAIN_SIZE:-18}"       # = select train (18)
SEL_ENV_NUM="${SEL_ENV_NUM:-71}"     # = select71 (train+val)
WORKERS="${WORKERS:-8}"
MAX_API_WORKERS="${MAX_API_WORKERS:-5}"
MAX_STEPS="${MAX_STEPS:-30}"
ARM="flash_skillopt"

cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true

# ── Flash 路由 env (与 Evolver/s0_ledger 同) ──
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_TEMPERATURE="0.3"
export QWEN_CHAT_ENABLE_THINKING="false"   # 真开关由 patch 注入
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="2"
export QWEN_CHAT_STREAM_ON_LONG="1"
# per-role (SkillOpt trainer 读这些)
export TARGET_QWEN_CHAT_ENABLE_THINKING="false"
export OPTIMIZER_QWEN_CHAT_ENABLE_THINKING="false"
export TARGET_QWEN_CHAT_MAX_TOKENS="$TARGET_MAX"
export OPTIMIZER_QWEN_CHAT_MAX_TOKENS="$OPT_MAX"
export TF_RUN_ONE_MAX_TOKENS="$TARGET_MAX"
export TF_RUN_ONE_TIMEOUT="1800"
export TF_CAPTURE_REASONING="1"
export PYTHONPATH="$LUNWEN/scripts:$SKILLOPT:$LUNWEN/rl/train/verl1/skill_evolution:$LUNWEN/rl/train/verl1/skill_evolution/runf_lib:${PYTHONPATH:-}"

S0="$SKILLOPT/skillopt/envs/livemathematicianbench/skills/initial.md"
SPLIT="$SKILLOPT/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"  # base: train18 val53
CONFIG="$SKILLOPT/configs/livemathematicianbench/default.yaml"
OUT="$LUNWEN/outputs/flash_thinking_study_20261216/stage4_skillopt/${ARM}_$(date +%Y%m%d_%H%M%S)"
TRACE="$OUT/trace"
export TRACE_DIR="$TRACE"
mkdir -p "$OUT" "$TRACE"

echo "=== Flash Thinking Stage4 SkillOpt (RQ3) ==="
echo "  model=$MODEL target_max=$TARGET_MAX opt_max=$OPT_MAX"
echo "  epochs=$EPOCHS train_size=$TRAIN_SIZE batch_size=$BATCH_SIZE sel_env_num=$SEL_ENV_NUM"
echo "  s0=$S0  split=$SPLIT  config=$CONFIG"
echo "  out=$OUT  trace=$TRACE  DRY=$DRY"

if [ "$DRY" = "1" ]; then echo "DRY=1 — 不启动."; exit 0; fi

# ── 注入 flash_thinking_patch + trace, 然后 runpy train.py ──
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
print(f"[flash-skillopt] patch installed, trace_dir=$TRACE", flush=True)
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
print(f"[flash-skillopt] argv: {' '.join(sys.argv[:4])} ... (len={len(sys.argv)})", flush=True)
runpy.run_path(os.path.join('$SKILLOPT', 'scripts/train.py'), run_name='__main__')
PY

echo "=== SkillOpt DONE. out=$OUT ==="
echo "  trace files: $(ls "$TRACE"/*.jsonl 2>/dev/null | wc -l)"

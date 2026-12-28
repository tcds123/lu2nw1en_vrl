#!/usr/bin/env bash
# GLM Evolver 优化 — Thinking OFF, facet_tree, deadline=0 (修复 iter1 未落盘 + 弃题)
# 用 aimp-glm/v1 + enable_thinking=False + 流式
# 修复 12-14 iter1 放弃问题: ① deadline=0 ② 确保落盘 ③ RPM=8 不冲突
# Usage: bash scripts/flash_study/launch_glm_evolver.sh
set -euo pipefail
cd /data/zhuldz/lunwen
source lunwen/bin/activate 2>/dev/null || true

LUNWEN=/data/zhuldz/lunwen
SE="$LUNWEN/rl/train/verl1/skill_evolution"
GLM_BASE=outputs/flash_thinking_study_20261216/glm_3arm
mkdir -p "$GLM_BASE/evolver_run"

MODEL="glm-5.2"
K=3
TRAIN_N=18
ITERS=2
N_PAR=2
MAX_TOKENS=16384
WORKERS=8
SPLIT="/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
ARM="glm_evolver"
TREE="$LUNWEN/outputs/xmodel/evolution_tree_${ARM}"
OUT="$GLM_BASE/evolver_run/run_$(date +%Y%m%d_%H%M%S)"
HIST_CACHE="outputs/xmodel/glm-5.2_s0_20261214_093249/run_20261214_093250/s0_cache.json"

# GLM 路由/环境
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-glm/v1"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="midea"
export QWEN_CHAT_TEMPERATURE="0.3"
export QWEN_CHAT_ENABLE_THINKING="false"
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="2"
export TF_EVAL_WORKERS="$WORKERS"
export TF_CAPTURE_REASONING="1"
export TF_RUN_ONE_MAX_TOKENS="$MAX_TOKENS"
export TF_RUN_ONE_TIMEOUT="1800"
export PYTHONPATH="$LUNWEN/scripts:$SE:$SE/runf_lib:/data/zhuldz/skillopt:${PYTHONPATH:-}"
# ★ 修复1: 禁用 deadline (弃题偏差)
export EVAL_DEADLINE_S="0"

ARGS=(--fresh --v2-full --iters "$ITERS" --n_parallel "$N_PAR" --eval_k "$K" --train_n "$TRAIN_N"
      --split_dir "$SPLIT" --shuffle_seed 0
      --tree-root "$TREE" --out_dir "$OUT" --branch-id "$ARM")
# 复用历史 S₀ cache (协议一致: k=3 eval_temp=0.3 shuffle_seed=0 skill_hash=68571cb2a6 split=train+val n_items=71)
if [ -f "$HIST_CACHE" ]; then
  ARGS+=(--s0_cache "$HIST_CACHE")
  echo "[glm-evolver] 复用历史 S₀ cache: $HIST_CACHE"
fi

echo "[glm-evolver] model=$MODEL budget=$MAX_TOKENS k=$K train_n=$TRAIN_N iters=$ITERS deadline=0"
echo "[glm-evolver] tree=$TREE out=$OUT"
mkdir -p "$OUT"; cd "$SE"

# ★ 修复2: GLM 用 enable_thinking=False (非 flash patch); 安装流式补丁 (#182)
python3 -u - <<PY 2>&1 | tee "$OUT/launch.log"
import sys, os
sys.path.insert(0, '$LUNWEN/scripts'); sys.path.insert(0, '$SE'); sys.path.insert(0, '$SE/runf_lib')
sys.path.insert(0, '/data/zhuldz/skillopt')
from skillopt.model import qwen_backend
# GLM Thinking OFF: enable_thinking=False (chat_template_kwargs), 不用 flash_thinking_patch
qwen_backend.TARGET_CONFIG.max_tokens = $MAX_TOKENS
# 1. GLM 流式补丁 (#182: 非流式长题超时)
try:
    sys.path.insert(0, '$LUNWEN/scripts')
    from xmodel_skillopt_patch_stream import install_stream_patch
    install_stream_patch()
    print('[glm-evolver] 流式补丁已安装', flush=True)
except Exception as e:
    print(f'[glm-evolver] 流式补丁安装失败(非致命): {e}', flush=True)
# 2. glm_thinking_off_patch (必须在 stream patch 之后: chat_template_kwargs 注入需经流式函数转发)
try:
    import glm_thinking_off_patch
    glm_thinking_off_patch.install(qwen_backend, enable_thinking=False)
    print('[glm-evolver] glm_thinking_off_patch installed (enable_thinking=False)', flush=True)
except Exception as e:
    print(f'[glm-evolver] thinking-off patch 安装失败(非致命): {e}', flush=True)
sys.argv = ['run_f.py', *'${ARGS[*]}'.split()]
import run_f
run_f.main()
PY

# ★ 修复3: 确保落盘 (12-14 iter1 候选 PROMOTE 但无 checkpoint 落盘)
FINAL=$(find "$OUT" -name "best_skill_iter*.md" 2>/dev/null | sort -V | tail -1)
[ -z "$FINAL" ] && FINAL=$(find "$OUT" -name "best_skill*.md" 2>/dev/null | head -1)
if [ -n "$FINAL" ] && [ -f "$FINAL" ]; then
  cp "$FINAL" "$GLM_BASE/evolver_final_skill.md"
  H=$(python3 -c "import hashlib;print(hashlib.sha256(open('$GLM_BASE/evolver_final_skill.md','rb').read()).hexdigest()[:10])")
  echo "[glm-evolver] final_skill → $GLM_BASE/evolver_final_skill.md (hash=$H)"
else
  # 回退: 从 gate_trace 提取 TREE-BEST 候选
  echo "[glm-evolver] ⚠ 无 best_skill_iter, 尝试从 gate_trace 提取 TREE-BEST"
  TB_HASH=$(grep -oP 'TREE-BEST.*?hash=\K[a-f0-9]+' "$OUT/launch.log" 2>/dev/null | head -1)
  echo "[glm-evolver] gate_trace TREE-BEST hash=$TB_HASH (人工复核)"
fi

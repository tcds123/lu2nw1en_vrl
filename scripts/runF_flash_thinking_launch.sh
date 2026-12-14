#!/usr/bin/env bash
# Run F — DeepSeek-V4.1-Flash Thinking 正式实验启动器 (2026-12-10).
# 模型: volcengine-deepseek-v4.1-flash (经 aimp-glm/v1 route, glm key) + thinking ON.
# ⚠️ v4.1-flash 走 glm route, 与遗留 GLM APPS-Plus 实验共享 RPM — 启动前确认遗留进程已停。
# 用法: DRY=0 bash scripts/runF_flash_thinking_launch.sh    (DRY 默认 1)
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
DRY="${DRY:-1}"
SE="$LUNWEN/rl/train/verl1/skill_evolution"
MODEL="volcengine-deepseek-v4.1-flash"
WORKERS="${WORKERS:-20}"         # 用户指定 Flash RPM=20 (≤30 上限); 与遗留 GLM 并行直连
MAX_TOKENS="${MAX_TOKENS:-16384}"   # 首轮 16K 预算 (用户: 优先 16K/32K; 不够再升 32K)
RUN_ONE_MAX="${RUN_ONE_MAX:-$MAX_TOKENS}"   # run_one 单次输出预算 (≤max_tokens)
EFFORT="${EFFORT:-5}"                       # reasoning_effort 固定 5, 不再扫描

cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true
# backend 必须在任何 import 之前设 (backend_config.py import 时读 env)
export TARGET_BACKEND="qwen_chat"
export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['glm-5.2']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-glm/v1"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="$MAX_TOKENS"
export QWEN_CHAT_TEMPERATURE="0.0"
export QWEN_CHAT_ENABLE_THINKING="true"    # Thinking 模式
export TF_REASONING_EFFORT="$EFFORT"
export TF_USE_STREAM="1"                     # 强制流式 (避开非流式读超时)
export QWEN_CHAT_TIMEOUT_SECONDS="600"      # 长推理
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="1"
export TF_EVAL_WORKERS="$WORKERS"
export TF_CAPTURE_REASONING="1"             # 采集 reasoning_content
export TF_RUN_ONE_MAX_TOKENS="$RUN_ONE_MAX"
export TF_RUN_ONE_TIMEOUT="600"             # Thinking 长推理单题墙钟 (默认 300 不够)
export PYTHONPATH="$SE/runf_lib:$SE:/data/zhuldz/skillopt:${PYTHONPATH:-}"
# 关键: 安装 qwen_stream_patch, 把非流式 HTTP 改为流式 SSE 消费 (否则长 thinking 读超时→全 0)
PATCH_SITE=""
python3 - <<'PY'
try:
    from skillopt.model import qwen_stream_patch
    print("qwen_stream_patch importable")
except Exception as e:
    print("qwen_stream_patch NOT importable:", e)
PY

TREE="$LUNWEN/outputs/xmodel/evolution_tree_v41flash_think"
OUT="$LUNWEN/outputs/xmodel/v41flash_think_$(date +%Y%m%d_%H%M%S)"
ARGS=(--fresh --v2-full --iters 2 --n_parallel 4 --eval_k 3 --train_n 18
      --tree-root "$TREE" --out_dir "$OUT" --branch-id xm_v41flash_think)

echo "=== Run F: $MODEL (Thinking) ==="
echo "  route=$QWEN_CHAT_BASE_URL workers=$WORKERS max_tokens=$MAX_TOKENS run_one_max=$RUN_ONE_MAX"
echo "  thinking=ON capture_reasoning=1"
echo "  tree=$TREE"; echo "  out=$OUT"

if [ "$DRY" = "1" ]; then
  echo "DRY=1 — 仅校验, 不启动."
  # 0-API: 验证 thinking env + chat_target_message 可用 + run_one 能采集 reasoning 路径可导入
  python3 -I - <<'PY'
import sys
sys.path.insert(0,'/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/runf_lib'); sys.path.insert(0,'/data/zhuldz/skillopt')
from skillopt.model.qwen_backend import chat_target_message
import tf_global_v2_math as m
print('  chat_target_message importable:', callable(chat_target_message))
print('  env model:', __import__('os').environ.get('QWEN_CHAT_MODEL'),
      '| thinking:', __import__('os').environ.get('QWEN_CHAT_ENABLE_THINKING'),
      '| base_url:', __import__('os').environ.get('QWEN_CHAT_BASE_URL'))
PY
  echo "DRY OK."
  exit 0
fi

# 用户裁决 (2026-12-10): Flash RPM=20 与遗留 GLM 并行直连, 不设争抢守卫。
# patch 顺序 (关键): 先装 stream patch (内层, 据 payload.stream 分流), 再装最外层 fix 同时强制
# stream:True + thinking payload。反序 → stream patch 看到 stream:False → 走非流式 → 长推理读超时→全 0。
mkdir -p "$OUT"; cd "$SE"
python3 -u - <<PY 2>&1 | tee "$OUT/launch.log"
import sys
sys.path.insert(0, '/data/zhuldz/lunwen/scripts'); sys.path.insert(0, '$SE')
sys.path.insert(0, '/data/zhuldz/skillopt')
from skillopt.model import qwen_backend
import qwen_stream_patch
qwen_stream_patch.install(qwen_backend, enabled=True)          # 1. 流式 (内层)
_base = qwen_backend._post_chat_completion                       # = stream patch 的 _post
def _flash_fix(payload, timeout, config):                        # 2. 最外层: stream + thinking payload
    p = dict(payload); p["stream"] = True
    p["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": $EFFORT}
    return _base(p, timeout, config)
qwen_backend._post_chat_completion = _flash_fix
print('[flash-think] stream(inner) + fix outer{stream:true, thinking:true, effort=$EFFORT} installed')
sys.argv = ['run_f.py', *'${ARGS[*]}'.split()]
import run_f
run_f.main()
PY

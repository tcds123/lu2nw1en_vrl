#!/usr/bin/env bash
# Run F — Flash V4.1 Thinking Failure-driven Evolution 小规模尝试 (2026-12-10).
# 固定少量 select 题 (短/中/长混合), 1 轮, 2 候选, eval_k=1, v2-full 候选生成机制, 32K + thinking.
# 目的: 验证 Skill Evolver 能否仅凭失败经验自主帮 Thinking 模型突破有限预算作答瓶颈.
# 不扩 128K, 不筛难题, 不加复杂算子, 无累计硬限. DRY 默认 1.
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
DRY="${DRY:-1}"
SE="$LUNWEN/rl/train/verl1/skill_evolution"
MODEL="volcengine-deepseek-v4.1-flash"
WORKERS="${WORKERS:-4}"            # 少量题, 低并发
MAX_TOKENS="${MAX_TOKENS:-32768}"  # 固定 32K 预算
RUN_ONE_MAX="${RUN_ONE_MAX:-$MAX_TOKENS}"
EFFORT="${EFFORT:-5}"
PROBE_IDS="${PROBE_IDS:-202601:45,202602:12,202512:51,202511:19,202512:38,202512:2}"

cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true
export TARGET_BACKEND="qwen_chat"; export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['glm-5.2']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-glm/v1"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="$MAX_TOKENS"     # 关键: 否则 config.max_tokens=8000 压掉预算
export QWEN_CHAT_TEMPERATURE="0.0"
export QWEN_CHAT_ENABLE_THINKING="true"
export QWEN_CHAT_TIMEOUT_SECONDS="1800"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="1"
export TF_EVAL_WORKERS="$WORKERS"
export TF_CAPTURE_REASONING="1"               # 采集 reasoning → 进入失败诊断
export TF_RUN_ONE_MAX_TOKENS="$RUN_ONE_MAX"
export TF_RUN_ONE_TIMEOUT="1800"
export TF_REASONING_EFFORT="$EFFORT"
export PYTHONPATH="/data/zhuldz/skillopt:$LUNWEN/scripts:${PYTHONPATH:-}"

TREE="$LUNWEN/outputs/xmodel/evolution_tree_v41flash_think"
OUT="$LUNWEN/outputs/xmodel/v41flash_failure_evo_$(date +%Y%m%d_%H%M%S)"
# 复用 v2 核心候选生成 (facet_edit + expand 2 候选), 但不开 v2-full 的 12 算子/多阶段复评/晋升.
# run_f 非 v2-full 分支默认 facet_edit + G.I. + paired + pool_filter + --no-crossover --no-overlay.
ARGS=(--fresh --iters 1 --n_parallel 2 --eval_k 1 --train_n 6
      --enable expand
      --probe_ids "$PROBE_IDS"
      --tree-root "$TREE" --out_dir "$OUT" --branch-id xm_v41flash_fail_evo)

echo "=== Flash Failure-driven Evolution (Thinking 32K) ==="
echo "  probe_ids=$PROBE_IDS"
echo "  iters=1 n_parallel=2 eval_k=1 max_tokens=$MAX_TOKENS effort=$EFFORT workers=$WORKERS"
echo "  tree=$TREE out=$OUT"
if [ "$DRY" = "1" ]; then echo "DRY=1 — 校验不启动."; exit 0; fi

mkdir -p "$OUT"; cd "$SE"
python3 -u - <<PY 2>&1 | tee "$OUT/launch.log"
import sys
sys.path.insert(0, '/data/zhuldz/lunwen/scripts'); sys.path.insert(0, '$SE'); sys.path.insert(0, '/data/zhuldz/skillopt')
from skillopt.model import qwen_backend
import qwen_stream_patch
qwen_stream_patch.install(qwen_backend, enabled=True)          # 内层: 流式消费
_base = qwen_backend._post_chat_completion
def _flash_fix(payload, timeout, config):                       # 最外层: stream:true + thinking payload
    p = dict(payload); p["stream"] = True
    p["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": $EFFORT}
    return _base(p, timeout, config)
qwen_backend._post_chat_completion = _flash_fix
print('[flash-evo] stream(inner)+fix{stream:true,thinking:true,effort=$EFFORT} installed')
sys.argv = ['run_f.py', *'${ARGS[*]}'.split()]
import run_f
run_f.main()
PY

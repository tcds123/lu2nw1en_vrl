#!/usr/bin/env bash
# Run F 跨模型复现启动器 (2026-12-10) — v2 原样搜索机制 + Run F 持久化树.
# ⚠️ 本次仅准备, 默认 DRY=1 不触网. 真实运行: DRY=0 bash scripts/runF_crossmodel_launch.sh <model>
# 用法: bash scripts/runF_crossmodel_launch.sh {glm-5.2|deepseek-v4-pro} [DRY]
#   每模型独立从原始 S0 出发, 独立 Evolution Tree, 不继承其它模型.
set -euo pipefail
LUNWEN=/data/zhuldz/lunwen
MODEL="${1:-}"
if [ -z "$MODEL" ]; then echo "usage: $0 glm-5.2|deepseek-v4-pro [DRY]"; exit 1; fi
DRY="${DRY:-1}"
SE="$LUNWEN/rl/train/verl1/skill_evolution"

# ---- 模型路由 (来自 configs/models_aimp.local.yaml) ----
case "$MODEL" in
  glm-5.2)
    BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-glm/v1"
    WORKERS=8            # GLM RPM=8
    MAX_TOKENS=16384
    N_PAR=4
    ;;
  deepseek-v4-pro)
    BASE_URL="https://aimpapi.midea.com/t-aigc/llm-openai-api"
    WORKERS=16           # Pro: 按实测保守; 遵守限流
    MAX_TOKENS=16384
    N_PAR=4
    ;;
  *) echo "unsupported model: $MODEL"; exit 1;;
esac

cd "$LUNWEN"; source lunwen/bin/activate 2>/dev/null || true
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['$MODEL']['api_key'])")
# 必须在任何 import skillopt 之前设 backend env: backend_config.py 在模块 import 时一次性读 env,
# 否则默认 openai_chat(=azure) → "Azure OpenAI endpoint not configured"。
export TARGET_BACKEND="qwen_chat"
export OPTIMIZER_BACKEND="qwen_chat"
export QWEN_CHAT_BASE_URL="$BASE_URL"
export QWEN_CHAT_MODEL="$MODEL"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="$MAX_TOKENS"
export QWEN_CHAT_TEMPERATURE="0.0"
export QWEN_CHAT_ENABLE_THINKING="false"
export QWEN_CHAT_TIMEOUT_SECONDS="180"
export QWEN_CHAT_MAX_RPM="$WORKERS"
export QWEN_CHAT_BURST="1"
export TF_EVAL_WORKERS="$WORKERS"
export PYTHONPATH="$LUNWEN/rl/train/verl1/skill_evolution/runf_lib:$LUNWEN/rl/train/verl1/skill_evolution:/data/zhuldz/skillopt:${PYTHONPATH:-}"

TREE="$LUNWEN/outputs/xmodel/evolution_tree_${MODEL}"
OUT="$LUNWEN/outputs/xmodel/${MODEL}_s0_$(date +%Y%m%d_%H%M%S)"

ARGS=(--fresh --v2-full --iters 2 --n_parallel "$N_PAR" --eval_k 3 --train_n 18
      --tree-root "$TREE" --out_dir "$OUT" --branch-id "xm_${MODEL}")
# S0 cache 复用: 若指定且 manifest 一致, evolver 直接复用 (不重算); 不符则自动现场重算 (安全).
# 用户 (2026-12-14): GLM 已有 20.2% S0 基线, 口径一致可复用. 由 evolver manifest 校验保证正确性.
S0_CACHE="${S0_CACHE:-}"
if [ -n "$S0_CACHE" ] && [ -f "$S0_CACHE" ]; then
  ARGS+=(--s0_cache "$S0_CACHE")
  echo "  s0_cache: 传 $S0_CACHE (evolver 校验 manifest, 不符则现场重算)"
else
  echo "  s0_cache: (未提供 → evolver 现场为 $MODEL 重算 S0 on select71)"
fi

echo "=== Run F cross-model: $MODEL ==="
echo "  base_url=$BASE_URL model=$MODEL workers=$WORKERS max_tokens=$MAX_TOKENS"
echo "  tree=$TREE"
echo "  out=$OUT"
echo "  argv: run_f.py ${ARGS[*]}"

if [ "$DRY" = "1" ]; then
  echo "DRY=1 — 仅打印, 不启动. 设 DRY=0 启动."
  # 0-API: 校验 run_f --v2-full argv 装配 (mock F.main)
  python3 -I - "$TREE" "$OUT" "$N_PAR" <<'PY'
import sys, importlib.util
tree, out, npar = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = ['run_f.py','--fresh','--v2-full','--iters','2','--n_parallel',npar,
            '--tree-root',tree,'--out_dir',out]
sys.path.insert(0,'/data/zhuldz/lunwen/rl/train/verl1/skill_evolution')
import builtins
_ri=builtins.__import__
def fi(name,*a,**k):
    m=_ri(name,*a,**k)
    if name=='skill_evolver_math_f': m.main=lambda: print('  [dry] v2-full argv OK, n_args=',len(sys.argv))
    return m
builtins.__import__=fi
spec=importlib.util.spec_from_file_location('rf','/data/zhuldz/lunwen/rl/train/verl1/skill_evolution/run_f.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.main()
PY
  echo "DRY OK."
  exit 0
fi

# ---- 真实启动 ----
# GLM: 必须安装 stream + thinking-off patch (顺序: stream 先, thinking-off 最后).
mkdir -p "$OUT"
cd "$SE"
if [ "$MODEL" = "glm-5.2" ]; then
  python3 -u - <<PY 2>&1 | tee "$OUT/launch.log"
import sys, os
sys.path.insert(0, '/data/zhuldz/lunwen/scripts'); sys.path.insert(0, '$SE')
sys.path.insert(0, '/data/zhuldz/skillopt')
from skillopt.model import qwen_backend
import qwen_stream_patch
qwen_stream_patch.install(qwen_backend, enabled=True)          # 1. 流式
import glm_thinking_off_patch
glm_thinking_off_patch.install(qwen_backend, enable_thinking=False)  # 2. thinking-off (必须最后)
# 3. _chat_messages_impl 硬写 stream:False → 强制出站 payload stream=True (GLM 流式路径)
if not getattr(qwen_backend, "_glm_stream_forced", False):
    _orig_post = qwen_backend._post_chat_completion
    def _force_stream(payload, timeout, config):
        if isinstance(payload, dict) and payload.get("stream") is not True:
            payload = dict(payload, stream=True)
        return _orig_post(payload, timeout, config)
    qwen_backend._post_chat_completion = _force_stream
    qwen_backend._glm_stream_forced = True
print('[glm] stream + thinking-off + force-stream patches installed')
sys.argv = ['run_f.py', *'${ARGS[*]}'.split()]
import run_f
run_f.main()
PY
else
  python3 -u -I run_f.py "${ARGS[@]}" 2>&1 | tee "$OUT/launch.log"
fi

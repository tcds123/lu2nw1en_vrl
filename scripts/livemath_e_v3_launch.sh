#!/usr/bin/env bash
# ── LiveMath Run E v3 — Warm Restart from G₄=cbab480ae4 ──
# V3-fixed 树 (56e4602): B11 patches + timeout 120s + stall detection + crash protection
# 5 轮新搜索 (iter1-5), 独立于 v2.
# 预算: max_calls=150000 (含 v2 29k 已消耗), 不清零.
# ⚠️ 真实 API — 已授权。不逐次请示。
set -euo pipefail

V3_TREE="/tmp/livemath-b11-v3-fixed"
LUNWEN_ROOT="/data/zhuldz/lunwen"
DT=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
EXP_DIR="${LUNWEN_ROOT}/outputs/livemath_runE_v3_warm_${DT}"

G4_SKILL="${LUNWEN_ROOT}/outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/G4_canonical_for_v3_warm_restart.md"
S0_CACHE="${LUNWEN_ROOT}/outputs/livemath_runE_v32_20261206_213244/run_20261206_213249/s0_cache.json"

mkdir -p "$EXP_DIR"

echo "================================================"
echo "LiveMath Run E v3 — Warm Restart (from G₄)"
echo "V3 SHA: 56e4602"
echo "G₄ init_skill: cbab480ae4"
echo "V3 tree: $V3_TREE"
echo "Run dir: $EXP_DIR"
echo "Start: $(TZ=Asia/Shanghai date '+%F %T %Z')"
echo "================================================"

cd "$LUNWEN_ROOT"
source lunwen/bin/activate

# Key + env
export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['deepseek-v3.2']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-deepseek/v1"
export QWEN_CHAT_MODEL="/model/DeepSeek-V3.2"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="4096"
export QWEN_CHAT_TEMPERATURE="0.0"
export QWEN_CHAT_ENABLE_THINKING="false"
# V3: reduced timeout
export QWEN_CHAT_TIMEOUT_SECONDS="120"
export QWEN_CHAT_MAX_RPM="28"
export QWEN_CHAT_BURST="2"
export PYTHONPATH="$V3_TREE/rl/train/verl1/skill_evolution:$V3_TREE:/data/zhuldz/skillopt:${PYTHONPATH:-}"

# Record manifest
python3 -c "
import json, hashlib, os

src = '$V3_TREE/rl/train/verl1/skill_evolution/skill_evolver_math_e.py'
h_py = hashlib.sha256(open(src,'rb').read()).hexdigest()
h_init = hashlib.md5(open('$G4_SKILL','rb').read()).hexdigest()[:12]

cfg = {
    'experiment': 'E-enhanced-v3-warm-restart',
    'v3_commit': '56e4602',
    'py_sha256': h_py,
    'init_skill_md5': h_init,
    'init_skill_file': '$G4_SKILL',
    's0_cache_source': '$S0_CACHE',
    'v2_prior_api_consumed': 29250,
    'v3_max_calls': 150000,
    'v3_available': 120750,
    'iters': 5,
    'mode': 'paired_rescore+global_inherit+dynamic_registry+pool_filter+bootstrap',
    'tolerances': 'timeout=120s, stall_detect=5min, stall_stop=30min',
    'warm_restart': True,
    'warm_restart_from': 'G₄=cbab480ae4 (Iter2 OC TREE-BEST, v2)',
    'start_ts': os.popen('TZ=Asia/Shanghai date -u +%Y-%m-%dT%H:%M:%SZ').read().strip(),
}

os.makedirs('$EXP_DIR/run_data', exist_ok=True)
with open('$EXP_DIR/run_data/manifest.json', 'w') as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
print(f'Manifest: py_sha256={h_py[:16]} init_skill={h_init}')
"

# Warm S₀ cache (零 API: 复用 v2)
mkdir -p "$EXP_DIR/run_data"
if [ -f "$S0_CACHE" ]; then
    cp "$S0_CACHE" "$EXP_DIR/run_data/s0_cache.json"
    echo "S₀ cache: $(wc -c < "$S0_CACHE") bytes → run_data/s0_cache.json"
fi

# Run
cd "$V3_TREE/rl/train/verl1/skill_evolution"

python3 -u skill_evolver_math_e.py \
  --init_skill "$G4_SKILL" \
  --iters 5 --K 4 --eval_k 3 --train_n 18 \
  --n_parallel 4 \
  --facet_tree --expand --expand_candidates 2 \
  --global_inherit --dynamic_registry \
  --facet_adaptive --merge_prune \
  --pool_filter \
  --paired_rescore \
  --rescue_on_reject --veto_upper_bound --veto_skip_n1 \
  --facet_group_admit --subset_admit \
  --max_calls 150000 --wall_seconds 172800 \
  --out_dir "$EXP_DIR/run_data" \
  2>&1 | tee "$EXP_DIR/run.log"

EXIT_CODE=${PIPESTATUS[0]}
FINISH_TS=$(TZ=Asia/Shanghai date '+%F %T %Z')
echo "================================================"
echo "Run E v3 ended at $FINISH_TS with exit code $EXIT_CODE"
echo "Run dir: $EXP_DIR"
echo "================================================"
exit $EXIT_CODE

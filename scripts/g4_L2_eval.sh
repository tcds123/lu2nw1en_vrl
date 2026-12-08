#!/usr/bin/env bash
# ── G₄ L2 独立评估: cbab480ae4 vs S₀ on test=106, k=3 ──
# 冻结 G₄ 文本, 不反馈给 v3 搜索. 使用共享网关余量, 低并发.
# ⚠️ 付费 API — 已授权 L2 终端评估.
set -euo pipefail

LUNWEN_ROOT="/data/zhuldz/lunwen"
DT=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
EVAL_DIR="${LUNWEN_ROOT}/outputs/g4_L2_eval_${DT}"

G4_SKILL="${LUNWEN_ROOT}/outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/G4_canonical_for_v3_warm_restart.md"
S0_SKILL="/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
SPLIT_DIR="/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"

mkdir -p "$EVAL_DIR"

echo "================================================"
echo "G₄ L2 独立评估: cbab480ae4 vs S₀"
echo "test=106, k=3, shuffle_seed=0"
echo "Eval dir: $EVAL_DIR"
echo "Start: $(TZ=Asia/Shanghai date '+%F %T %Z')"
echo "================================================"

cd "$LUNWEN_ROOT"
source lunwen/bin/activate

export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['deepseek-v3.2']['api_key'])")
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-deepseek/v1"
export QWEN_CHAT_MODEL="/model/DeepSeek-V3.2"
export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="4096"
export QWEN_CHAT_TEMPERATURE="0.0"
export QWEN_CHAT_ENABLE_THINKING="false"
export QWEN_CHAT_TIMEOUT_SECONDS="120"
export QWEN_CHAT_MAX_RPM="28"
export QWEN_CHAT_BURST="2"

export PYTHONPATH="/data/zhuldz/skillopt:${LUNWEN_ROOT}/rl/train/verl1/skill_evolution:${PYTHONPATH:-}"

cd "${LUNWEN_ROOT}/rl/train/verl1/skill_evolution"

python3 -u -c "
import json, os, sys, time, hashlib

sys.path.insert(0, '/data/zhuldz/skillopt')
sys.path.insert(0, '.')

from tf_global_v2_math import (
    eval_paired, bootstrap_ci_lower, load_split, is_meta_item, md5
)
import budget_guard, gate_trace

EVAL_DIR = '$EVAL_DIR'
G4_SKILL = '$G4_SKILL'
S0_SKILL = '$S0_SKILL'
SPLIT_DIR = '/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42'
K = 3
SHUFFLE_SEED = 0

g4_text = open(G4_SKILL).read().strip()
s0_text = open(S0_SKILL).read().strip()
g4_hash = md5(g4_text)[:12]
s0_hash = md5(s0_text)[:12]

print(f'G₄ skill: {len(g4_text)} chars, md5={g4_hash}')
print(f'S₀ skill:  {len(s0_text)} chars, md5={s0_hash}')
assert g4_hash != s0_hash, 'G₄ and S₀ should differ'
print('G₄ ≠ S₀ (confirms v2 evolution produced real diff)')

# Load test items
test_items = load_split(SPLIT_DIR, 'test', shuffle_seed=SHUFFLE_SEED)
print(f'test set: {len(test_items)} items (shuffle_seed={SHUFFLE_SEED})')

# Budget guard: 独立评估, 不共享 v2/v3 budget
budget_guard.install(EVAL_DIR, max_calls=800, wall_seconds=21600, resume_from=None)
print(f'budget_guard: max_calls=800, wall=6h')

gate_trace.init(EVAL_DIR)

# L2: paired eval G₄ vs S₀
print(f'\\n=== L2: G₄ vs S₀, test={len(test_items)} (k={K}) ===')
mean_pass, mean_delta, n, per_item, base_per = eval_paired(
    test_items, g4_text, s0_text,
    stage='L2_G4_vs_S0', k=K, eval_deadline_s=5400)
ci = bootstrap_ci_lower(per_item)
print(f'L2: mean_pass={mean_pass:.4f} delta={mean_delta:+.4f} n={n} CI_lower={ci:+.4f}')

# Coverage verdict
_L2_MIN_COV = max(2, (len(test_items) + 1) // 2)
_L2_cov_ok = n >= _L2_MIN_COV
if not _L2_cov_ok:
    _L2_verdict = 'incomplete'
elif ci > 0:
    _L2_verdict = 'strong'
elif mean_delta > 0:
    _L2_verdict = 'medium'
else:
    _L2_verdict = 'weak'

print(f'L2 verdict: {_L2_verdict} (coverage={n}/{len(test_items)} >= {_L2_MIN_COV}? {_L2_cov_ok})')

# L3: meta/not_meta split
meta_items = [it for it in test_items if is_meta_item(it)]
nm_items = [it for it in test_items if not is_meta_item(it)]
print(f'L3 split: meta={len(meta_items)} not_meta={len(nm_items)}')

meta_deltas, nm_deltas = [], []
for qid, ds in per_item.items():
    it = next((it for it in test_items if str(it['id']) == qid), None)
    if it is None:
        continue
    if is_meta_item(it):
        meta_deltas.append(sum(ds)/len(ds))
    else:
        nm_deltas.append(sum(ds)/len(ds))

meta_mean = sum(meta_deltas)/len(meta_deltas) if meta_deltas else 0
nm_mean = sum(nm_deltas)/len(nm_deltas) if nm_deltas else 0
meta_ci = bootstrap_ci_lower({str(it['id']): per_item[str(it['id'])] for it in meta_items if str(it['id']) in per_item})
nm_ci = bootstrap_ci_lower({str(it['id']): per_item[str(it['id'])] for it in nm_items if str(it['id']) in per_item})

print(f'  meta    (n={len(meta_deltas)}): mean={meta_mean:+.4f} CI_lower={meta_ci:+.4f}')
print(f'  not_meta(n={len(nm_deltas)}):  mean={nm_mean:+.4f} CI_lower={nm_ci:+.4f}')

# Save
result = {
    'eval': 'L2_G4_vs_S0_independent',
    'G4_md5': g4_hash,
    'S0_md5': s0_hash,
    'test_n': len(test_items),
    'k': K,
    'shuffle_seed': SHUFFLE_SEED,
    'L2': {
        'mean_pass': round(mean_pass, 6),
        'delta': round(mean_delta, 6),
        'ci_lower': round(ci, 6),
        'n': n,
        'min_coverage': _L2_MIN_COV,
        'coverage_ok': _L2_cov_ok,
        'verdict': _L2_verdict,
    },
    'L3': {
        'meta': {'n': len(meta_deltas), 'mean': round(meta_mean, 6), 'ci_lower': round(meta_ci, 6)},
        'not_meta': {'n': len(nm_deltas), 'mean': round(nm_mean, 6), 'ci_lower': round(nm_ci, 6)},
    },
    'per_item_delta': {str(q): [round(float(x), 6) for x in vs] for q, vs in per_item.items()},
    'budget_final': budget_guard.status(),
}

out_path = os.path.join(EVAL_DIR, 'G4_L2_results.json')
json.dump(result, open(out_path, 'w'), indent=2, ensure_ascii=False)
print(f'\\nResults: {out_path}')
budget_guard.flush()
gate_trace.close()
print(f'Budget final: {budget_guard.status()}')
" 2>&1 | tee "$EVAL_DIR/L2_eval.log"

EXIT_CODE=${PIPESTATUS[0]}
echo "================================================"
echo "G₄ L2 eval ended at $(TZ=Asia/Shanghai date '+%F %T %Z'), exit=$EXIT_CODE"
echo "Results: $EVAL_DIR/"
echo "================================================"
exit $EXIT_CODE

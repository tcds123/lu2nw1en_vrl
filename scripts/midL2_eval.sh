#!/usr/bin/env bash
# ── v2 中间晋升 Skill L2 补评: G₁, G₃, LEAF1(89c7 TP叶), LEAF2(0c05 TP叶) vs S₀ ──
# 统一协议: test=106, k=3, shuffle_seed=0, eval_paired vs 原始 S₀, bootstrap CI, L3 meta/non-meta.
# 同模型 (DeepSeek-V3.2) / 同 evaluator (tf_global_v2_math) —— 与 G₄ L2 完全一致, 可比。
# 用法: bash scripts/midL2_eval.sh dry   # 0 API 校验身份/配置/成本
#       bash scripts/midL2_eval.sh run   # 真跑 (付费)
# 预算: 4 skill × (106×3 base + 106×3 cand) = 2,544 calls; 上限 guard 3000。
set -euo pipefail
LUNWEN_ROOT="/data/zhuldz/lunwen"
MODE="${1:-dry}"
DT=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
EVAL_DIR="${LUNWEN_ROOT}/outputs/livemath_midL2_eval_${DT}"
SKILL_DIR="${LUNWEN_ROOT}/outputs/livemath_midL2_20261209/skills"
S0_SKILL="/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
SPLIT_DIR="/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"

cd "$LUNWEN_ROOT"; source lunwen/bin/activate
if [ "$MODE" = "run" ]; then
  export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['deepseek-v3.2']['api_key'])")
fi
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

if [ "$MODE" = "dry" ]; then mkdir -p "$EVAL_DIR"; else mkdir -p "$EVAL_DIR"; fi

python3 -u -c "
import json, os, sys, hashlib
sys.path.insert(0, '/data/zhuldz/skillopt'); sys.path.insert(0, 'rl/train/verl1/skill_evolution')
from tf_global_v2_math import eval_paired, bootstrap_ci_lower, load_split, is_meta_item, md5

MODE='$MODE'; EVAL_DIR='$EVAL_DIR'; SKILL_DIR='$SKILL_DIR'; S0_SKILL='$S0_SKILL'
SPLIT_DIR='/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42'
K=3; SEED=0
TARGETS=[('G1','987b015dfc'),('G3','d60bba73bf'),('LEAF1_TP_iter1','89c7e17765'),('LEAF2_TP_iter2','0c05cbd8a8')]

s0_text=open(S0_SKILL).read().strip(); s0_hash=md5(s0_text)[:12]
test_items=load_split(SPLIT_DIR,'test',shuffle_seed=SEED)
meta_n=sum(1 for it in test_items if is_meta_item(it)); nm_n=len(test_items)-meta_n
est=len(TARGETS)*(len(test_items)*K*2)
print(f'S0 md5={s0_hash} ({len(s0_text)}c)  test={len(test_items)} (meta={meta_n}, non_meta={nm_n})  k={K}')
print(f'config: model={os.environ.get(\"QWEN_CHAT_MODEL\")} temp={os.environ.get(\"QWEN_CHAT_TEMPERATURE\")} thinking={os.environ.get(\"QWEN_CHAT_ENABLE_THINKING\")}')
print(f'est cost = {len(TARGETS)} x {len(test_items)} x {K} x 2 = {est} calls (guard 3000)')

# verify identities
sk={}
for name,h in TARGETS:
    p=os.path.join(SKILL_DIR,f'{name}_{h}.md')
    t=open(p).read().strip(); got=md5(t)[:10]
    assert got==h, f'{name}: expected {h} got {got}'
    assert got!=s0_hash, f'{name} equals S0!'
    sk[name]=(t,h); print(f'  {name:16s} {h} OK {len(t)}c != S0')
print('DRY: identities+config OK. Est', est, 'calls.')
if MODE!='run':
    print('DRY MODE — no API called.'); sys.exit(0)

import budget_guard, gate_trace
total=0; out={}
# NOTE: budget_guard.install() is IDEMPOTENT (no-op if already installed). Must
# uninstall() before each Skill so counters/ledger reset to that Skill's own dir,
# else all requests pile onto the first ledger and hit its max_calls (bug seen 2026-12-09).
# Per-Skill guard=1500: theoretical 636 (106*3*2) leaves room for retries; a 4-skill
# total cap is enforced by the user budget (<=3000 platform calls) + wall.
PER_SKILL_GUARD=1500
TOTAL_BUDGET=3000  # user-authorized platform cap; enforced by skipping Skills once exceeded
for name,h in TARGETS:
    t,_=sk[name]
    if total>=TOTAL_BUDGET:
        print(f'⛔ TOTAL_BUDGET {TOTAL_BUDGET} reached ({total}); skipping {name}', flush=True)
        out[name]={'error':f'skipped: total budget {total}>={TOTAL_BUDGET}'}; continue
    d=os.path.join(EVAL_DIR,name); os.makedirs(d,exist_ok=True)
    budget_guard.uninstall()
    budget_guard.install(d, max_calls=min(PER_SKILL_GUARD, TOTAL_BUDGET-total), wall_seconds=10800, resume_from=None)
    gate_trace.init(d)
    print(f'=== {name} {h} vs S0 ===', flush=True)
    try:
        mean_pass, mean_delta, n, per_item, base_per = eval_paired(
            test_items, t, s0_text, stage=f'L2_mid_{name}', k=K, eval_deadline_s=5400)
        ci=bootstrap_ci_lower(per_item)
        _min=max(2,(len(test_items)+1)//2); cov_ok=n>=_min
        verdict='incomplete' if not cov_ok else ('strong' if ci>0 else ('medium' if mean_delta>0 else 'weak'))
        meta_d=[]; nm_d=[]
        for qid,ds in per_item.items():
            it=next((it for it in test_items if str(it['id'])==qid),None)
            if it is None: continue
            (meta_d if is_meta_item(it) else nm_d).append(sum(ds)/len(ds))
        def _ci(ids):
            dd={str(it['id']):per_item[str(it['id'])] for it in ids if str(it['id']) in per_item}
            return bootstrap_ci_lower(dd) if dd else 0.0
        meta_ci=_ci([it for it in test_items if is_meta_item(it)]); nm_ci=_ci([it for it in test_items if not is_meta_item(it)])
        r={'skill':name,'md5':h,'chars':len(t),'test_n':len(test_items),'k':K,'shuffle_seed':SEED,
           'L2':{'mean_pass':round(mean_pass,6),'delta':round(mean_delta,6),'ci_lower':round(ci,6),'n':n,'coverage_ok':cov_ok,'verdict':verdict},
           'L3':{'meta':{'n':len(meta_d),'mean':round(sum(meta_d)/len(meta_d),6) if meta_d else 0,'ci_lower':round(meta_ci,6)},
                 'not_meta':{'n':len(nm_d),'mean':round(sum(nm_d)/len(nm_d),6) if nm_d else 0,'ci_lower':round(nm_ci,6)}},
           'per_item_delta':{str(q):[round(float(x),6) for x in vs] for q,vs in per_item.items()},
           'budget':budget_guard.status()}
        json.dump(r,open(os.path.join(d,f'{name}_L2_results.json'),'w'),indent=2,ensure_ascii=False)
        total+=r['budget']['n_requests']
        out[name]=r['L2']
        print(f'  {name}: pass={mean_pass:.4f} delta={mean_delta:+.4f} ciL={ci:+.4f} n={n} verdict={verdict}', flush=True)
    except Exception as e:
        print(f'  {name} FAILED: {e!r}', flush=True); out[name]={'error':repr(e)}
    budget_guard.flush(); gate_trace.close()

json.dump(out,open(os.path.join(EVAL_DIR,'SUMMARY.json'),'w'),indent=2,ensure_ascii=False)
print(f'TOTAL calls used={total}')
print(json.dumps(out,indent=1,ensure_ascii=False))
" 2>&1 | tee "$EVAL_DIR/eval.log"

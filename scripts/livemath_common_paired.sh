#!/usr/bin/env bash
# 裁决 12-09 第4条: 共同 S₀ 基线下的直接配对 — 5 个 skill 共用**同一批** S₀ 采样。
# 病根: 历史各 skill 的 paired eval 各自跑一批 S₀ (k=1), → 基线浮动 (identity 噪声 σ≈0.2) 混入净增益。
# 修法: 一次评 S₀ (k=3, 106 题 = 318 calls) + 各 skill (k=1 + k=3 各一遍, 逐题数据双向核实 k 效应)。
# 用法: bash scripts/livemath_common_paired.sh dry|run
# 预算: S₀ k3 318 + 5 skill×(106 k1 + 318 k3) ≈ 318 + 5×424 = 2438 calls。
set -euo pipefail
LUNWEN_ROOT="/data/zhuldz/lunwen"; MODE="${1:-dry}"
DT=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
EVAL_DIR="${LUNWEN_ROOT}/outputs/livemath_common_paired_${DT}"
SKILLS="${LUNWEN_ROOT}/outputs/livemath_midL2_20261209/skills"
G4_SKILL="${LUNWEN_ROOT}/outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/G4_canonical_for_v3_warm_restart.md"
S0_SKILL="/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md"
SPLIT_DIR="/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42"
cd "$LUNWEN_ROOT"; source lunwen/bin/activate
if [ "$MODE" = "run" ]; then
  export QWEN_CHAT_API_KEY=$(python3 -c "import yaml;print(yaml.safe_load(open('configs/models_aimp.local.yaml'))['providers']['deepseek-v3.2']['api_key'])")
fi
export QWEN_CHAT_BASE_URL="https://aimpapi.midea.com/t-aigc/aimp-deepseek/v1"
export QWEN_CHAT_MODEL="/model/DeepSeek-V3.2"; export QWEN_CHAT_AIGC_USER="zhuldz"
export QWEN_CHAT_MAX_TOKENS="4096"; export QWEN_CHAT_TEMPERATURE="0.0"
export QWEN_CHAT_ENABLE_THINKING="false"; export QWEN_CHAT_TIMEOUT_SECONDS="120"
export QWEN_CHAT_MAX_RPM="28"; export QWEN_CHAT_BURST="2"
export PYTHONPATH="/data/zhuldz/skillopt:${LUNWEN_ROOT}/rl/train/verl1/skill_evolution:${PYTHONPATH:-}"
mkdir -p "$EVAL_DIR"
export MODE EVAL_DIR
if true; then python3 -u scripts/livemath_common_paired_eval.py 2>&1 | tee "$EVAL_DIR/eval.log"; exit $?; fi
python3 -u -c "
import json, os, sys
sys.path.insert(0, '/data/zhuldz/skillopt'); sys.path.insert(0, 'rl/train/verl1/skill_evolution')
from tf_global_v2_math import eval_paired, bootstrap_ci_lower, load_split, is_meta_item, md5
MODE='$MODE'; D='$EVAL_DIR'; SK='$SKILLS'; G4='$G4_SKILL'
SPLIT='$SPLIT_DIR'; S0F='$S0_SKILL'
s0=open(S0F).read().strip(); s0h=md5(s0)[:12]
items=load_split(SPLIT,'test',shuffle_seed=0); N=len(items)
T=[('G1',os.path.join(SK,'G1_987b015dfc.md'),'987b015dfc'),('G3',os.path.join(SK,'G3_d60bba73bf.md'),'d60bba73bf'),
   ('LEAF1',os.path.join(SK,'LEAF1_TP_iter1_89c7e17765.md'),'89c7e17765'),('LEAF2',os.path.join(SK,'LEAF2_TP_iter2_0c05cbd8a8.md'),'0c05cbd8a8'),
   ('G4',G4,'cbab480ae4')]
print(f'S0 md5={s0h} test={N} mode={MODE}')
for n,p,h in T:
    t=open(p).read().strip(); got=md5(t)[:10]
    assert got==h, f'{n} expect {h} got {got}'
print('identities OK. est calls:', N*3 + len(T)*N*(1+3))
if MODE!='run': print('DRY — no API.'); sys.exit(0)
import budget_guard
from tf_global_v2_math import run_one
from concurrent.futures import ThreadPoolExecutor, as_completed
budget_guard.uninstall(); budget_guard.install(D, max_calls=4000, wall_seconds=21600)
def run_all(skill, tag, k):
    o={}
    def _w(it):
        try: return str(it['id']), run_one(it, skill, f'CM_{tag}', k)
        except Exception as e: return str(it['id']), {'id':it.get('id'),'pass_rate':None,'agent_ok':False,'n_error':1,'error_type':repr(e)[:80]}
    with ThreadPoolExecutor(max_workers=40) as ex:
        fu={ex.submit(_w, it): str(it['id']) for it in items}
        for f in as_completed(fu):
            q,r=f.result(); o[q]=(r['pass_rate'] if r.get('agent_ok') else None, r.get('n_error',0))
    return o
# 1) 共同 S₀ 基线 k=3 (候选与基线同一批 → 派生 d=0, run_one 即记录采样)。缓存已采样题 → 可断点续跑。
_pf=os.path.join(D,'s0_raw_k3.json'); _cache=json.load(open(_pf)) if os.path.exists(_pf) else {}
if not _cache:  # 新目录/崩溃残留 → 复用最近一次完成的共同 S₀ 采样 (裁决: 同一批 S₀ 基线)
    import glob
    _cands=sorted(glob.glob(os.path.join(os.path.dirname(D.rstrip('/')),'livemath_common_paired_*','s0_raw_k3.json')), key=os.path.getmtime)
    for _c in reversed(_cands):
        try:
            _o=json.load(open(_c))
            if len(_o)>=N and all(isinstance(v,(float,int)) or v is None for v in _o.values()):
                _cache=_o
                json.dump(_cache, open(_pf,'w'))
                print(f'reused common S₀ from {_c} ({len(_cache)} items)', flush=True); break
        except Exception: pass
# _cache[id] = [pr1, pr2, ...] 采样列表 或 float (k=3 均值); 缺失题跑满 3 pass 后落盘为 float (断点续跑, 消失即兼容乱写的 __skill__ 键)
for i in range(3):
    _need=[it for it in items if isinstance(_cache.get(str(it['id'])), list) and len(_cache[str(it['id'])])<=i]
    if not _need: continue
    o={}
    with ThreadPoolExecutor(max_workers=40) as ex:
        fu={ex.submit(run_one, it, s0, f's0_k3_{i}', 1): str(it['id']) for it in _need}
        for f in as_completed(fu):
            r=f.result(); o[str(r['id'])]=(r['pass_rate'] if r.get('agent_ok') else None, r.get('n_error',0))
    for q,(pr,e) in o.items(): _cache.setdefault(q,[]).append(pr)
    json.dump(_cache, open(_pf,'w'))   # 每 pass 落盘, 崩溃可续
for q in list(_cache):
    v=_cache[q]
    if isinstance(v,list) and len(v)>=3:
        _cache[q]=(sum(v)/3 if all(x is not None for x in v[:3]) else None)  # 落盘为均值 float
json.dump(_cache, open(_pf,'w'))
s0_cand={q:(v if isinstance(v,(float,int)) else None) for q,v in _cache.items()}
s0v=[v for v in s0_cand.values() if v is not None]
json.dump({q:round(v,4) for q,v in s0_cand.items()}, open(os.path.join(D,'s0_common_k3.json'),'w'), ensure_ascii=False)
out={'s0':{'k3_mean':round(sum(s0v)/len(s0v),4),'valid':len(s0v)},'skills':{}}
print(f'common S0 (k3 mean) = {out["s0"]["k3_mean"]:.4f} on {len(s0v)} valid', flush=True)
# 2) 各 skill: k=1 与 k=3 (同题; k=3 的 3 次是 fresh 采样非与 s0 共用)
for n,p,h in T:
    t=open(p).read().strip()
    assert len(t)>100, f'skill {n} read {len(t)} chars (loop var p shadowed by print?)'
    res={}
    for K_,tag in ((1,'k1'),(3,'k3')):
        r=run_all(t, f'{n}_{tag}', K_)
        ds={}; _miss=0
        for q,(pr,_) in r.items():
            if pr is None: continue
            if s0_cand.get(q) is None: _miss+=1; continue
            ds[q]=[pr - s0_cand[q]]
        print(f'DEBUG {n} {tag}: results={len(r)} matched={len(ds)} miss={_miss} sample_ids={list(r)[:2]} s0_sample={list(s0_cand)[:2]}', flush=True)
        if not ds: continue
        m=sum(v[0] for v in ds.values())/len(ds)
        res[tag]={'delta':round(m,4),'ciL':round(bootstrap_ci_lower(ds),4),'n':len(ds),
                  'per_item':{q:round(v[0],4) for q,v in ds.items()}}
        print(f'{n} {tag}: d={m:+.4f} (ciL {res[tag]["ciL"]:+.4f}) n={len(ds)}', flush=True)
    out['skills'][n]=res
assert len(out['skills'])==len(T), f'only {len(out["skills"])}/{len(T)} skills evaluated — refuse empty/partial SUMMARY'
json.dump(out, open(os.path.join(D,'SUMMARY.json'),'w'), ensure_ascii=False, indent=2)
print('budget', budget_guard.status())
" 2>&1 | tee "$EVAL_DIR/eval.log"

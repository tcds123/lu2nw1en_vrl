"""裁决 12-09 第4条: 共同 S₀ 基线下的直接配对 (standalone, 取代 heredoc)。

用同一批 S₀ (k=3, 106 test 题) 作唯一基线; 5 个 skill 各跑 k=1 / k=3,
逐题 d = cand − 同批 S₀ 均值。不据此反选最终 Skill (仅研究"选择机制")。

用法:
  EVAL_DIR=... MODE=run python3 -u scripts/livemath_common_paired_eval.py
  MODE=run 时若 EVAL_DIR 下无可用 s0_raw_k3.json, 会从同前缀最近完成目录复用。
"""
import glob
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, '/data/zhuldz/skillopt')
sys.path.insert(0, 'rl/train/verl1/skill_evolution')

from tf_global_v2_math import bootstrap_ci_lower, load_split, md5, run_one  # noqa: E402

LUNWEN = '/data/zhuldz/lunwen'
MODE = os.environ.get('MODE', 'dry')
D = os.environ['EVAL_DIR']
SK = os.path.join(LUNWEN, 'outputs/livemath_midL2_20261209/skills')
G4 = os.path.join(LUNWEN, 'outputs/b11_repair_20261204/runE_v2_protection_20261207_151726/G4_canonical_for_v3_warm_restart.md')
S0F = '/data/zhuldz/skillopt/skillopt/envs/livemathematicianbench/skills/initial.md'
SPLIT = '/data/zhuldz/skillopt/outputs/full_seed_0724/_generated_splits/livemathematicianbench_1-3-6_seed42'

s0 = open(S0F).read().strip()
s0h = md5(s0)[:12]
items = load_split(SPLIT, 'test', shuffle_seed=0)
N = len(items)
T = [('G1', os.path.join(SK, 'G1_987b015dfc.md'), '987b015dfc'),
     ('G3', os.path.join(SK, 'G3_d60bba73bf.md'), 'd60bba73bf'),
     ('LEAF1', os.path.join(SK, 'LEAF1_TP_iter1_89c7e17765.md'), '89c7e17765'),
     ('LEAF2', os.path.join(SK, 'LEAF2_TP_iter2_0c05cbd8a8.md'), '0c05cbd8a8'),
     ('G4', G4, 'cbab480ae4')]
print(f'S0 md5={s0h} test={N} mode={MODE}', flush=True)
for n, p, h in T:
    got = md5(open(p).read().strip())[:10]
    assert got == h, f'{n} expect {h} got {got}'
print('identities OK. est calls:', N * 3 + len(T) * N * (1 + 3), flush=True)
if MODE != 'run':
    print('DRY — no API.')
    sys.exit(0)

import budget_guard  # noqa: E402

budget_guard.uninstall()
budget_guard.install(D, max_calls=4000, wall_seconds=21600)


def run_all(skill, tag, k):
    o = {}

    def _w(it):
        try:
            return str(it['id']), run_one(it, skill, f'CM_{tag}', k)
        except Exception as e:  # noqa: BLE001
            return str(it['id']), {'id': it.get('id'), 'pass_rate': None, 'agent_ok': False,
                                   'n_error': 1, 'error_type': repr(e)[:80]}
    with ThreadPoolExecutor(max_workers=40) as ex:
        fu = {ex.submit(_w, it): str(it['id']) for it in items}
        for f in as_completed(fu):
            q, r = f.result()
            o[q] = (r['pass_rate'] if r.get('agent_ok') else None, r.get('n_error', 0))
    return o


# 1) 共同 S₀ k=3 — 缓存已采样的 pass, 逐 pass 落盘断点续跑。
_pf = os.path.join(D, 's0_raw_k3.json')
_cache = json.load(open(_pf)) if os.path.exists(_pf) else {}
if not _cache:  # 复用最近一次完成的共同 S₀ 采样 (裁决: 同一批 S₀ 基线)
    _cands = sorted(glob.glob(os.path.join(os.path.dirname(D.rstrip('/')),
                                           'livemath_common_paired_*', 's0_raw_k3.json')),
                    key=os.path.getmtime)
    for _c in reversed(_cands):
        try:
            _o = json.load(open(_c))
            if len(_o) >= N and all(isinstance(v, (float, int)) or v is None for v in _o.values()):
                _cache = _o
                json.dump(_cache, open(_pf, 'w'))
                print(f'reused common S₀ from {_c} ({len(_cache)} items)', flush=True)
                break
        except Exception:  # noqa: BLE001
            pass
for i in range(3):
    _need = [it for it in items
             if isinstance(_cache.get(str(it['id'])), list) and len(_cache[str(it['id'])]) <= i]
    if not _need:
        continue
    o = {}


    def _w0(it, _i=i):
        return run_one(it, s0, f's0_k3_{_i}', 1)

    with ThreadPoolExecutor(max_workers=40) as ex:
        fu = {ex.submit(_w0, it): str(it['id']) for it in _need}
        for f in as_completed(fu):
            r = f.result()
            o[str(r['id'])] = (r['pass_rate'] if r.get('agent_ok') else None, r.get('n_error', 0))
    for q, (pr, e) in o.items():
        _cache.setdefault(q, []).append(pr)
    json.dump(_cache, open(_pf, 'w'))
for q in list(_cache):
    v = _cache[q]
    if isinstance(v, list) and len(v) >= 3:
        _cache[q] = (sum(v[:3]) / 3 if all(x is not None for x in v[:3]) else None)
json.dump(_cache, open(_pf, 'w'))
s0_cand = {q: (v if isinstance(v, (float, int)) else None) for q, v in _cache.items()}
s0v = [v for v in s0_cand.values() if v is not None]
json.dump({q: round(v, 4) for q, v in s0_cand.items()},
          open(os.path.join(D, 's0_common_k3.json'), 'w'), ensure_ascii=False)
out = {'s0': {'k3_mean': round(sum(s0v) / len(s0v), 4), 'valid': len(s0v)}, 'skills': {}}
print(f'common S0 (k3 mean) = {out["s0"]["k3_mean"]:.4f} on {len(s0v)} valid', flush=True)

# 2) 各 skill: k=1 与 k=3 (k=3 的 3 次是 fresh 采样, 非与 s0 共用)
for n, p, h in T:
    t = open(p).read().strip()
    assert len(t) > 100, f'skill {n} read {len(t)} chars'
    res = {}
    for K_, tag in ((1, 'k1'), (3, 'k3')):
        try:
            r = run_all(t, f'{n}_{tag}', K_)
        except Exception:  # noqa: BLE001
            print(f'ERROR {n} {tag}:', flush=True)
            traceback.print_exc()
            raise
        ds = {}
        _miss = 0
        for q, (pr, _) in r.items():
            if pr is None:
                continue
            if s0_cand.get(q) is None:
                _miss += 1
                continue
            ds[q] = [pr - s0_cand[q]]
        print(f'DEBUG {n} {tag}: results={len(r)} matched={len(ds)} miss={_miss}', flush=True)
        if not ds:
            continue
        m = sum(v[0] for v in ds.values()) / len(ds)
        res[tag] = {'delta': round(m, 4), 'ciL': round(bootstrap_ci_lower(ds), 4), 'n': len(ds),
                    'per_item': {q: round(v[0], 4) for q, v in ds.items()}}
        print(f'{n} {tag}: d={m:+.4f} (ciL {res[tag]["ciL"]:+.4f}) n={len(ds)}', flush=True)
        json.dump({'s0': out['s0'], 'skills': out['skills'], 'partial': n}, open(os.path.join(D, 'SUMMARY.partial.json'), 'w'),
                  ensure_ascii=False, indent=2)
    out['skills'][n] = res
assert len(out['skills']) == len(T), f'only {len(out["skills"])}/{len(T)} — refuse partial SUMMARY'
json.dump(out, open(os.path.join(D, 'SUMMARY.json'), 'w'), ensure_ascii=False, indent=2)
print('budget', budget_guard.status())

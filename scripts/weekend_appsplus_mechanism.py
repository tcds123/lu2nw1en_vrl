
#!/usr/bin/env python3
"""Mechanism appendix for the APPS-Plus weekend: per-slice performance + class-Solution subset + reasoning-length stats.
Pure offline. Writes W/mechanism.md."""
from __future__ import annotations
import json, sqlite3, statistics, sys, time
from pathlib import Path
ROOT = Path('/data/zhuldz/lunwen'); W = ROOT / 'outputs/weekend_20261226/appsplus'
TEST_EVAL = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'

def lj(p, d=None):
    try: return json.loads(Path(p).read_text())
    except Exception: return d

def hmap(r):
    if not r: return {}
    return {str(q): int(v['hard']) for q, v in r['scores'].items() if isinstance(v, dict) and v.get('agent_ok') and not v.get('infra') and v.get('hard') in (0, 1)}

def main():
    test = json.loads((ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json').read_text())
    cs = {str(x['id']) for x in test if 'class Solution' in x['question']}
    ar_slices = {'mini241': lj(W/'mini241/AR1/result.json'), 'test1965': lj(W/'test1965/AR1/result.json'), 'test559rt': lj(W/'test559rt/AR1r/result.json')}
    ar = {}
    for k, r in ar_slices.items(): ar.update(hmap(r))
    hist = {a: hmap(lj(TEST_EVAL/f'result_{a}.json')) for a in ('s0','a0','a1','skillopt')}
    P = {}
    for p in ['verify241_parent/P/result.json','parent_control_1965/P/result.json','parent_control_559rt/Pr/result.json']:
        P.update(hmap(lj(W/p)))
    lines = ['# Mechanism appendix — APPS-Plus weekend', '', f'生成 {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}', '',
             '## 1. Per-slice accuracy (Test2765 split into Mini241 / 1965 / 559)', '',
             '| slice | n | AR1 | P | S0 | A0 | SkillOpt |', '|---|---|---|---|---|---|---|']
    devq = set(lj(ROOT/'outputs/stage5_mini_benchmark/mini_dev.json')['qids'])
    verq = set(lj(ROOT/'outputs/stage5_mini_benchmark/mini_verify.json')['qids'])
    allq = [str(x['id']) for x in test]
    slices = {'mini241': verq, 'test1965': set(allq)-devq-verq, 'test559rt': devq, 'all2765': set(allq)}
    for name, qs in slices.items():
        def acc(m):
            qq = [q for q in qs if q in m]
            return f'{sum(m[q] for q in qq)}/{len(qq)} ({100*sum(m[q] for q in qq)/max(1,len(qq)):.1f}%)' if qq else 'NA'
        lines.append(f'| {name} | {len(qs)} | {acc(ar)} | {acc(P)} | {acc(hist["s0"])} | {acc(hist["a0"])} | {acc(hist["skillopt"])} |')
    lines += ['', '## 2. class-Solution subset (260 items; diagnosis P0 = LeetCode-style I/O protocol)', '',
              '| arm | covered | hard pass | rate |', '|---|---|---|---|']
    for nm, m in [('AR1', ar), ('P', P), ('S0', hist['s0']), ('A0', hist['a0']), ('A1', hist['a1']), ('SkillOpt', hist['skillopt'])]:
        qq = [q for q in cs if q in m]
        h = sum(m[q] for q in qq)
        lines.append(f'| {nm} | {len(qq)}/260 | {h} | {100*h/max(1,len(qq)):.2f}% |')
    lines += ['', '## 3. AR1 vs P transitions on the frozen-verify (Mini241) and full test', '']
    if P:
        qq = [q for q in allq if q in ar and q in P]
        from collections import Counter
        c = Counter((ar[q], P[q]) for q in qq)
        cs_trans = Counter((ar[q] if q in ar else None, P[q] if q in P else None) for q in qq if q in cs)
        lines += [f'- covered by both: {len(qq)}; AR1-only pass {c[(1,0)]}, P-only pass {c[(0,1)]}, both {c[(1,1)]}, neither {c[(0,0)]}',
                  f'- class-Solution transitions (AR1,P): {dict(cs_trans)}']
        # non-class subset transitions
        ncs = [q for q in qq if q not in cs]
        c2 = Counter((ar[q], P[q]) for q in ncs)
        lines.append(f'- non-class-Solution: n={len(ncs)}; AR1-only {c2[(1,0)]}, P-only {c2[(0,1)]}, both {c2[(1,1)]}, neither {c2[(0,0)]}')
    lines += ['', '## 4. Reasoning length / truncation per slice (AR1r formal re-test on 559)', '']
    ij = W/'test559rt/AR1r/journal.sqlite'
    if ij.exists():
        con = sqlite3.connect(ij)
        cts = []; lens = 0; n = 0
        for (resp,) in con.execute("select response from calls where status='receipt'"):
            r = json.loads(resp); u = r.get('usage') or {}; cts.append(u.get('completion_tokens') or 0); n += 1
        lines.append(f'- test559rt AR1r: n={n}, mean completion tokens {statistics.mean(cts):.0f}, median {statistics.median(cts):.0f}, max {max(cts)}')
    if (W/'test1965/AR1/journal.sqlite').exists():
        con = sqlite3.connect(W/'test1965/AR1/journal.sqlite')
        cts = []
        for (resp,) in con.execute("select response from calls where status='receipt'"):
            r = json.loads(resp); cts.append((r.get('usage') or {}).get('completion_tokens') or 0)
        lines.append(f'- test1965 AR1: n={len(cts)}, mean completion tokens {statistics.mean(cts):.0f}, median {statistics.median(cts):.0f}, max {max(cts)}')
    (W/'mechanism.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:40]))

if __name__ == '__main__':
    main()

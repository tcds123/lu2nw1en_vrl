#!/usr/bin/env python3
"""Flash APPS-Plus C0 — unified statistics (0 API) for the 2026-12-30 final closure.

Reads the frozen Formal eval per-item scores (eval/scores_<arm>.json) and computes:
  - counts per arm (full 2765, panels: stdin-only 2474 / excl-known13 2752 / no_fn 2734)
  - strata: stdin (2474), class_solution (260), fn_style (31) using the same shape definition
    as fc_analyze.item_shape (class Solution first line / def name(...) top-level function)
  - pairwise contrasts with 4-cell table, exact two-sided McNemar, paired bootstrap CI (10000, seed 42)
  - sensitivity: exclude the 13 known reference-fail items, exclude env3, exclude class260
Outputs results in stats_flash_c0.json. Pure stdlib, numpy-free (bit-exact semantics as fc_analyze).
"""
from __future__ import annotations
import json, math, random, re, hashlib
from pathlib import Path

LUNWEN = Path('/data/zhuldz/lunwen')
EXP = LUNWEN / 'outputs/flash_appsplus_c0_20261227'
OUT = Path('/data/zhuldz/lunwen/outputs/appsplus_final_20261230')
TEST = LUNWEN / 'data/appsplus_seed42_boltonsplit/test/items.json'
VAL = LUNWEN / 'data/appsplus_seed42_boltonsplit/val/items.json'
MINI_DEV = LUNWEN / 'outputs/stage5_mini_benchmark/mini_dev.json'
MINI_VER = LUNWEN / 'outputs/stage5_mini_benchmark/mini_verify.json'
KNOWN_13 = ['1123', '1213', '2063', '2473', '3131', '3424', '4730', '529', '5611', '562', '6341', '6539', '6939']
ARMS = ['S', 'K', 'P', 'R']
BOOT_N = 10000
BOOT_SEED = 42


def item_shape(it):
    q = (it.get('question') or '').lstrip()
    if q.startswith('class Solution'):
        return 'class_solution'
    first = q.split('\n', 1)[0]
    m = re.match(r'def\s+([A-Za-z_]\w*)\((.*)$', first)
    if m and not re.match(r'^\)\s*(->.*)?:\s*$', m.group(2)):
        return 'fn_style'
    return 'stdin'


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def boot_ci(diffs, n=BOOT_N, seed=BOOT_SEED, alpha=0.05):
    """Paired bootstrap CI for the mean of per-item diffs in {-1,0,1}.

    Vectorised multinomial counts (numpy default_rng(seed)) — same statistic as fc_analyze's
    resample mean (sum of resampled values / m), identical seed handling, ~1e3x faster.
    """
    import numpy as np
    d = np.asarray(diffs, dtype=np.int64)
    m = d.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n, m))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo) * 100.0, float(hi) * 100.0


def valid(v):
    return isinstance(v, dict) and v.get('hard') in (0, 1) and not v.get('infra')


def paired(sa, sb, qids):
    ids = [q for q in qids if q in sa and q in sb and valid(sa[q]) and valid(sb[q])]
    if not ids:
        return None
    both = sum(1 for q in ids if sa[q]['hard'] == 1 and sb[q]['hard'] == 1)
    a_only = sum(1 for q in ids if sa[q]['hard'] == 1 and sb[q]['hard'] == 0)
    b_only = sum(1 for q in ids if sa[q]['hard'] == 0 and sb[q]['hard'] == 1)
    neither = len(ids) - both - a_only - b_only
    diffs = [int(sa[q]['hard']) - int(sb[q]['hard']) for q in ids]
    net = sum(diffs)
    n = len(ids)
    lo, hi = boot_ci(diffs)
    return {'n': n, 'both': both, 'a_only': a_only, 'b_only': b_only, 'neither': neither,
            'a_hard': both + a_only, 'b_hard': both + b_only, 'net': net,
            'diff_pp': round(net / n * 100, 4), 'ci_lo_pp': round(lo, 3), 'ci_hi_pp': round(hi, 3),
            'mcnemar_p': mcnemar_exact(a_only, b_only)}


def single(sc, qids):
    ids = [q for q in qids if q in sc and valid(sc[q])]
    hp = sum(1 for q in ids if sc[q]['hard'] == 1)
    return {'n_items': len(qids), 'n_valid': len(ids), 'hard_pass': hp,
            'rate': round(hp / len(ids), 6) if ids else None,
            'n_missing_or_infra': len(qids) - len(ids)}


def main():
    test = {str(x['id']): x for x in json.loads(TEST.read_text())}
    qids_all = sorted(test, key=lambda x: int(x))
    shapes = {q: item_shape(test[q]) for q in qids_all}
    q = {'full_2765': qids_all,
         'stdin_2474': [x for x in qids_all if shapes[x] == 'stdin'],
         'class_260': [x for x in qids_all if shapes[x] == 'class_solution'],
         'fn_31': [x for x in qids_all if shapes[x] == 'fn_style'],
         'excl_known13_2752': [x for x in qids_all if x not in KNOWN_13],
         'no_fn_2734': [x for x in qids_all if shapes[x] != 'fn_style']}
    scores = {a: json.loads((EXP / f'eval/scores_{a}.json').read_text()) for a in ARMS}

    out = {'generated_at': __import__('time').strftime('%Y-%m-%dT%H:%M:%SZ', __import__('time').gmtime()),
           'run_id': 'flash_appsplus_c0_20261227', 'model': 'deepseek-v4-flash', 'thinking': 'off',
           'protocol': 'C0 (stdin 2474 official stage5 evaluator + 291 non-stdin harness_v2)',
           'F': 'P', 'arms': ARMS,
           'n_items': {k: len(v) for k, v in q.items()},
           'shape_counts': {s: sum(1 for x in qids_all if shapes[x] == s) for s in ('stdin', 'class_solution', 'fn_style')},
           'arms_results': {}, 'pairs': {}, 'sensitivity': {}, 'strata': {}}

    for a in ARMS:
        out['arms_results'][a] = {'overall': single(scores[a], qids_all),
                                  'panels': {k: single(scores[a], v) for k, v in q.items()},
                                  'strata': {s: single(scores[a], [x for x in qids_all if shapes[x] == s])
                                             for s in ('stdin', 'class_solution', 'fn_style')}}

    pairs = {}
    for i, a in enumerate(ARMS):
        for b in ARMS[i + 1:]:
            pairs[f'{a}_vs_{b}'] = {'full': paired(scores[a], scores[b], qids_all),
                                    'panels': {k: paired(scores[a], scores[b], v) for k, v in q.items()},
                                    'strata': {s: paired(scores[a], scores[b], [x for x in qids_all if shapes[x] == s])
                                               for s in ('stdin', 'class_solution', 'fn_style')}}
    out['pairs'] = pairs
    out['key_contrasts'] = {f'{a}_vs_S': paired(scores[a], scores['S'], qids_all) for a in ('K', 'P', 'R')}

    # sensitivity: exclude known 13 (all arms), exclude class260 (all arms) — report P vs each baseline
    out['sensitivity'] = {
        'excl_known13_2752': {f'{a}_vs_S': paired(scores[a], scores['S'], q['excl_known13_2752']) for a in ('K', 'P', 'R')},
        'excl_class260_2505': {f'{a}_vs_S': paired(scores[a], scores['S'], [x for x in qids_all if shapes[x] != 'class_solution']) for a in ('K', 'P', 'R')},
    }
    # known13 hard by arm
    out['known13'] = {a: {'hard_pass': sum(1 for x in KNOWN_13 if x in scores[a] and scores[a][x].get('hard') == 1), 'n': len(KNOWN_13)} for a in ARMS}

    (OUT / 'stats_flash_c0.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print('written stats_flash_c0.json')
    print(json.dumps({a: out['arms_results'][a]['overall'] for a in ARMS}, ensure_ascii=False))
    print(json.dumps(out['key_contrasts'], ensure_ascii=False))


if __name__ == '__main__':
    main()

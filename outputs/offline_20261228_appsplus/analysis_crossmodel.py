#!/usr/bin/env python3
"""Cross-model analysis (0 API calls): Flash / Pro (LiveMathBench K=3) vs GLM (APPS-Plus K=1).

Sections
  X1 accuracy table per panel
  X2 truncation decomposition: em = P(not truncated) * P(correct | not truncated)
  X3 option-permutation invariance: agreement between the two independent test106 runs
     (unified_eval vs unified_eval_off) per question -> estimate of repeat-sampling noise
  X4 repeat-sampling noise: phi / majority consistency of K=3 samples; probability two
     independent evaluations of the same skill disagree on a question
  X5 complementarity vs repeat-sampling: oracle union across skills in Flash panels vs
     oracle union across repeated samples of the same skill vs oracle union across models
  X6 differentiability: how much of the skill (Evolver / SkillOpt) gain is on Meta items
  Writes results_crossmodel.json
"""
import json, math, sys
from pathlib import Path
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crossmodel_data as C

RNG_SEED = 42
FT = C.FT
META_TEST = set(str(x) for x in json.load(open(FT / 'meta_set.json')))


def boot_diff(d, n_boot=10000, seed=RNG_SEED):
    """d: dict q->value; bootstrap mean CI (pp)."""
    v = np.array(list(d.values()), dtype=float)
    if len(v) == 0: return (float('nan'), float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return v.mean(), lo, hi


def per_q_em(rows):
    d = {}
    for r in rows:
        d.setdefault(str(r['id']), []).append(float(r['em']))
    return {q: float(np.mean(v)) for q, v in d.items()}, {q: [bool(x > 0) for x in v] for q, v in d.items()}


def main():
    s = C.samples()
    res = {}
    # X1 accuracy
    tab = {}
    for panel, arms in s.items():
        for a, d in arms.items():
            tm = C.task_means(d)
            tab[f'{panel}|{a}'] = {'n': len(tm), 'mean_pass': sum(tm.values()) / len(tm), 'any_pass': sum(1 for v in tm.values() if v > 0) / len(tm)}
    res['shrink'] = tab

    # X2 truncation decomposition
    res['truncation'] = {}
    for panel, arms in s.items():
        if 'off' in panel: continue
        for a, rel in C.FILES[panel].items():
            rows = [json.loads(l) for l in open(FT / rel) if l.strip()]
            tr = sum(1 for r in rows if r.get('truncated'))
            em_nt = np.mean([r['em'] for r in rows if not r.get('truncated')]) if len(rows) > tr else float('nan')
            em_t = np.mean([r['em'] for r in rows if r.get('truncated')]) if tr else float('nan')
            res['truncation'][f'{panel}|{a}'] = {'n': len(rows), 'n_trunc': tr, 'trunc_rate': tr / len(rows), 'em_overall': float(np.mean([r['em'] for r in rows])),
                                                   'em_non_trunc': float(em_nt), 'em_trunc': float(em_t) if tr else None,
                                                   'mean_completion_tokens': float(np.mean([r.get('completion_tokens', 0) for r in rows]))}

    # X2b decomposition of SkillOpt - S0 / Evolver - S0 for flash106
    def files_rows(panel, a):
        return [json.loads(l) for l in open(FT / C.FILES[panel][a]) if l.strip()]
    dec = {}
    for base, cand in [('S0', 'SkillOpt'), ('S0', 'Evolver'), ('Evolver', 'SkillOpt'), ('SkillOpt', 'R')]:
        rb = files_rows('flash106', base); rc = files_rows('flash106', cand)
        pb = np.mean([r['em'] for r in rb]); pc = np.mean([r['em'] for r in rc])
        tb = 1 - np.mean([r['truncated'] for r in rb]); tc = 1 - np.mean([r['truncated'] for r in rc])
        ab = np.mean([r['em'] for r in rb if not r['truncated']]); ac = np.mean([r['em'] for r in rc if not r['truncated']])
        dec[f'{cand}-{base}'] = {'em_diff': pc - pb, 'trunc_part': (tc - tb) * (ab + ac) / 2, 'acc_part': (pb / tb if tb else 0) * 0 + (tc + tb) / 2 * (ac - ab)}
    res['truncation_decomposition_flash106'] = dec

    # X3 option-permutation invariance: unified_eval (shuffle on) vs unified_eval_off (thinking off?? check)
    inv = {}
    u = s['flash106']; o = s['flash106_off']
    for a in ['S0', 'SkillOpt', 'Evolver']:
        au = C.task_any(u[a]); ao = C.task_any(o[a])
        qs = sorted(set(au) & set(ao))
        agree = sum(1 for q in qs if au[q] == ao[q]) / len(qs)
        mu = C.task_means(u[a]); mo = C.task_means(o[a])
        corr = float(np.corrcoef([mu[q] for q in qs], [mo[q] for q in qs])[0, 1])
        inv[a] = {'n': len(qs), 'any_agree': agree, 'mean_corr': corr, 'mean_on': float(np.mean([mu[q] for q in qs])), 'mean_off': float(np.mean([mo[q] for q in qs]))}
    res['two_run_agreement_test106_on_vs_off'] = inv

    # X4 repeat-sampling noise for Flash/Pro K=3
    noise = {}
    for panel, arms in s.items():
        if 'off' in panel or '16k' in panel or '64k' in panel: continue
        for a, d in arms.items():
            # question-level reliability: split-half (sample 0 vs mean of 1,2) correlation of em
            qs = sorted(d)
            e0 = np.array([d[q].get(0, np.nan) for q in qs]); e12 = np.array([np.nanmean([d[q].get(1, np.nan), d[q].get(2, np.nan)]) for q in qs])
            excl0 = np.mean(e12)
            # P(sample 0 correct), P(sample 1 correct | sample 0 correct)
            p0 = e0.mean(); p1_given = np.nanmean(e12[e0 == 1]); p1_given_fail = np.nanmean(e12[e0 == 0])
            # majority-label consistency: P(two-sample label agreement)
            any1 = np.array([max(v.values()) > 0 for v in d.values()])
            noise[f'{panel}|{a}'] = {'mean': float(np.mean(list(C.task_means(d).values()))), 'P_pass_sample0': float(p0),
                                       'P_pass_other_samples|sample0_pass': float(p1_given) if not np.isnan(p1_given) else None,
                                       'P_pass_other_samples|sample0_fail': float(p1_given_fail) if not np.isnan(p1_given_fail) else None,
                                       'any_pass_rate': float(any1.mean()), 'excl0_mean': float(excl0)}
    res['repeat_sampling_flash_pro'] = noise

    # X5 complementarity: oracle union across skills vs across samples
    comp = {}
    f = s['flash106']; p = s['pro106']
    def union_skills(arms, names):
        qs = sorted(set.intersection(*[set(arms[n]) for n in names]))
        any_ = sum(1 for q in qs if any(max(arms[n][q].values()) > 0 for n in names))
        return {'k': len(names), 'n': len(qs), 'oracle_any': any_ / len(qs), 'max_single': max(sum(C.task_means(arms[n]).values()) / len(qs) for n in names),
                'singles': {n: sum(C.task_means(arms[n]).values()) / len(qs) for n in names}}
    comp['flash106_skills(S0,SkillOpt,Evolver,R)'] = union_skills(f, ['S0', 'SkillOpt', 'Evolver', 'R'])
    comp['flash106_skills(S0,SkillOpt,Evolver)'] = union_skills(f, ['S0', 'SkillOpt', 'Evolver'])
    comp['pro106_skills(S0,SkillOpt)'] = union_skills(p, ['S0', 'SkillOpt'])
    # same-skill repeated-sampling oracle: 1,2,3 copies of SkillOpt (independent, within skill)
    for panel, arms, names in [('flash106', f, ['S0', 'SkillOpt', 'Evolver']), ('pro106', p, ['S0', 'SkillOpt'])]:
        for n in names:
            d = arms[n]; qs = sorted(d)
            for k in (1, 2, 3):
                anyk = sum(1 for q in qs if any(list(d[q].values())[:k])) / len(qs)
                comp[f'{panel}|{n}|k={k}_samples'] = anyk
    # cross-model skill transfer: Pro SkillOpt vs Flash SkillOpt on same 106 qids (different model though)
    qs = sorted(set(f['SkillOpt']) & set(p['SkillOpt']))
    fa = {q: max(f['SkillOpt'][q].values()) > 0 for q in qs}; pa = {q: max(p['SkillOpt'][q].values()) > 0 for q in qs}
    comp['flash_vs_pro_same_skill_test106'] = {'n': len(qs), 'flash_any': sum(fa.values()) / len(qs), 'pro_any': sum(pa.values()) / len(qs),
                                                  'oracle_any': sum(1 for q in qs if fa[q] or pa[q]) / len(qs), 'both_any': sum(1 for q in qs if fa[q] and pa[q]) / len(qs)}
    res['complementarity'] = comp

    # X6 Meta vs Normal
    meta = {}
    for panel, arms in s.items():
        for a, d in arms.items():
            tm = C.task_means(d)
            m = [tm[q] for q in tm if q in META_TEST]; nn = [tm[q] for q in tm if q not in META_TEST]
            meta[f'{panel}|{a}'] = {'meta_n': len(m), 'meta_mean': float(np.mean(m)) if m else None, 'normal_mean': float(np.mean(nn)) if nn else None,
                                     'meta_any': float(np.mean([max(d[q].values()) > 0 for q in d if q in META_TEST])) if m else None,
                                     'normal_any': float(np.mean([max(d[q].values()) > 0 for q in d if q not in META_TEST])) if nn else None}
    res['meta_vs_normal'] = meta
    (HERE / 'results_crossmodel.json').write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print('==', k)
        for kk, vv in v.items():
            print('  ', kk, json.dumps(vv) if not isinstance(vv, (int, float)) else round(vv, 4))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Cross-model panels (0 API calls) from existing Flash / Pro / GLM evaluation files.

Panels:
  glm_dev559 : 559 formal-dev qids (mini_dev) solved with the GLM K=1 pipeline by
               AGENT-A EVOLVED SKILLS ONLY (S0, A0, A1, A0fix R1 (P), A0fix-Ext R3,
               A2, A0fix-AR1 dev + AR1/P formal re-test) + baselines
               (S0/A0/SkillOpt formal test on the same 559 qids).
  flash106   : LiveMathBench test106, Flash thinking ON, k=3 (mean em) with skills
               S0, Evolver (a650639f), SkillOpt (b6e74a10), R (exploratory).
  pro106     : same 106 qids, Pro thinking OFF, k=3, S0 and SkillOpt.
  flash53    : Val53, Flash thinking ON, k=3, Evolver parent, SkillOpt P, AR1, AR2, R.
"""
import json, collections
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
FT = ROOT / 'outputs/flash_thinking_study_20261216'


def load_samples(rel):
    d = collections.defaultdict(dict)
    for l in open(FT / rel):
        r = json.loads(l)
        if not l.strip():
            continue
        d[str(r['id'])][int(r.get('sample_idx', len(d[str(r['id'])])))] = float(r.get('em', 0.0))
    return d


def load_samples_raw(rel):
    rows = []
    for l in open(FT / rel):
        if l.strip():
            rows.append(json.loads(l))
    return rows


import glob, os


def _file(rel):
    return sorted(glob.glob(str(FT / rel)))


FILES = {
    'flash106': {
        'S0': 'unified_eval/S0_32768.jsonl.samples.jsonl',
        'Evolver': 'unified_eval/Evolver_32768.jsonl.samples.jsonl',
        'SkillOpt': 'unified_eval/SkillOpt_32768.jsonl.samples.jsonl',
        'R': 'evolve_v2/R_test106_32768.jsonl.samples.jsonl',
    },
    'pro106': {
        'S0': 'pro_3arm/S0_32768.jsonl.samples.jsonl',
        'SkillOpt': 'pro_3arm/SkillOpt_32768.jsonl.samples.jsonl',
    },
    'flash53': {
        'EvolverParent': 'evolve_v2/EvolverParent_val53_32768.jsonl.samples.jsonl',
        'P_SkillOpt': 'evolve_v2/P_val53_32768.jsonl.samples.jsonl',
        'AR1': 'evolve_v2/AR1_val53_32768.jsonl.samples.jsonl',
        'AR2': 'evolve_v2/AR2_val53_32768.jsonl.samples.jsonl',
        'R': 'evolve_v2/R_val53_32768.jsonl.samples.jsonl',
    },
    'flash106_off': {
        'S0': 'unified_eval_off/S0_32768.jsonl.samples.jsonl',
        'Evolver': 'unified_eval_off/Evolver_32768.jsonl.samples.jsonl',
        'SkillOpt': 'unified_eval_off/SkillOpt_32768.jsonl.samples.jsonl',
    },
    'flash106_16k': {
        'S0': 'unified_eval/S0_16384.jsonl.samples.jsonl',
        'Evolver': 'unified_eval/Evolver_16384.jsonl.samples.jsonl',
        'SkillOpt': 'unified_eval/SkillOpt_16384.jsonl.samples.jsonl',
    },
    'flash106_64k': {
        'S0': 'unified_eval/S0_65536.jsonl.samples.jsonl',
        'Evolver': 'unified_eval/Evolver_65536.jsonl.samples.jsonl',
        'SkillOpt': 'unified_eval/SkillOpt_65536.jsonl.samples.jsonl',
    },
}


def samples():
    out = {}
    for panel, arms in FILES.items():
        out[panel] = {}
        for a, rel in arms.items():
            out[panel][a] = load_samples(rel)
    return out


def task_means(d):
    """per qid mean em over k samples"""
    return {q: sum(v.values()) / len(v) for q, v in d.items()}


def task_any(d):
    return {q: float(max(v.values()) > 0) for q, v in d.items()}


if __name__ == '__main__':
    s = samples()
    for p, arms in s.items():
        for a, d in arms.items():
            tm = task_means(d)
            print(p, a, len(d), '%.4f' % (sum(tm.values()) / len(tm)), 'k', sorted(set(len(v) for v in d.values())))

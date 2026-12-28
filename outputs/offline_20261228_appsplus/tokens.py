#!/usr/bin/env python3
"""Per-arm completion-token / finish-reason stats (0 API calls) -> data/token_usage.csv"""
import sqlite3, json, csv, collections
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
OUT = ROOT / 'outputs/offline_20261228_appsplus'
W = ROOT / 'outputs/weekend_20261226/appsplus'
FE = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'

SOURCES = [
    ('glm_s0_test2765', 's0', 'test2765', FE / 'journal_s0.sqlite'),
    ('glm_a0_test2765', 'a0', 'test2765', FE / 'journal_a0.sqlite'),
    ('glm_a1_test2765', 'a1', 'test2765', FE / 'journal_a1.sqlite'),
    ('glm_skillopt_test2765', 'skillopt', 'test2765', FE / 'journal_skillopt.sqlite'),
    ('glm_P_test1965', 'P', 'test1965', W / 'parent_control_1965/P/journal.sqlite'),
    ('glm_P_rt559', 'P', 'test559rt', W / 'parent_control_559rt/Pr/journal.sqlite'),
    ('glm_P_verify241', 'P', 'mini241', W / 'verify241_parent/P/journal.sqlite'),
    ('glm_AR1_test1965', 'AR1', 'test1965', W / 'test1965/AR1/journal.sqlite'),
    ('glm_AR1_rt559', 'AR1', 'test559rt', W / 'test559rt/AR1r/journal.sqlite'),
    ('glm_AR1_dev559(weekend)', 'AR1', 'mini_dev', W / 'mini559/AR1/journal.sqlite'),
    ('glm_AR1_verify241', 'AR1', 'mini241', W / 'mini241/AR1/journal.sqlite'),
    ('glm_AR1_gate337', 'AR1', 'gate337', W / 'gate/journal.sqlite'),
    ('glm_P_dev559(hist)', 'P', 'mini_dev', ROOT / 'outputs/stage5_a2_main_v1/mini_eval/A0fix_dev/journal.sqlite'),
    ('glm_EXT_dev559', 'EXT(R3)', 'mini_dev', ROOT / 'outputs/stage5_a2_ext_v1/mini_eval/A0fix_ext_dev/journal.sqlite'),
    ('glm_A2_dev559', 'A2', 'mini_dev', ROOT / 'outputs/stage5_a2_main_v1/mini_eval/A2_dev/journal.sqlite'),
]


def stats(tokens, fin):
    tokens = sorted(tokens)
    n = len(tokens)
    if n == 0:
        return {}
    return {'n': n, 'mean': round(sum(tokens) / n, 1), 'median': tokens[n // 2],
            'p90': tokens[int(0.9 * (n - 1))], 'max': tokens[-1],
            'n_length': fin.get('length', 0), 'length_rate': round(fin.get('length', 0) / n, 4)}


def main():
    rows = []
    for name, arm, split, db in SOURCES:
        if not Path(db).exists():
            print('missing', db); continue
        con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        tok, fin = [], collections.Counter()
        for id_, resp in con.execute("select id, response from calls where status='receipt'"):
            r = json.loads(resp)
            u = r.get('usage') or {}
            tok.append(int(u.get('completion_tokens') or 0)); fin[r.get('finish_reason')] += 1
        st = stats(tok, fin)
        st.update({'arm': name, 'skill': arm, 'split': split, 'total_completion_tokens': sum(tok)})
        rows.append(st)
    # Flash/Pro K=3 samples
    FT = ROOT / 'outputs/flash_thinking_study_20261216'
    for name, arm, rel in [
        ('flash_s0_test106', 'S0', 'unified_eval/S0_32768.jsonl.samples.jsonl'),
        ('flash_evolver_test106', 'Evolver', 'unified_eval/Evolver_32768.jsonl.samples.jsonl'),
        ('flash_skillopt_test106', 'SkillOpt', 'unified_eval/SkillOpt_32768.jsonl.samples.jsonl'),
        ('flash_R_test106', 'R', 'evolve_v2/R_test106_32768.jsonl.samples.jsonl'),
        ('pro_s0_test106', 'S0', 'pro_3arm/S0_32768.jsonl.samples.jsonl'),
        ('pro_skillopt_test106', 'SkillOpt', 'pro_3arm/SkillOpt_32768.jsonl.samples.jsonl'),
    ]:
        tok, fin = [], collections.Counter()
        for l in open(FT / rel):
            if not l.strip(): continue
            r = json.loads(l)
            tok.append(int(r.get('completion_tokens') or 0)); fin[r.get('finish_reason')] += 1
        st = stats(tok, fin); st.update({'arm': name, 'skill': arm, 'split': 'test106(k=3)', 'total_completion_tokens': sum(tok)})
        rows.append(st)
    keys = ['arm', 'skill', 'split', 'n', 'mean', 'median', 'p90', 'max', 'n_length', 'length_rate', 'total_completion_tokens']
    with open(OUT / 'data/token_usage.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, '') for k in keys})
    for r in rows:
        print(f"{r['arm']:28s} n={r['n']:5d} mean={r['mean']:7.0f} med={r['median']:5d} p90={r['p90']:6d} len={r['n_length']:3d} ({r['length_rate']*100:.1f}%)")


if __name__ == '__main__':
    main()

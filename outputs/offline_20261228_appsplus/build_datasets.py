#!/usr/bin/env python3
"""Build per-question offline datasets (0 API calls) for the 2026-12-28 offline study.

Outputs (in outputs/offline_20261228_appsplus/data/):
  test2765_arms.csv   : qid, is_class, is_fn, is_stdin, n_cases, difficulty, hard per arm
  eval_glm_dev.csv    : four GLM K=1 arms on the 559 formal-dev set (+retest of AR1/P)
  gate337.csv         : S0/P/AR1 on Gate337
  eval_559_arms.csv   : GLM K=1 (AR1 formal test, P formal test) vs Flash/Pro skills K=3
                        on the 559 formal-dev set (both solved with the same GLM pipeline
                        when available; skill files otherwise)
  eval_106_arms.csv   : Flash(think ON) / Pro(think OFF) SkillOpt vs Evolver K=3 on test106
  eval_53_arms.csv    : Flash K=3 val53 arms (Evolver parent, P, AR1, AR2, R)
  token_usage.csv     : per-arm completion-token / finish_reason stats from journals
"""
import json, sqlite3, glob, os, sys, csv, re
from pathlib import Path

ROOT = Path('/data/zhuldz/lunwen')
OUT = ROOT / 'outputs/offline_20261228_appsplus'
DATA = OUT / 'data'
DATA.mkdir(parents=True, exist_ok=True)
W = ROOT / 'outputs/weekend_20261226/appsplus'
FE = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'
FT = ROOT / 'outputs/flash_thinking_study_20261216'


def load_items(split):
    return {str(x['id']): x for x in json.loads((ROOT / f'data/appsplus_seed42_boltonsplit/{split}/items.json').read_text())}


def kind(it):
    q = it['question'].lstrip()
    if q.startswith('class Solution'):
        return 'class_solution'
    first = q.split('\n', 1)[0]
    m = re.match(r'def\s+([A-Za-z_]\w*)\((.*)$', first)
    if m and not re.match(r'^\)\s*(->.*)?:\s*$', m.group(2)):
        return 'fn_style'
    return 'stdin'


def hard_from_scores(scores):
    out = {}
    for q, v in (scores or {}).items():
        if isinstance(v, dict):
            if v.get('agent_ok') and not v.get('infra') and v.get('hard') in (0, 1):
                out[str(q)] = int(v['hard'])
        elif v in (0, 1):
            out[str(q)] = int(v)
    return out


def result_scores(p):
    d = json.loads(Path(p).read_text())
    return d.get('scores', d) if isinstance(d, dict) else d


ARMS_TEST = {
    's0': FE / 'result_s0.json',
    'a0': FE / 'result_a0.json',
    'a1': FE / 'result_a1.json',
    'skillopt': FE / 'result_skillopt.json',
}


def weekend_full_test():
    """AR1 and P full Test2765 = mini241 + test1965 + test559rt (formal K=1)."""
    arms = {}
    for arm, files in {
        'ar1': [W / 'mini241/AR1/result.json', W / 'test1965/AR1/result.json', W / 'test559rt/AR1r/result.json'],
        'p': [W / 'verify241_parent/P/result.json', W / 'parent_control_1965/P/result.json', W / 'parent_control_559rt/Pr/result.json'],
    }.items():
        m = {}
        for f in files:
            m.update(hard_from_scores(result_scores(f)))
        arms[arm] = m
    return arms


def main():
    test = load_items('test')
    wk = weekend_full_test()
    hard = {k: hard_from_scores(result_scores(v)) for k, v in ARMS_TEST.items()}
    hard.update(wk)
    arm_names = ['s0', 'a0', 'a1', 'skillopt', 'p', 'ar1']
    rows = []
    for qid, it in test.items():
        k = kind(it)
        tc = json.loads(it['test_code'])
        r = {'qid': qid, 'kind': k, 'n_cases': len(tc.get('stdin') or []), 'qlen': len(it['question'])}
        for a in arm_names:
            r[a] = hard[a].get(qid, '')
        rows.append(r)
    rows.sort(key=lambda r: int(r['qid']))
    with open(DATA / 'test2765_arms.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('test rows', len(rows), 'kinds', {k: sum(1 for r in rows if r['kind'] == k) for k in ('stdin', 'class_solution', 'fn_style')})
    for a in arm_names:
        vals = [r[a] for r in rows if r[a] != '']
        print(' ', a, 'n', len(vals), 'pass', sum(vals), 'class pass', sum(r[a] for r in rows if r['kind'] == 'class_solution' and r[a] != ''),
              'fn pass', sum(r[a] for r in rows if r['kind'] == 'fn_style' and r[a] != ''))

    # mini dev 559 and mini verify 241 qid lists
    mb = ROOT / 'outputs/mini_benchmark_20261223' if (ROOT / 'outputs/mini_benchmark_20261223').exists() else None
    # find mini files used by weekend module
    sys.path.insert(0, str(ROOT / 'scripts'))
    import weekend_appsplus as WA
    md = json.loads((WA.MB / 'mini_dev.json').read_text()); mv = json.loads((WA.MB / 'mini_verify.json').read_text())
    dev = [str(q) for q in md['qids']]; ver = [str(q) for q in mv['qids']]
    print('mini_dev', len(dev), 'mini_verify', len(ver))

    src = {
        'a0fix_dev(A0fix R1)': ROOT / 'outputs/stage5_a2_main_v1/mini_eval/A0fix_dev/result.json',
        'a0fix_ext_dev(EXT)': ROOT / 'outputs/stage5_a2_ext_v1/mini_eval/A0fix_ext_dev/result.json',
        'a2_dev(A2)': ROOT / 'outputs/stage5_a2_main_v1/mini_eval/A2_dev/result.json',
        'ar1_dev(weekend mini559)': W / 'mini559/AR1/result.json',
        'ar1_formal(559rt)': W / 'test559rt/AR1r/result.json',
        'p_formal(559rt)': W / 'parent_control_559rt/Pr/result.json',
        'ar1_verify241': W / 'mini241/AR1/result.json',
        'p_verify241': W / 'verify241_parent/P/result.json',
        's0_formal_test': FE / 'result_s0.json',
        'a0_formal_test': FE / 'result_a0.json',
        'skillopt_formal_test': FE / 'result_skillopt.json',
    }
    maps559 = {}
    for name, p in src.items():
        m = hard_from_scores(result_scores(p))
        maps559[name] = m
    # historical P on mini_dev 559 (347) : from weekend preregistration / manifest -> need per-item map; check files
    cands = list((ROOT / 'outputs').glob('**/P_dev*.json')) + list((ROOT / 'outputs').glob('**/parent_dev*.json'))
    print('p_dev candidates?', [str(c) for c in cands][:5])
    rows = []
    for qid in dev:
        r = {'qid': qid, 'kind': kind(test[qid])}
        for name, m in maps559.items():
            if qid in m: r[name] = m[qid]
            elif qid in hard.get(name.split('_')[0], {}): pass
        rows.append(r)
    with open(DATA / 'eval_glm_dev.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for name in maps559:
        vals = [r.get(name) for r in rows if r.get(name) is not None]
        print(' dev559', name, len(vals), sum(vals))

    # historical P dev (A0fix R1 on mini_dev, 347) and baselines on mini_dev/mini_verify
    from weekend_appsplus_analyze import baseline_mini, p_dev_map
    pdev = p_dev_map()
    devb, verb = baseline_mini()
    for name, m in [('p_dev_historical', pdev)] + [('devbase_' + k, v) for k, v in devb.items()]:
        maps559[name] = m
    for name, m in [('verb_' + k, v) for k, v in verb.items()]:
        maps559[name] = m
    rows = []
    for qid in dev:
        r = {'qid': qid, 'kind': kind(test[qid])}
        for name, m in maps559.items():
            if name.startswith('verb_'): continue
            if qid in m: r[name] = m[qid]
        rows.append(r)
    with open(DATA / 'eval_glm_dev.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for name in maps559:
        if name.startswith('verb_'): continue
        vals = [r.get(name) for r in rows if r.get(name) is not None]
        print(' dev559', name, len(vals), sum(vals))
    # gate337
    g = json.loads((W / 'gate/gate_row.json').read_text())
    ga = hard_from_scores(g['scores'])
    # compute gate refs from val item map + P/S0
    import stage5_appsplus_prod as P
    prod = P.load_frozen_inputs()
    grows = P.gate_rows_with_s0(prod, WA.A2.HIST_VAL_RUN)
    s0m = {str(x['id']): x['s0_hard'] for x in grows}
    prow = {k: v for k, v in g['scores'].items()}
    # P gate scores: from A0fix round 2 gate dict? gate_row.json may include refs
    print('gate_row keys', list(g.keys()))
    rows = []
    for qid in sorted(ga, key=int):
        rows.append({'qid': qid, 'kind': kind(test[qid]) if qid in test else 'val', 's0': s0m.get(qid, ''), 'ar1': ga[qid]})
    with open(DATA / 'gate337.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('gate rows', len(rows))


if __name__ == '__main__':
    main()

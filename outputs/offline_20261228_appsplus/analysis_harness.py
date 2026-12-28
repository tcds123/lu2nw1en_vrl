#!/usr/bin/env python3
"""Q4: 260 class-Solution + 31 fn-style items — model capability vs evaluation protocol.

Re-scores the stored responses (0 API calls) of S0 / SkillOpt (formal test journals) and
AR1 / P (weekend journals: mini241, test1965, 559rt) on the non-stdin items under
  (a) the official harness (stdin/stdout; result already in official scores)
  (b) a function-call harness (decode arg list, call Solution().method / function, compare return)
Also inspects what the model actually wrote for class-Solution items (class vs stdin program).
Writes out/harness_rescore.csv + results_harness.json
"""
import json, sqlite3, re, sys, csv, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/zhuldz/lunwen')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(HERE))
import stage5_os_sandbox as S  # noqa
import offline_harness_audit as H  # noqa

OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
W = ROOT / 'outputs/weekend_20261226/appsplus'
FE = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'

JOURNALS = {
    's0': [(FE / 'journal_s0.sqlite')],
    'skillopt': [(FE / 'journal_skillopt.sqlite')],
    'ar1': [W / 'mini241/AR1/journal.sqlite', W / 'test1965/AR1/journal.sqlite', W / 'test559rt/AR1r/journal.sqlite'],
    'p': [W / 'verify241_parent/P/journal.sqlite', W / 'parent_control_1965/P/journal.sqlite', W / 'parent_control_559rt/Pr/journal.sqlite'],
}


def kind(it):
    q = it['question'].lstrip()
    if q.startswith('class Solution'):
        return 'class_solution'
    first = q.split('\n', 1)[0]
    m = re.match(r'def\s+([A-Za-z_]\w*)\((.*)$', first)
    if m and not re.match(r'^\)\s*(->.*)?:\s*$', m.group(2)):
        return 'fn_style'
    return 'stdin'


def code_style(code, kind_):
    """What did the model write? ('class_solution' / 'stdin_program' / 'function_only' / 'other')"""
    has_class = bool(re.search(r'^\s*class\s+Solution\b', code, re.M))
    has_main = bool(re.search(r'__main__|sys\.stdin|input\(', code))
    has_def = bool(re.search(r'^\s*def\s+\w+', code, re.M))
    if has_class and has_main:
        return 'class_solution+stdin_handler'
    if has_class:
        return 'class_solution_only'
    if has_main:
        return 'stdin_program'
    if has_def:
        return 'function_only'
    return 'other'


def job(args):
    arm, qid, content = args
    items = job.items
    it = items[qid]
    tc = it['test_code']; k = job.kinds[qid]
    name = H.method_name(it['question'])
    out = H.fn_call_eval(content, tc, k, name)
    code = S.extract_code(content)
    out.update({'arm': arm, 'qid': qid, 'kind': k, 'code_style': code_style(code, k), 'code_len': len(code),
                'mentions_method_name': (name in code) if name else False})
    return out


def main():
    items = {str(x['id']): x for x in json.loads((ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json').read_text())}
    kinds = {q: kind(it) for q, it in items.items()}
    targets = [q for q, k in kinds.items() if k != 'stdin']
    print('non-stdin items', len(targets))
    # gather stored responses
    resp = {}
    for arm, dbs in JOURNALS.items():
        for db in dbs:
            con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
            for id_, r in con.execute("select id, response from calls where status='receipt'"):
                q = id_.split('/')[-2] if id_.endswith('/-') else id_.split('/')[-1]
                if q in kinds and kinds[q] != 'stdin':
                    rr = json.loads(r)
                    resp.setdefault(arm, {}).setdefault(q, rr.get('content') or '')
    print('resp coverage', {a: len(v) for a, v in resp.items()})
    job.items = items; job.kinds = kinds
    jobs = [(a, q, resp[a][q]) for q in targets for a in resp if q in resp[a]]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=64) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=8)):
            rows.append(r)
            if i % 200 == 0:
                print(i, round(time.time() - t0, 1), flush=True)
    keys = ['arm', 'qid', 'kind', 'code_style', 'code_len', 'mentions_method_name', 'fn_pass', 'fn_total', 'fn_hard', 'fn_err']
    with open(OUT / 'harness_rescore.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, '') for k in keys})
    # summary
    from collections import Counter, defaultdict
    summ = {}
    for arm in resp:
        rr = [r for r in rows if r['arm'] == arm]
        for k in ('class_solution', 'fn_style'):
            sub = [r for r in rr if r['kind'] == k]
            summ[f'{arm}|{k}'] = {
                'n': len(sub), 'fn_hard': sum(r['fn_hard'] for r in sub),
                'fn_pass_any_case': sum(1 for r in sub if r['fn_pass'] > 0),
                'fn_cases_pass_rate': sum(r['fn_pass'] for r in sub) / max(1, sum(r['fn_total'] for r in sub)),
                'code_style': dict(Counter(r['code_style'] for r in sub)),
                'mentions_method_name': sum(r['mentions_method_name'] for r in sub),
                'err_top': Counter((r['fn_err'] or 'PASS')[:40].split(':')[0] for r in sub).most_common(6),
            }
    (OUT / 'results_harness.json').write_text(json.dumps(summ, indent=1))
    for k, v in summ.items():
        print(k, json.dumps(v)[:600])


if __name__ == '__main__':
    main()

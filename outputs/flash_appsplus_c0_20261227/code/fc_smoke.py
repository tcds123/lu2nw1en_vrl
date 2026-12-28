#!/usr/bin/env python3
"""Limited API smoke test for the Flash C0 experiment (<=12 outbound requests, synthetic inputs only).

Covers: stdin-interface generation, class-Solution interface generation (fn-call judge), top-level
function interface (fn-call judge), diagnose-style editor call at T=0.3, revise-style editor call at
T=0.3, long-context solver call.  Verifies thinking OFF (no reasoning channel), model echo deepseek_v4,
temperature delivered (echoed in request body), judge verdicts on synthetic items.
Synthetic items mimic the three item schemas (test_code JSON) but are NOT APPS-Plus items.
Results: state/smoke.json. Does not enter learning or scoring.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

EXP = Path('/data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227')
sys.path.insert(0, str(EXP / 'code'))
import fc_contract as C  # noqa: E402
import fc_engine as E  # noqa: E402

SYN_STDIN = {
    'id': 'SMK_STDIN', 'question': 'Read two integers a and b from standard input and print their sum.\nInput: two integers.\nOutput: one integer.',
    'test_code': json.dumps({'stdin': ['1 2', '5 7'], 'stdout': ['3', '12']}),
}
SYN_CLASS = {
    'id': 'SMK_CLASS',
    'question': 'class Solution:\n    def addTwo(self, a: int, b: int) -> int:\n        """Return the sum of two integers.\nExample: Input: a = 1, b = 2 Output: 3"""',
    'test_code': json.dumps({'stdin': [[1, 2], [5, 7]], 'stdout': [[3], [12]]}),
}
SYN_FN = {
    'id': 'SMK_FN',
    'question': 'def double_it(x):\n    """Return x * 2."""',
    'test_code': json.dumps({'stdin': [[3], [10]], 'stdout': [[6], [20]]}),
}
SYN_LONG_Q = 'Read one integer n from stdin and print n * 3.\n\n' + ('Background note: ' + 'lorem ipsum dolor sit amet ' * 3000)
SYN_LONG = {'id': 'SMK_LONG', 'question': SYN_LONG_Q,
            'test_code': json.dumps({'stdin': ['4'], 'stdout': ['12']})}

SKILL_S0 = '# Minimal synthetic skill for smoke\n\nRead input carefully and print the answer.'


def main():
    eng = E.Engine()
    out = {'started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'calls': []}
    led = eng.ledger('SMOKE')
    n = 0

    def do(name, payload, key, expect_model=C.FLASH_WIRE_MODEL):
        nonlocal n
        (EXP / 'state').mkdir(parents=True, exist_ok=True)
        # only send if no receipt yet
        rec = led.get(key)
        if rec and rec['status'] == 'receipt':
            r = rec['response']
        else:
            n += 1
            r = eng.call('SMOKE', key, payload)
        ok = (not r.get('infra')) and r.get('model') == expect_model and isinstance(r.get('content'), str) and len(r['content']) > 0
        linfo = {'name': name, 'key': key, 'ok': bool(ok), 'infra': r.get('infra'), 'model': r.get('model'),
                 'finish_reason': r.get('finish_reason'), 'usage': r.get('usage'),
                 'temperature_sent': payload['body']['temperature'], 'max_tokens': payload['body']['max_tokens'],
                 'reasoning_effort': payload['body'].get('reasoning_effort'), 'content_chars': len(r.get('content') or ''),
                 'latency_s': r.get('_latency_s')}
        # reasoning-channel check
        u = r.get('usage') or {}
        linfo['reasoning_tokens'] = u.get('reasoning_tokens', (u.get('completion_tokens_details') or {}).get('reasoning_tokens', 0))
        out['calls'].append(linfo)
        print(f'[smoke] {name}: ok={linfo["ok"]} model={linfo["model"]} finish={linfo["finish_reason"]} chars={linfo["content_chars"]} T={payload["body"]["temperature"]} rtok={linfo["reasoning_tokens"]}', flush=True)
        return r

    # 1-3: three interfaces (solver, T=0)
    for it, nm in [(SYN_STDIN, 'stdin'), (SYN_CLASS, 'class'), (SYN_FN, 'fn')]:
        pl = E.solve_payload(SKILL_S0, it, 'solve')
        r = do(f'solver_{nm}', pl, f'SMOKE/solver/{nm}/-')
        if not r.get('infra'):
            j = C.judge_c0(it, r.get('content') or '')
            out['calls'][-1]['judge'] = {'hard': j.get('hard'), 'reason': (j.get('reason') or '')[:120], 'route': j.get('route')}
            print(f'   judge: hard={j.get("hard")} reason={str(j.get("reason"))[:80]}', flush=True)
    # 4-5: editor diagnose (T=0.3) and revise (T=0.3)
    diag_user = ('## CURRENT SKILL (the system prompt being diagnosed)\n' + SKILL_S0 +
                 '\n\n## TRAINING EXECUTION RECORDS (synthetic)\n### Case SMK_STDIN (category: rescue)\nProblem: read two integers and print their sum. Parent hard=0 pass=0.0.\n\n## TASK\n' + 'Output a short diagnosis.')
    pl = E.edit_payload('You are an expert analyst of LLM code-generation behavior.', diag_user, 'diagnose', 1, '-', C.sha_bytes(SKILL_S0.encode()), None, C.AR_DIAG_T, C.AR_DIAG_CAP)
    do('editor_diagnose', pl, 'SMOKE/editor/diagnose/-')
    rev_user = '## PARENT SKILL (synthetic)\n' + SKILL_S0 + '\n\n## DIAGNOSIS\nSynthetic diagnosis text.\n\n## TASK\n' + 'Return the complete revised skill text.'
    pl = E.edit_payload('You are an expert system-prompt engineer for competitive programming (stdin/stdout).', rev_user, 'revise', 1, '-', C.sha_bytes(SKILL_S0.encode()), None, C.AR_REVISE_T, C.AR_REVISE_CAP)
    do('editor_revise', pl, 'SMOKE/editor/revise/-')
    # 6: long context solver
    pl = E.solve_payload(SKILL_S0, SYN_LONG, 'solve')
    r = do('solver_long_context', pl, 'SMOKE/solver/long/-')
    if not r.get('infra'):
        j = C.judge_c0(SYN_LONG, r.get('content') or '')
        out['calls'][-1]['judge'] = {'hard': j.get('hard'), 'reason': (j.get('reason') or '')[:120], 'route': j.get('route')}
    # 7: second class item to confirm determinism-ish / identity stability (different synthetic class)
    SYN_CLASS2 = {'id': 'SMK_CLASS2', 'question': 'class Solution:\n    def maxOf(self, a: int, b: int) -> int:\n        """Return max(a,b)."""',
                  'test_code': json.dumps({'stdin': [[1, 2], [9, 4]], 'stdout': [[2], [9]]})}
    pl = E.solve_payload(SKILL_S0, SYN_CLASS2, 'solve')
    r = do('solver_class2', pl, 'SMOKE/solver/class2/-')
    if not r.get('infra'):
        j = C.judge_c0(SYN_CLASS2, r.get('content') or '')
        out['calls'][-1]['judge'] = {'hard': j.get('hard'), 'reason': (j.get('reason') or '')[:120], 'route': j.get('route')}
    out['finished'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out['n_new_outbound'] = n
    out['all_ok'] = all(c['ok'] for c in out['calls'])
    out['thinking_off_all'] = all(c.get('reasoning_tokens', 0) == 0 for c in out['calls'])
    out['temperatures'] = sorted(set(c['temperature_sent'] for c in out['calls']))
    out['quota'] = eng.quota.snapshot()
    (EXP / 'state/smoke.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ('n_new_outbound', 'all_ok', 'thinking_off_all', 'temperatures')}))


if __name__ == '__main__':
    main()

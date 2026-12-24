"""Stage 5.2 evaluator parity report: real APPS-Plus evaluator vs historical samples (0 API, no Test).

Inputs (all explicit allowlist, no Test path):
  * fixed historical samples: outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/
    run_20261207_174036/_salvage_iter2/_s0_val_raw.json (100 stored S0 responses on Boltonsplit Val,
    each with historical hard/soft/pass_rate/fail_reason/error_type/agent_ok)
  * Boltonsplit Val items (question + test_code), already pinned by manifest SHA.
Outputs: docs/stage5_appsplus_stage52_20261216/evaluator_parity.json + per-item csv summary.

For each stored sample we run:
  A) `skillopt.envs.appsplus.evaluator.evaluate` (the real evaluator package)
  B) Stage 5 isolated evaluator (`stage5_os_sandbox.evaluate_isolated`, chroot+nobody)
  C) historical harness reproduction (`evaluate_historical_runtime`, same-host python3)
and compare hard / pass_rate / agent_ok / infra class to the stored tuple and to each other.
"""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_os_sandbox as S  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402

RAW = REPO / 'outputs/rq3/xmodel_evolver_pro_netgate_restart_20261207_174034/run_20261207_174036/_salvage_iter2/_s0_val_raw.json'
VAL = REPO / 'data/appsplus_seed42_boltonsplit/val/items.json'
OUT_DIR = REPO / 'docs/stage5_appsplus_stage52_20261216'


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.loads(RAW.read_bytes())
    val = {str(x['id']): x for x in json.loads(VAL.read_bytes())}
    from skillopt.envs.appsplus import evaluator as real_eval

    rows = []
    agg = {'n': 0, 'real_vs_stored': {'hard': 0, 'pass_rate': 0, 'agent_ok': 0, 'infra': 0},
           'iso_vs_real': {'hard': 0, 'pass_rate': 0, 'agent_ok': 0, 'infra': 0},
           'hist_vs_real': {'hard': 0, 'pass_rate': 0, 'agent_ok': 0, 'infra': 0},
           'skipped': []}
    for sample in raw:
        qid = str(sample['id'])
        item = val.get(qid)
        if not item or item['question'] != sample['question']:
            agg['skipped'].append((qid, 'val mismatch'))
            continue
        tc = item['test_code']
        resp = sample['response']
        stored = {'hard': int(sample['hard']), 'pass_rate': float(sample['pass_rate']),
                  'agent_ok': bool(sample['agent_ok']),
                  'infra': bool(not sample['agent_ok'])}
        r_real = real_eval.evaluate(resp, tc)
        r_iso = S.evaluate_isolated(resp, tc).as_dict()
        r_hist = S.evaluate_historical_runtime(resp, tc)
        # normalise real evaluator output to the comparison tuple
        real_t = {'hard': int(r_real['hard']), 'pass_rate': float(r_real['pass_rate']),
                  'agent_ok': bool(r_real.get('agent_ok', r_real['pass_rate'] >= 0)),
                  'infra': float(r_real['pass_rate']) < 0}
        iso_t = {'hard': r_iso['hard'], 'pass_rate': r_iso['pass_rate'], 'agent_ok': r_iso['agent_ok'],
                 'infra': r_iso['infra']}
        hist_t = {'hard': int(r_hist['hard']), 'pass_rate': float(r_hist['pass_rate']),
                  'agent_ok': bool(r_hist.get('agent_ok', not r_hist.get('infra', False))),
                  'infra': bool(r_hist.get('infra', False))}
        def diffs(a, b):
            return {k: (a[k] != b[k]) for k in ('hard', 'pass_rate', 'agent_ok', 'infra')}
        d_store = diffs(real_t, stored)
        d_iso = diffs(iso_t, real_t)
        d_hist = diffs(hist_t, real_t)
        for k in d_store:
            agg['real_vs_stored'][k] += int(d_store[k])
            agg['iso_vs_real'][k] += int(d_iso[k])
            agg['hist_vs_real'][k] += int(d_hist[k])
        agg['n'] += 1
        rows.append({'qid': qid, 'stored': stored, 'real_evaluator': real_t,
                     'stage5_isolated': iso_t, 'historical_harness': hist_t,
                     'real_vs_stored_mismatch': d_store, 'iso_vs_real_mismatch': d_iso,
                     'hist_vs_real_mismatch': d_hist,
                     'fail_reason_stored': sample.get('fail_reason', '')[:200],
                     'fail_reason_real': (r_real.get('fail_reason') or '')[:200],
                     'error_type_real': r_real.get('error_type', ''),
                     'error_type_iso': r_iso['error_type']})
    # -- extended classification cases: infra / empty / timeout / crash / syntax --
    ext_cases = [
        ('correct', '```python\nprint(1)\n```', '{"stdin":["1\\n"],"stdout":["1\\n"]}', 6),
        ('wrong', '```python\nprint(2)\n```', '{"stdin":["1\\n"],"stdout":["1\\n"]}', 6),
        ('empty', '', '{"stdin":["1\\n"],"stdout":["1\\n"]}', 6),
        ('no_code_block', 'just text', '{"stdin":["1\\n"],"stdout":["1\\n"]}', 6),
        ('crash', '```python\nraise ValueError("x")\n```', '{"stdin":["1\\n"],"stdout":["1\\n"]}', 6),
        ('syntax', '```python\ndef f(:\n```', '{"stdin":["1\\n"],"stdout":["1\\n"]}', 6),
        ('timeout', '```python\nwhile True: pass\n```', '{"stdin":["1\\n"],"stdout":["1\\n"]}', 1),
        ('partial', '```python\nimport sys\nx=int(input())\nprint(1 if x==1 else 9)\n```',
         '{"stdin":["1\\n","2\\n"],"stdout":["1\\n","1\\n"]}', 6),
        ('no_tests', '```python\nprint(1)\n```', '{"stdin":[],"stdout":[]}', 6),
    ]
    ext_rows = []
    for name, code, tc, to in ext_cases:
        iso = S.evaluate_isolated(code, tc, timeout=to).as_dict()
        try:
            real = real_eval.evaluate(code, tc)
        except Exception as e:  # noqa
            real = {'hard': None, 'pass_rate': None, 'error_type': f'real_raised:{type(e).__name__}'}
        ext_rows.append({'case': name, 'iso': iso, 'real': {k: real.get(k) for k in
                          ('hard', 'soft', 'pass_rate', 'fail_reason', 'error_type')},
                         'match_hard': int(iso['hard']) == int(real['hard']),
                         'match_pass_rate': abs(float(iso['pass_rate']) - float(real['pass_rate'])) < 1e-9,
                         'match_error_type': iso['error_type'] == real['error_type']})
    # -- 337-item timing on the historical eligible Val with a deterministic trivial program --
    import time as _time
    items = [x for x in json.loads(VAL.read_bytes()) if str(x['id']) in
             set(json.loads((REPO / 'docs/stage5_appsplus_manifest_20261216.json').read_text())['historical_val_gate_eligible']['sorted_ids'])]
    prog = '```python\nprint(0)\n```'  # trivially wrong: max-pass_rate path but runs every test pair sequentially
    t0 = _time.monotonic()
    n_ok = 0
    per_item = []
    for it in items:
        a = _time.monotonic()
        r = S.evaluate_isolated(prog, it['test_code'])
        n_ok += 1
        per_item.append(_time.monotonic() - a)
    elapsed = _time.monotonic() - t0
    timing = {'n_items': len(items), 'program': 'print(0) wrong trivial (runs all pairs)',
              'total_seconds': round(elapsed, 1), 'mean_seconds_per_item': round(elapsed / max(1, len(items)), 3),
              'max_seconds_per_item': round(max(per_item), 2),
              'projected_2arms_2rounds_gate_seconds': round(elapsed * 4, 0)}
    out = {'inputs': {'raw_samples': str(RAW.relative_to(REPO)), 'val_items': str(VAL.relative_to(REPO))},
           'summary': agg, 'rows': rows, 'extended_cases': ext_rows, 'timing_337': timing}
    (OUT_DIR / 'evaluator_parity.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({'n': agg['n'], 'skipped': agg['skipped'], 'real_vs_stored': agg['real_vs_stored'],
                      'iso_vs_real': agg['iso_vs_real'], 'hist_vs_real': agg['hist_vs_real']}, indent=1))


if __name__ == '__main__':
    main()

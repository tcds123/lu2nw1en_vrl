"""Two-call check: intent-based Compose + post-patch Solver on qid 1758 (reuse prior artefacts).

Uses the REAL 1758 parent response, 4 candidate skills, distill output and merge decisions
already on disk (no re-run of those stages). Calls:
  1) compose (intent schema)  -> deterministic patch build -> apply -> committed skill
  2) solver (same qid) with committed skill -> same-item behaviour after patch (diagnostic)
Caps: attempts <= 3, output <= 21,000 tokens, wall <= 15 min.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R  # noqa: E402
import stage5_prod_v2 as V2  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402
from stage5_knowledge_mock import Decision, digest  # noqa: E402

QID = '1758'
SRC = ROOT / 'outputs/stage5_knowledge_validate_20261216_1758'
OUT = ROOT / 'outputs/stage5_compose_intent_check_20261217'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prev = json.loads((SRC / 'validation_result.json').read_text())
    jl = sqlite3.connect(SRC / 'journal.sqlite')
    parent_resp = json.loads(jl.execute(f"select response from calls where id='A1/1/parent/{QID}/-'").fetchone()[0])
    prod = P.load_frozen_inputs()
    s0 = R.parse_skill(prod['s0'])
    item = next(x for x in prod['train'] if str(x['id']) == QID)
    protected = frozenset({'s0/0', *(c.clause_id for c in s0.clauses if json.dumps(c.text)[:2000] and
                                     __import__('re').match(r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    decisions = {k: Decision(**v) for k, v in prev['merge_decisions'].items()}
    # evidence records as recorded in the journal artifact of the original run
    # The original validator did not persist evidence blobs; rebuild them deterministically from
    # the stored distill records, matching stage5_run.a1_distill's Evidence construction exactly.
    from stage5_knowledge_mock import Evidence
    ev_records = {}
    for row in prev['distill_raw']:
        e = Evidence(manifest_run := 'stage5-knowledge-validate-20261216', 1, QID,
                     f'A1/1/train/{QID}/{row["slot"]}',
                     str(prev['parent_eval']['reason'])[:200], digest(parent_resp['content']),
                     f'A1/1/parent/{QID}/-', row['trigger'], row['scope'], row['recipe'])
        ev_records[e.evidence_id] = {'evidence_id': e.evidence_id, 'slot': row['slot'],
                                     'trigger': row['trigger'], 'scope': row['scope'], 'recipe': row['recipe']}
    missing = [k for k in decisions if k not in ev_records]
    if missing:
        raise SystemExit(f'rebuilt evidence ids do not match merge decisions: {missing}')
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    manifest = {'mode': 'live-glm-smallbatch', 'paid_authorized': True, 'run_id': 'stage5-intent-check-20261217',
                'arm': 'A1', 'model': 'glm-5.2', 'route': L.BASE_URL, 'response_models': ['glm-5.2'],
                'inputs': {}, 'round_qids': [[QID], [QID]], 'max_attempts': 3,
                'max_reserved_tokens': 400_000, 'output_cap_tokens': 21_000, 'wall_seconds': 900,
                'framing_reserve': 1000, 'hint_mode': 'generic',
                'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
                'role_caps': {k: v[0] for k, v in R.ROLE.items()}}
    db = OUT / 'journal.sqlite'
    t0 = time.monotonic()
    calls = []
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            def call(role, qid, system, user):
                if time.monotonic() - t0 > manifest['wall_seconds']:
                    raise RuntimeError('wall clock')
                rec = R.request(j, transport, manifest, 1, role, qid, s0.sha256, system, user, None)
                if 'choices' in rec and 'content' not in rec:
                    ch = rec['choices'][0]; m = ch.get('message') or {}
                    rec = {**rec, 'content': m.get('content'), 'reasoning_content': m.get('reasoning_content'),
                           'finish_reason': ch.get('finish_reason')}
                calls.append({'role': role, 'model': rec.get('model'), 'finish': rec.get('finish_reason'),
                              'usage': rec.get('usage'), 'thinking_empty': not bool(rec.get('reasoning_content')),
                              'latency_s': rec.get('_latency_s')})
                if rec.get('model') not in manifest['response_models'] or rec.get('reasoning_content'):
                    raise RuntimeError('wire mismatch')
                return rec

            prompt = V2.build_compose_prompt(s0, decisions, ev_records, protected)
            cres = call('compose', '-', V2.COMPOSE_INTENT_SYSTEM, prompt)
            result = {'stage': 'compose', 'raw': V2.strip_json_fence(R.get_text(cres))[:3000]}
            try:
                skill, ops, created = V2.compose_from_intents(s0, R.get_text(cres), decisions, protected)
                result.update({'patch_ok': True, 'ops': len(ops), 'created': created,
                               'committed_sha256': skill.sha256, 'parent_sha256': s0.sha256,
                               'path_leak_check': skill.render().startswith(s0.render())})
            except Exception as e:  # noqa
                result.update({'patch_ok': False, 'error': f'{type(e).__name__}: {e}'})
                (OUT / 'check_result.json').write_text(json.dumps({'calls': calls, 'result': result,
                                                                   'tokens': _tok(calls)}, indent=1, ensure_ascii=False))
                print(json.dumps(result, ensure_ascii=False))
                return 2
            # 2) post-patch solver on the same qid (diagnostic)
            sec = f'## Skill\n{skill.render().strip()}\n\n'
            sres = call('train', QID, P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=sec),
                        P.SOLVER_USER_TEMPLATE.format(question=item['question']))
            after = S.evaluate_isolated(sres['content'], item['test_code']).as_dict()
            result.update({'after_eval': after, 'before_hard': prev['parent_eval']['hard'],
                           'before_pass_rate': prev['parent_eval']['soft']})
            (OUT / 'check_result.json').write_text(json.dumps({'calls': calls, 'result': result,
                                                               'tokens': _tok(calls)}, indent=1, ensure_ascii=False))
            print(json.dumps({'patch_ok': True, 'committed_sha256': skill.sha256, 'created': created,
                              'after_eval': after, 'before': [prev['parent_eval']['hard'], prev['parent_eval']['soft']],
                              'tokens': _tok(calls)}, ensure_ascii=False))
            return 0
        finally:
            j.db.close()


def _tok(calls):
    p = sum((c['usage'] or {}).get('prompt_tokens', 0) for c in calls)
    o = sum((c['usage'] or {}).get('completion_tokens', 0) for c in calls)
    return {'prompt': p, 'completion': o, 'total': p + o, 'n_calls': len(calls)}


if __name__ == '__main__':
    sys.exit(main() or 0)

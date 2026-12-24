"""Stage 5 minimal REAL knowledge validation (1 Train fail-pool qid, live GLM, sandboxed eval).

Question chosen from the historical Train S0-fail pool (glm-5.2-s0-thinkingoff train cache).
Flow per Stage 5 A1 design, one training step for one qid:
  parent(S0) -> rewrite x4 -> train solver x4 (scored with the sandboxed APPS-Plus evaluator)
  -> A1 distill (JSON, fence-tolerant) -> merge -> compose (local patch) -> verify lineage/parent hash.
Separate API accounting to outputs/stage5_knowledge_validate_20261216/.
Caps: attempts <= 14 (2 parent? no: parent 1 + rewrite 4 + train 4 + distill 1 + merge 1 + compose 1 = 12),
output cap hard stop, wall clock <= 15 min. Validates only, not a performance experiment.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R  # noqa: E402
import stage5_prod_v2 as R2  # noqa: E402  (production v2: fence-tolerant A1 parsing)
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402
from stage5_knowledge_mock import Evidence, Decision, check_decisions, digest  # noqa: E402

OUT = ROOT / ('outputs/stage5_knowledge_validate_20261216_' + (sys.argv[1] if len(sys.argv) > 1 else '2591'))
QID = sys.argv[1] if len(sys.argv) > 1 else '2591'  # verified Train S0-fail (no later response, no label conflict)


class VStop(RuntimeError):
    pass


def make_evaluator():
    """Sandboxed APPS-Plus evaluator over the train item's own test_code (no Val/Test)."""
    def ev(item, content):
        r = S.evaluate_isolated(content, item['test_code'])
        return {'hard': None if r.infra else r.hard, 'soft': r.soft,
                'reason': r.fail_reason or r.error_type, 'infra': r.infra}

    return ev


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prod = P.load_frozen_inputs()
    item = next(x for x in prod['train'] if str(x['id']) == QID)
    s0_text = prod['s0']
    s0 = R.parse_skill(s0_text)
    protected = frozenset({'s0/0', *(c.clause_id for c in s0.clauses if __import__('re').match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    # historical S0 cache for this qid (soft baseline)
    cache = json.loads((ROOT / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json').read_text())
    s0_row = cache[QID]
    s0_soft = float(s0_row.get('soft', 0.0))

    creds = L.load_credentials()
    transport = L.make_transport(creds)
    eval_fn = make_evaluator()

    db_path = OUT / 'journal.sqlite'
    manifest = {
        'mode': 'live-glm-smallbatch', 'paid_authorized': True, 'run_id': 'stage5-knowledge-validate-20261216',
        'arm': 'A1', 'model': 'glm-5.2', 'route': L.BASE_URL, 'response_models': ['glm-5.2'],
        'inputs': {}, 'round_qids': [[QID], [QID]],
        'max_attempts': 14, 'max_reserved_tokens': 1_200_000, 'output_cap_tokens': 120_000, 'wall_seconds': 900,
        'framing_reserve': 1000, 'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE, 'hint_mode': 'generic',
        'a1_system': {'distill': P.A1_DISTILL_SYSTEM, 'merge': P.A1_MERGE_SYSTEM, 'compose': P.A1_COMPOSE_SYSTEM},
        'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
        'role_caps': {k: v[0] for k, v in R.ROLE.items()},
        'validator': 'stage5_knowledge_validate.py QID=' + QID,
    }
    # Write minimal intake (not read by runner; we use solve/request directly)
    t0 = time.monotonic()
    calls = []
    cap_used = 0
    out_cap_limit = manifest['output_cap_tokens']

    with R.locked(db_path):
        fd = os.open(db_path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
        os.close(fd)
        j = R.Journal(db_path, manifest, lambda *a: None)
        try:
            def call(role, qid, system, user, slot=None, cap=None):
                nonlocal cap_used
                if time.monotonic() - t0 > manifest['wall_seconds']:
                    raise VStop('wall clock')
                if cap_used + R.ROLE[role][0] > out_cap_limit:
                    raise VStop('output cap')
                if j.spent >= manifest['max_attempts']:
                    raise VStop('attempt cap')
                rec = R.request(j, transport, manifest, 1, role, qid, s0.sha256, system, user, slot)
                cap_used += R.ROLE[role][0]
                # normalise legacy/aggregate shape if ever
                if 'choices' in rec and 'content' not in rec:
                    ch = rec['choices'][0]; m = ch.get('message') or {}
                    rec = {**rec, 'content': m.get('content'), 'reasoning_content': m.get('reasoning_content'),
                           'finish_reason': ch.get('finish_reason')}
                calls.append({'role': role, 'slot': slot, 'model': rec.get('model'),
                              'finish': rec.get('finish_reason'), 'usage': rec.get('usage'),
                              'thinking_empty': not bool(rec.get('reasoning_content')),
                              'latency_s': rec.get('_latency_s')})
                if rec.get('model') not in manifest['response_models']:
                    raise VStop('model echo')
                if rec.get('reasoning_content'):
                    raise VStop('thinking non-empty')
                if not (rec.get('usage') or {}).get('completion_tokens'):
                    raise VStop('usage missing')
                return rec

            # 1) parent solve (S0)
            sec = f'## Skill\n{s0.render().strip()}\n\n'
            pres = call('parent', QID, P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=sec),
                        P.SOLVER_USER_TEMPLATE.format(question=item['question']), None)
            pev = eval_fn(item, pres['content'])
            parent_failure = pev['reason']
            print('parent eval', pev, flush=True)
            if pev['hard'] != 0:
                raise VStop(f'STOP: parent S0 did not fail on this evaluator (hard={pev["hard"]}); '
                            f'label conflict, no patch will be fabricated')
            if pev['hard'] is None:
                raise VStop(f'STOP: parent eval infra ({pev.get("reason")}); do not treat infra as failure')

            # 2) rewrite x4
            old = R.legacy_functions(R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes(), lambda *a, **k: None)
            cands = []
            for slot in range(4):
                hint = f'Produce variation #{slot+1}: take a slightly different angle on the failure modes.'
                user = old['make_rewriter_user'](s0.render(), item['question'], 'stdin/stdout', '', hint)
                r = call('rewrite', QID, old['REWRITER_SYSTEM'], user, slot)
                cand = old['clean_skill_text'](r['content'], s0.render())
                cands.append(cand)

            # 3) train solver x4 with sandboxed evaluation
            variants = []
            for slot, cand in enumerate(cands):
                sec = f'## Skill\n{cand.strip()}\n\n'
                r = call('train', QID, P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=sec),
                         P.SOLVER_USER_TEMPLATE.format(question=item['question']), slot)
                ev = eval_fn(item, r['content'])
                variants.append({'slot': slot, 'hard': ev['hard'], 'soft': ev['soft'], 'reason': ev['reason'],
                                 'delta': ev['soft'] - s0_soft, 'skill': cand,
                                 'real': cand.strip() != s0.render().strip()})
            print('variants', [(v['slot'], v['hard'], round(v['delta'],2)) for v in variants], flush=True)
            rescues = [v['slot'] for v in variants if v['hard'] == 1 and v['real']]

            # 4) A1 distill with anchored slots
            prompt = R.canonical({'task': 'Return a JSON list, at most 3 records with slot, trigger, scope, recipe. '
                                          'Return [] if no supported new knowledge. Use only allowed rescue slots.',
                                  'qid': QID, 'parent_failure': str(parent_failure)[:600],
                                  'allowed_slots': rescues,
                                  'rollouts': [{**{k: v[k] for k in ('slot', 'hard', 'delta')},
                                                'skill': cands[v['slot']]} for v in variants]})
            dres = call('distill', QID, manifest['a1_system']['distill'], prompt, None)
            raw = R2.parse_json_lenient(R.get_text(dres))  # v2 production parser
            evidence = []
            distill_err = None
            try:
                if not isinstance(raw, list) or len(raw) > 3:
                    raise ValueError('invalid distill shape')
                for row in raw:
                    if set(row) != {'slot', 'trigger', 'scope', 'recipe'}:
                        raise ValueError('field set')
                    if row['slot'] not in rescues:
                        raise ValueError('unanchored slot')
                    evidence.append(Evidence(manifest['run_id'], 1, QID, f'A1/1/train/{QID}/{row["slot"]}',
                                             str(parent_failure)[:200], digest(pres['content']),
                                             f'A1/1/parent/{QID}/-', row['trigger'], row['scope'], row['recipe']))
            except Exception as e:  # noqa
                distill_err = f'{type(e).__name__}: {e}'
            print('distill raw', json.dumps(raw)[:400], 'evidence', len(evidence), 'err', distill_err, flush=True)

            # 5) merge
            mres = call('merge', '-', manifest['a1_system']['merge'], R.canonical({
                'task': 'Return one decision per occurrence as JSON list with evidence_id, disposition, reason, '
                        'optional knowledge_id/representative_id. Deduplicate only equivalent trigger, scope and '
                        'behavior; mark uncertain cases unknown.',
                'evidence': [asdict(e) | {'evidence_id': e.evidence_id} for e in evidence], 'prior': ''}), None)
            decisions, merge_err = None, None
            try:
                mraw = R2.parse_json_lenient(R.get_text(mres))  # v2 production parser
                if not isinstance(mraw, list):
                    raise ValueError('merge shape')
                decs = tuple(Decision(**row) for row in mraw)
                decisions = check_decisions(tuple(evidence), decs, {})
            except Exception as e:  # noqa
                merge_err = f'{type(e).__name__}: {e}'
                decisions = {e.evidence_id: Decision(e.evidence_id, 'unknown', 'invalid merge output') for e in evidence}
            print('merge', {k: (v.disposition, v.knowledge_id) for k, v in decisions.items()} if decisions else None,
                  'err', merge_err, flush=True)

            # 6) compose local patch
            retained = [asdict(d) | {'evidence': asdict(next(e for e in evidence if e.evidence_id == d.evidence_id))}
                        for d in decisions.values() if d.disposition == 'retained']
            cres = call('compose', '-', manifest['a1_system']['compose'], R.canonical({
                'task': 'Return JSON {parent_sha256, operations}. Only add/modify/delete/merge. '
                        'Each operation must have action,sources,before_hashes,outputs,evidence_ids,reason,after_id. '
                        'outputs are objects {clause_id,text}; if no safe edit return empty operations.',
                'parent_sha256': s0.sha256, 'protected': sorted(protected),
                'clauses': [asdict(c) | {'sha256': digest(c.text)} for c in s0.clauses],
                'retained': retained}), None)
            applied, ops, patch_err, candidate = None, [], None, None
            try:
                candidate, ops = R2.accepted_patch(s0, R.get_text(cres), decisions, protected)  # v2 production parser
            except Exception as e:  # noqa
                patch_err = f'{type(e).__name__}: {e}'
            lineage = {}
            before_after = None
            if candidate is not None and candidate.sha256 != s0.sha256:
                # paired same-item evaluation: re-solve with parent skill vs committed skill
                after = call('parent', QID, P.SOLVER_SYSTEM_TEMPLATE.format(
                    skill_section=f"## Skill\n{candidate.render().strip()}\n\n"),
                    P.SOLVER_USER_TEMPLATE.format(question=item['question']), None)
                aev = eval_fn(item, after['content'])
                before_after = {'before_hard': pev['hard'], 'before_pass_rate': pev['soft'],
                                'after_hard': aev['hard'], 'after_pass_rate': aev['soft'],
                                'after_reason': aev['reason']}
            if candidate is not None:
                for op in ops:
                    support = set(op.evidence_ids)
                    for c in op.outputs:
                        lineage[c.clause_id] = sorted(support)
            print('compose ops', len(ops), 'patch_err', patch_err, 'cand sha', candidate.sha256[:12] if candidate else None,
                  flush=True)

            summary = {
                'qid': QID, 's0_soft_hist': s0_soft,
                'parent_eval': pev, 'variants': variants, 'rescue_slots': rescues,
                'distill_raw': raw, 'distill_error': distill_err, 'n_evidence': len(evidence),
                'merge_decisions': {k: asdict(v) for k, v in decisions.items()} if decisions else {},
                'merge_error': merge_err, 'n_retained': sum(1 for v in (decisions or {}).values() if v.disposition == 'retained'),
                'patch_ops': len(ops) if candidate else 0, 'patch_error': patch_err,
                'candidate_changed': bool(candidate and candidate.sha256 != s0.sha256),
                'candidate_sha256': candidate.sha256 if candidate else None, 'parent_sha256': s0.sha256,
                'lineage': lineage, 'before_after_eval': before_after,
                'calls': calls, 'n_calls': len(calls), 'journal_spent': j.spent, 'output_cap_used': cap_used,
                'actual_tokens': {k: sum((c['usage'] or {}).get(k, 0) for c in calls)
                                  for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                'wall_s': round(time.monotonic() - t0, 1),
            }
            (OUT / 'validation_result.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
            print(json.dumps({k: summary[k] for k in ('n_calls', 'n_evidence', 'n_retained', 'patch_ops', 'candidate_changed', 'before_after_eval',
                                                      'actual_tokens', 'wall_s', 'patch_error', 'distill_error', 'merge_error')},
                             indent=1, ensure_ascii=False))
        finally:
            j.db.close()


if __name__ == '__main__':
    main()

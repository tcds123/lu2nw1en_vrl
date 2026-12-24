"""A1 round-1 recovery stage 4: independent knowledge selection call (operator-authorized 2026-12-18).

Frozen base: the r3 merge receipt (39 decisions: 16 retained, 18 deduplicated, 5 dropped)
and its lineage are frozen, never regenerated. We send ONE independent selection call:
  * input: the 16 retained knowledge items (their trigger/scope/recipe summaries + representative
    linkage) -> ask the model to return ONLY the 4 knowledge IDs it most recommends to eliminate
    (smallest value / overlap / least transferable).
  * output cap 1024 tokens; temperature 0.3; no full 39-decision regeneration.
  * program builds the remaining 12-item pool deterministically from the returned IDs.
  * an eliminated representative's deduplicated children are NOT re-hung to another rep; they are
    legally marked 'dropped' (blood-line untouched).
  * full check_decisions + cap validation; if pass -> Compose -> Patch Builder -> 337-Val Gate.
If this still fails, stop this branch, no more calls.

New independent journal: outputs/stage5_formal_20261217/A1_recovery_r4/journal.sqlite
(A1rec4 role 'select', key A1rec4/1/select/-/-). Recorded as a recovery-version mechanism
adjustment. A0 untouched. No Test access.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import stage5_run as R  # noqa: E402
import stage5_prod_v2 as V2  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402
from stage5_knowledge_mock import Decision, Evidence, check_decisions, stable_id  # noqa: E402,F401

VERSION = 'stage5-a1-recovery-v4-independent-selection'
OUT = ROOT / 'outputs/stage5_formal_20261217/A1_recovery_r4'
R3_JOURNAL = ROOT / 'outputs/stage5_formal_20261217/A1_recovery_r3/journal.sqlite'
SRC_JOURNAL = ROOT / 'outputs/stage5_formal_20261217/A1/journal.sqlite'
HIST_VAL_RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'
SELECT_CAP = 1024
MAX_CALLS = 1 + 1 + 337

SELECT_SYSTEM = (
    'You are an APPS-Plus knowledge curator. You will receive candidate retained knowledge items '
    '(each has a knowledge_id = stable program id, qid, trigger, scope, recipe, representative link). '
    'Return ONLY a JSON list of the knowledge_id strings that should be ELIMINATED (dropped) so that '
    'at most 12 knowledge items remain. Return exactly 4 ids if there are 16 items (i.e. len(items)-12). '
    'Choose the weakest / most overlapping / least transferable 4 items. Output a JSON array of strings '
    'such as ["knw:....", "knw:...."]. No explanations, no other fields.'
)


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guarded_request(j, transport, m, rnd, role, qid, parent, system, user, slot=None,
                    *, cap_override=None):
    cap, temperature = R.ROLE[role] if role in R.ROLE else (SELECT_CAP, 0.3)
    if cap_override is not None:
        cap = cap_override
    if role == 'rewrite':
        temperature = R.TEMP[slot]
    body = {'model': m['model'], 'chat_template_kwargs': {'enable_thinking': False},
            'stream': True, 'temperature': temperature, 'max_tokens': cap,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    key = f'{m["arm"]}/{rnd}/{role}/{qid}/{slot if slot is not None else "-"}'
    payload = {'route': m['route'], 'role': role, 'qid': qid, 'round': rnd, 'slot': slot,
               'parent_sha256': parent, 'prompt_skill_sha256': R.digest(system), 'attempt': 1,
               'body': body}
    output = j.call(key, payload, transport)
    if not output.get('infra') and output.get('model') not in m['response_models']:
        raise R.StopRun(f'missing or mismatched model echo: {key}')
    return output


def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'reason': r.fail_reason or r.error_type,
            'infra': r.infra}


def solve(j, transport, evaluator, manifest, rnd, role, item, text, parent_hash, slot=None):
    section = f'## Skill\n{text.strip()}\n\n' if text.strip() else ''
    response = guarded_request(j, transport, manifest, rnd, role, str(item['id']), parent_hash,
                               manifest['solver_system_template'].format(skill_section=section),
                               item['solver_user'], slot)
    if not isinstance(response.get('content'), str) or response.get('infra'):
        return {'hard': None, 'soft': 0., 'reason': 'infra', 'response': response}
    result = evaluator(item, response['content'])
    if (result['hard'] not in (0, 1, None) or not 0 <= result['soft'] <= 1 or
            not isinstance(result['reason'], str)):
        raise R.StopRun('invalid judge status')
    return {**result, 'response': response}


def load_round1_evidence():
    import sqlite3
    d = sqlite3.connect(SRC_JOURNAL)
    rows = d.execute("select value from artifacts where id like '1/distill/%'").fetchall()
    d.close()
    occ = [o for (v,) in rows for o in json.loads(v).get('occurrences', [])]
    evs = [Evidence(o['run_id'], o['round_no'], o['qid'], o['rollout_id'], o['failure_reason'],
                    o['failing_response_sha256'], o['response_ref'], o['trigger'], o['scope'],
                    o['recipe']) for o in occ]
    if len({e.evidence_id for e in evs}) != len(evs) or not evs:
        raise R.StopRun('round-1 evidence reconstruction invalid')
    return evs


def load_r3_rows():
    import sqlite3
    d = sqlite3.connect(R3_JOURNAL)
    resp = d.execute('select response from calls').fetchone()[0]
    d.close()
    rows = V2.parse_json_lenient(json.loads(resp)['content'])
    # program-minted IDs for retained; dedup inherits representative's ID
    by = {r['evidence_id']: r for r in rows}
    for r in rows:
        if r.get('disposition') == 'retained':
            r['knowledge_id'] = stable_id('knw', r['evidence_id'])
    for r in rows:
        if r.get('disposition') == 'deduplicated' and not r.get('knowledge_id'):
            r['knowledge_id'] = by[r['representative_id']]['knowledge_id']
    return rows


def main():
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    prod = P.load_frozen_inputs()
    s0 = R.parse_skill(prod['s0'])
    evidence = load_round1_evidence()
    ev_by_id = {e.evidence_id: e for e in evidence}
    rows = load_r3_rows()
    gate_rows = P.gate_rows_with_s0(prod, HIST_VAL_RUN)
    gate = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                           'test_repr': 'stdin/stdout'} for x in gate_rows}
    manifest = {
        'mode': 'live-glm-smallbatch', 'paid_authorized': True,
        'run_id': 'stage5-formal-20261217-A1-recovery-r4', 'arm': 'A1rec4', 'model': 'glm-5.2',
        'route': L.BASE_URL, 'response_models': ['glm-5.2'],
        'inputs': {'train.json': 'n/a', 'gate.json': 'n/a', 's0.md': R.hashed(prod['s0'].encode())},
        'max_attempts': MAX_CALLS, 'max_reserved_tokens': 200_000_000, 'output_cap_tokens': 20_000_000,
        'wall_seconds': 24 * 3600, 'framing_reserve': 1000, 'hint_mode': 'generic',
        'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
        'a1_system': {'select': SELECT_SYSTEM, 'compose': V2.COMPOSE_INTENT_SYSTEM},
        'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
        'role_caps': {**{k: v[0] for k, v in R.ROLE.items()}, 'select': SELECT_CAP},
        'recovery_of': 'stage5-formal-20261217-A1/round1',
        'changed': {'merge_max_tokens': [2000, 8192], 'r3_merge_frozen': True,
                    'independent_selection_call': {'cap': SELECT_CAP, 'keeps': 12},
                    'eliminated_rep_children': 'marked dropped, no lineage re-hang'},
        'version': VERSION,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'VERSION.json').write_text(json.dumps({
        'version': VERSION, 'script_sha256': sha256_file(__file__),
        'prod_v2_sha256': sha256_file(HERE / 'stage5_prod_v2.py'),
        'run_v1_sha256': sha256_file(HERE / 'stage5_run.py'),
        'patch_builder_sha256': sha256_file(HERE / 'stage5_patch_builder.py'),
        'select_cap': SELECT_CAP, 'parent_sha256': s0.sha256,
        'r3_journal_sha256': sha256_file(R3_JOURNAL),
        'evidence_count': len(evidence)}, indent=1))
    db = OUT / 'journal.sqlite'
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            _run(j, transport, manifest, s0, evidence, ev_by_id, rows, gate)
        except BaseException:
            import traceback
            traceback.print_exc()
            print('[A1rec4] CRASH', flush=True)
            raise
        finally:
            j.db.close()


def _run(j, transport, m, parent, evidence, ev_by_id, rows, gate):
    stored = j.db.execute('SELECT value FROM rounds WHERE round=1').fetchone()
    if stored:
        print('[A1rec4] already stored; nothing to redo', flush=True)
        return json.loads(stored[0])
    retained = [r for r in rows if r.get('disposition') == 'retained']
    n_eliminate = max(0, len(retained) - 12)
    items = [{'knowledge_id': r['knowledge_id'], 'qid': ev_by_id[r['evidence_id']].qid,
              'trigger': ev_by_id[r['evidence_id']].trigger[:300],
              'scope': ev_by_id[r['evidence_id']].scope[:300],
              'recipe': ev_by_id[r['evidence_id']].recipe[:400],
              'n_dedup_children': sum(1 for x in rows if x.get('disposition') == 'deduplicated'
                                      and x.get('representative_id') == r['evidence_id'])}
             for r in retained]
    prompt = R.canonical({'task': f'Return ONLY a JSON list of exactly {n_eliminate} knowledge_id strings '
                                  f'to eliminate (so {12} remain).', 'items': items})
    sel = guarded_request(j, transport, m, 1, 'select', '-', parent.sha256, m['a1_system']['select'],
                          prompt, cap_override=SELECT_CAP)
    sel_info = {'finish_reason': sel.get('finish_reason'),
                'completion_tokens': (sel.get('usage') or {}).get('completion_tokens')}
    err = None
    eliminated = []
    try:
        text = R.get_text(sel)
        parsed = V2.parse_json_lenient(text)
        if not isinstance(parsed, list) or len(parsed) != n_eliminate or not all(isinstance(x, str) for x in parsed):
            raise ValueError('selection shape invalid')
        valid_kids = {r['knowledge_id'] for r in retained}
        if set(parsed) - valid_kids or len(set(parsed)) != len(parsed):
            raise ValueError('selection ids invalid or duplicate')
        eliminated = parsed
    except (R.RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
        err = type(e).__name__
    j.artifact('1/select', {'eliminated': eliminated, 'error': err, **sel_info})
    print('[A1rec4] select err=', err, 'eliminated=', len(eliminated), sel_info, flush=True)
    if err:
        row = {'round': 1, 'parent_sha256': parent.sha256, 'candidate_sha256': parent.sha256,
               'committed_sha256': parent.sha256, 'skill': [asdict(c) for c in parent.clauses],
               'applied_patch': [], 'patch_error': f'select_error:{err}', 'merge_error': None,
               'accepted': False, 'best': 0, 'gate': {}, 'rescues': 0, 'true_regressions': 0,
               'candidate_infra': 0, 'spent': j.spent, 'select_error': err}
        _finish(j, row)
        return row
    elim_set = set(eliminated)
    # program builds the pool: eliminated retained -> dropped; their dedup children -> dropped (no re-hang)
    new_rows = []
    for r in rows:
        d = dict(r)
        if d.get('disposition') == 'retained' and d.get('knowledge_id') in elim_set:
            d['disposition'] = 'dropped'
            d['reason'] = (d.get('reason', '') + ' | eliminated by selection call (pool cap 12)').strip()
            d.pop('knowledge_id', None)
        elif d.get('disposition') == 'deduplicated' and d.get('representative_id') in {
                x['evidence_id'] for x in retained if x['knowledge_id'] in elim_set}:
            d['disposition'] = 'dropped'
            d['reason'] = (d.get('reason', '') + ' | representative eliminated by selection call').strip()
            d.pop('representative_id', None)
            d.pop('knowledge_id', None)
        new_rows.append(d)
    try:
        all_dec = check_decisions(tuple(evidence), tuple(Decision(**r) for r in new_rows), {})
        keep = [d for d in all_dec.values() if d.disposition == 'retained']
        if len(keep) > 12 or len({d.knowledge_id for d in keep}) != len(keep):
            raise ValueError('pool cap exceeded or duplicate knowledge ids')
        decisions = all_dec
        merge_error = None
    except (TypeError, KeyError, ValueError, AttributeError) as e:
        merge_error = type(e).__name__
        decisions = check_decisions(tuple(evidence), tuple(
            Decision(x.evidence_id, 'unknown', 'invalid merge output') for x in evidence), {})
    j.artifact('1/merge', {'decisions': [asdict(d) for d in decisions.values()], 'error': merge_error,
                           'from': 'r3 frozen decisions + selection call'})
    print('[A1rec4] merge validation err=', merge_error,
          'retained=', sum(d.disposition == 'retained' for d in decisions.values()), flush=True)
    if merge_error is not None:
        row = {'round': 1, 'parent_sha256': parent.sha256, 'candidate_sha256': parent.sha256,
               'committed_sha256': parent.sha256, 'skill': [asdict(c) for c in parent.clauses],
               'applied_patch': [], 'patch_error': f'merge_error:{merge_error}', 'merge_error': merge_error,
               'accepted': False, 'best': 0, 'gate': {}, 'rescues': 0, 'true_regressions': 0,
               'candidate_infra': 0, 'spent': j.spent}
        _finish(j, row)
        return row
    # compose
    records = {e.evidence_id: asdict(e) | {'id': e.evidence_id} for e in evidence}
    protected = frozenset({'s0/0', *(c.clause_id for c in parent.clauses if re.match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    patch_error, candidate, ops = None, parent, []
    cp = V2.build_compose_prompt(parent, decisions, records, protected)
    try:
        rr = guarded_request(j, transport, m, 1, 'compose', '-', parent.sha256,
                             m['a1_system']['compose'], cp)
        candidate, ops, created = V2.compose_from_intents(parent, R.get_text(rr), decisions, protected)
    except (R.RemoteFailure, R.StopRun, ValueError, KeyError, TypeError, AttributeError) as e:
        patch_error, candidate, ops = f'{type(e).__name__}: {e}'[:200], parent, []
    print('[A1rec4] compose patch_error=', patch_error, 'cand!=parent=', candidate.sha256 != parent.sha256,
          'ops=', len(ops), flush=True)
    scores = {}
    if candidate.sha256 != parent.sha256:
        for i, (qid, it) in enumerate(gate.items(), 1):
            scores[qid] = solve(j, transport, evaluator, m, 1, 'gate', it, candidate.render(),
                                parent.sha256)['hard']
            if i % 50 == 0:
                print(f'[A1rec4] gate {i}/{len(gate)}', flush=True)
    rescue = sum(gate[q]['s0_hard'] == 0 and v == 1 for q, v in scores.items())
    regress = sum(gate[q]['s0_hard'] == 1 and v == 0 for q, v in scores.items())
    uncertain = sum(gate[q]['s0_hard'] == 1 and v is None for q, v in scores.items())
    net = rescue - regress - uncertain
    accepted = bool(scores) and (net > 0 or (net == 0 and len(candidate.render()) < len(parent.render())))
    committed = candidate if accepted else parent
    row = {'round': 1, 'parent_sha256': parent.sha256, 'candidate_sha256': candidate.sha256,
           'committed_sha256': committed.sha256, 'skill': [asdict(c) for c in committed.clauses],
           'applied_patch': [asdict(p) for p in ops] if accepted else [],
           'patch_error': patch_error, 'merge_error': None, 'accepted': accepted,
           'best': net if accepted else 0, 'gate': scores, 'rescues': rescue,
           'true_regressions': regress, 'candidate_infra': sum(v is None for v in scores.values()),
           'eliminated': sorted(eliminated), 'candidate_changed': candidate.sha256 != parent.sha256,
           'spent': j.spent}
    _finish(j, row)
    print('[A1rec4] accepted=', accepted, 'net=', net, 'rescue=', rescue, 'regress=', regress,
          'uncertain=', uncertain, 'gate_n=', len(scores), flush=True)
    return row


def _finish(j, row):
    j.commit(1, row)
    (OUT / 'recovery_result.json').write_text(json.dumps(row, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()

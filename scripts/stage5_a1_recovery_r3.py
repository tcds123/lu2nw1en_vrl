"""A1 round-1 recovery stage 2: resend ONE merge call with the complete validator
requirements stated in the prompt (operator-authorized 2026-12-18), then if the merge
validates, continue automatically to Compose -> Patch Builder -> 337-Val Gate.

Preserved from stage 1 (never overwritten):
  outputs/stage5_formal_20261217/A1_recovery/   (first merge call: finish=stop, 4296 tok,
     34 retained without knowledge_id -> ValueError; artifact + journal kept intact)

What changes vs stage 1 (single variable + prompt completeness, authorized):
  * one extra Merge call (cap stays 8192, temperature 0.3, same evidence, same prior=[])
  * Merge prompt now explicitly states every validator constraint:
      - exactly one decision per evidence occurrence (all 39 ids, no missing/dup)
      - disposition in {retained,deduplicated,conflict,rejected,dropped,unknown}
      - non-empty reason
      - at most 12 retained (pool cap)
      - deduplicated -> representative_id must point to a retained evidence_id
      - selection criterion: keep only a knowledge item with a distinct trigger/scope/
        behaviour, non-equivalent, transferable; equivalent items deduplicate to one
        representative; uncertain -> unknown
      - knowledge_id is minted deterministically by the program (stable_id('knw', evidence_id))
  * everything else unchanged: same 12-cap, lineage, selection semantics, patch constraints.

New independent journal: outputs/stage5_formal_20261217/A1_recovery_r3/journal.sqlite
(call key A1rec3/1/merge/-/-). No Test access. A0 untouched.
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

import stage5_run as R  # noqa: E402  frozen v1 helpers
import stage5_prod_v2 as V2  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402
from stage5_knowledge_mock import Decision, Evidence, check_decisions, stable_id  # noqa: E402,F401

VERSION = 'stage5-a1-recovery-v3-merge-cap-strict'
OUT = ROOT / 'outputs/stage5_formal_20261217/A1_recovery_r3'
SRC_JOURNAL = ROOT / 'outputs/stage5_formal_20261217/A1/journal.sqlite'
HIST_VAL_RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'
MERGE_CAP = 8192
MAX_CALLS = 1 + 1 + 337

MERGE_SYSTEM_V2 = (
    'You are an APPS-Plus knowledge curator. Return one decision per evidence occurrence as a JSON list of '
    '{evidence_id, disposition, reason, knowledge_id?, representative_id?}. '
    'HARD REQUIREMENTS (all are validated by the program; any violation rejects the ENTIRE list): '
    '1) Exactly one decision for EVERY evidence_id listed, no missing and no duplicate evidence_id. '
    '2) disposition must be one of: retained, deduplicated, conflict, rejected, dropped, unknown. '
    '3) reason must be a non-empty explanation. '
    '4) At most 12 entries may have disposition=retained (pool cap). Choose the best <=12 distinct knowledge '
    'items if more than 12 look independently useful. '
    '5) Each deduplicated entry must set representative_id to the evidence_id of a retained entry, and its '
    'knowledge_id must equal that retained entry\'s knowledge_id. '
    '6) Do NOT set knowledge_id on retained entries unless you want to name it; the program mints a stable '
    'knowledge_id deterministically from the retained evidence_id when it is omitted (and copies it to '
    'deduplicated entries via representative_id). '
    'Selection rule: retain only evidence whose trigger, scope and behaviour are distinct, non-equivalent '
    'and transferable; deduplicate items equivalent on all three; if uncertain mark unknown and never merge '
    'two non-equivalent records.'
)


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guarded_request(j, transport, m, rnd, role, qid, parent, system, user, slot=None,
                    *, cap_override=None):
    cap, temperature = R.ROLE[role]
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


def validate_and_fill(raw_rows, evidence):
    """Deterministic knowledge_id fill + full unchanged validator (check_decisions + cap)."""
    rows = [dict(r) for r in raw_rows]
    by_ev = {r['evidence_id']: r for r in rows}
    for r in rows:
        if r.get('disposition') == 'retained' and not r.get('knowledge_id'):
            r['knowledge_id'] = stable_id('knw', r['evidence_id'])
    for r in rows:
        if r.get('disposition') == 'deduplicated' and not r.get('knowledge_id'):
            rep = by_ev.get(r.get('representative_id'))
            if rep is not None and rep.get('disposition') == 'retained':
                r['knowledge_id'] = rep['knowledge_id']
    decisions = tuple(Decision(**r) for r in rows)
    all_dec = check_decisions(evidence, decisions, {})
    keep = [d for d in all_dec.values() if d.disposition == 'retained']
    if len(keep) > 12 or len({d.knowledge_id for d in keep}) != len(keep):
        raise ValueError('pool cap exceeded or duplicate knowledge ids')
    return decisions, None


def main():
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    prod = P.load_frozen_inputs()
    s0 = R.parse_skill(prod['s0'])
    evidence = load_round1_evidence()
    gate_rows = P.gate_rows_with_s0(prod, HIST_VAL_RUN)
    gate = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                           'test_repr': 'stdin/stdout'} for x in gate_rows}
    manifest = {
        'mode': 'live-glm-smallbatch', 'paid_authorized': True,
        'run_id': 'stage5-formal-20261217-A1-recovery-r3', 'arm': 'A1rec3', 'model': 'glm-5.2',
        'route': L.BASE_URL, 'response_models': ['glm-5.2'],
        'inputs': {'train.json': 'n/a', 'gate.json': 'n/a', 's0.md': R.hashed(prod['s0'].encode())},
        'max_attempts': MAX_CALLS, 'max_reserved_tokens': 200_000_000, 'output_cap_tokens': 20_000_000,
        'wall_seconds': 24 * 3600, 'framing_reserve': 1000, 'hint_mode': 'generic',
        'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
        'a1_system': {'merge': MERGE_SYSTEM_V2, 'compose': V2.COMPOSE_INTENT_SYSTEM},
        'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
        'role_caps': {**{k: v[0] for k, v in R.ROLE.items()}, 'merge': MERGE_CAP},
        'recovery_of': 'stage5-formal-20261217-A1/round1',
        'changed': {'merge_max_tokens': [2000, MERGE_CAP],
                    'merge_prompt': 'validator constraints stated explicitly (pool cap 12, complete coverage, dedup lineage, selection rule)'},
        'version': VERSION,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'VERSION.json').write_text(json.dumps({
        'version': VERSION, 'script_sha256': sha256_file(__file__),
        'prod_v2_sha256': sha256_file(HERE / 'stage5_prod_v2.py'),
        'run_v1_sha256': sha256_file(HERE / 'stage5_run.py'),
        'patch_builder_sha256': sha256_file(HERE / 'stage5_patch_builder.py'),
        'merge_cap': MERGE_CAP, 'parent_sha256': s0.sha256,
        'merge_system_sha256': R.digest(MERGE_SYSTEM_V2),
        'evidence_count': len(evidence)}, indent=1))
    db = OUT / 'journal.sqlite'
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            _run(j, transport, manifest, s0, evidence, gate)
        except BaseException:
            import traceback
            traceback.print_exc()
            print('[A1rec3] CRASH', flush=True)
            raise
        finally:
            j.db.close()


def _run(j, transport, m, parent, evidence, gate):
    stored = j.db.execute('SELECT value FROM rounds WHERE round=1').fetchone()
    if stored:
        print('[A1rec3] round 1 already stored; nothing to redo', flush=True)
        return json.loads(stored[0])
    merge_rows = {}
    prompt = R.canonical({
        'task': ('Return one decision per occurrence as a JSON list with evidence_id, disposition, reason, '
                 'optional knowledge_id/representative_id. Every evidence_id must appear exactly once. '
                 'AT MOST 12 entries may have disposition=retained. YOU MUST RANK AND SELECT ONLY THE 12 MOST '
                 'USEFUL, DISTINCT, TRANSFERABLE knowledge items; any list with more than 12 retained is '
                 'REJECTED by the program. Prefer deduplicating/ dropping lower-value items over exceeding 12. '
                 'deduplicated entries must set representative_id to a retained evidence_id. '
                 'Deduplicate only equivalent trigger, scope and behavior; mark uncertain cases unknown.'),
        'evidence': [asdict(e) | {'evidence_id': e.evidence_id} for e in evidence],
        'prior': []})
    r = guarded_request(j, transport, m, 1, 'merge', '-', parent.sha256, m['a1_system']['merge'], prompt,
                        cap_override=MERGE_CAP)
    merge_rows['finish_reason'] = r.get('finish_reason')
    merge_rows['completion_tokens'] = (r.get('usage') or {}).get('completion_tokens')
    merge_error = None
    decisions = {}
    try:
        text = R.get_text(r)
        parsed = V2.parse_json_lenient(text)
        if not isinstance(parsed, list):
            raise ValueError('invalid merge shape')
        decisions, merge_error = validate_and_fill(parsed, tuple(evidence))
    except (R.RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
        merge_error = type(e).__name__
        decisions = check_decisions(tuple(evidence), tuple(
            Decision(x.evidence_id, 'unknown', 'invalid merge output') for x in evidence), {})
    j.artifact('1/merge', {'decisions': [asdict(d) for d in decisions.values()], 'error': merge_error,
                           'finish_reason': merge_rows.get('finish_reason'),
                           'completion_tokens': merge_rows.get('completion_tokens'),
                           'merge_truncated': merge_rows.get('finish_reason') == 'length'})
    print('[A1rec3] merge error=', merge_error, 'finish=', merge_rows,
          'retained=', sum(d.disposition == 'retained' for d in decisions.values()),
          'dedup=', sum(d.disposition == 'deduplicated' for d in decisions.values()), flush=True)
    if merge_error is not None:
        row = {'round': 1, 'parent_sha256': parent.sha256, 'candidate_sha256': parent.sha256,
               'committed_sha256': parent.sha256, 'skill': [asdict(c) for c in parent.clauses],
               'applied_patch': [], 'patch_error': f'merge_error:{merge_error}', 'merge_error': merge_error,
               'accepted': False, 'best': 0, 'gate': {}, 'rescues': 0, 'true_regressions': 0,
               'candidate_infra': 0, 'merge_finish_reason': merge_rows.get('finish_reason'),
               'merge_truncated': merge_rows.get('finish_reason') == 'length'}
        _finish(j, row)
        return row
    # compose (only when retained evidence exists)
    records = {}
    for (value,) in j.db.execute('SELECT value FROM artifacts'):
        for e in json.loads(value).get('occurrences', []):
            records[e['id']] = e
    protected = frozenset({'s0/0', *(c.clause_id for c in parent.clauses if re.match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    patch_error, candidate, ops, created = None, parent, [], []
    if any(d.disposition == 'retained' for d in decisions.values()):
        cp = V2.build_compose_prompt(parent, decisions, records, protected)
        try:
            rr = guarded_request(j, transport, m, 1, 'compose', '-', parent.sha256,
                                 m['a1_system']['compose'], cp)
            candidate, ops, created = V2.compose_from_intents(parent, R.get_text(rr), decisions, protected)
        except (R.RemoteFailure, R.StopRun, ValueError, KeyError, TypeError, AttributeError) as e:
            patch_error, candidate, ops = f'{type(e).__name__}: {e}'[:200], parent, []
    else:
        patch_error = 'PatchIntentError: no intents proposed (no retained evidence after merge)'
    print('[A1rec3] compose patch_error=', patch_error, 'cand!=parent=', candidate.sha256 != parent.sha256,
          'ops=', len(ops), flush=True)
    scores = {}
    if candidate.sha256 != parent.sha256:
        for i, (qid, it) in enumerate(gate.items(), 1):
            scores[qid] = solve(j, transport, evaluator, m, 1, 'gate', it, candidate.render(),
                                parent.sha256)['hard']
            if i % 50 == 0:
                print(f'[A1rec3] gate {i}/{len(gate)}', flush=True)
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
           'merge_finish_reason': merge_rows.get('finish_reason'),
           'merge_truncated': merge_rows.get('finish_reason') == 'length',
           'candidate_changed': candidate.sha256 != parent.sha256,
           'spent': j.spent}
    _finish(j, row)
    print('[A1rec3] accepted=', accepted, 'net=', net, 'rescue=', rescue, 'regress=', regress,
          'uncertain=', uncertain, 'gate_n=', len(scores), flush=True)
    return row


def _finish(j, row):
    j.commit(1, row)
    (OUT / 'recovery_result.json').write_text(json.dumps(row, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()

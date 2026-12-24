"""A1 round-1 minimal recovery (authorized 2026-12-18).

Why: A1 formal run produced candidate == parent in both rounds because the merge call was
truncated at max_tokens=2000 (finish_reason=length) and returned invalid JSON; all evidence
fell back to unknown, compose returned [], patch builder had no intents, and the 337-Val
gate was skipped by design (gate == {}, net default 0).

What this does (minimal, nothing else changes):
  * merge role cap ONLY: 2000 -> 8192 tokens (temperature stays 0.3, prompt unchanged,
    a1_merge validation unchanged from stage5_prod_v2).
  * reconstruct the 39 round-1 Evidence occurrences from the AUTHORITATIVE A1 journal
    (0 extra training calls; rewrite/train/parent/distill are NOT re-executed).
  * 1 merge call -> 1 compose call (only if merge yields retained evidence) -> if candidate
    is a legal non-empty Skill with sha != parent, run the 337 eligible Val gate with the
    SAME formula and thresholds as the formal run (net = rescue - regress - uncertain;
    accepted iff net > 0 or (net == 0 and shorter)).
  * record finish_reason / completion_tokens on merge + explicit merge_truncated flag.

New version + own journal in outputs/stage5_formal_20261217/A1_recovery/; original A1
journal and A0 run are never modified. No Test path is touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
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
from stage5_knowledge_mock import Decision, Evidence, check_decisions  # noqa: E402,F401

VERSION = 'stage5-a1-recovery-v1'
OUT = ROOT / 'outputs/stage5_formal_20261217/A1_recovery'
SRC_JOURNAL = ROOT / 'outputs/stage5_formal_20261217/A1/journal.sqlite'
HIST_VAL_RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'
MERGE_CAP = 8192
MAX_CALLS = 2 + 337


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guarded_request(j, transport, m, rnd, role, qid, parent, system, user, slot=None,
                    *, cap_override=None):
    """Same request construction as stage5_run.request, with an explicit recovery cap.

    The journal already stores the exact request body; this wrapper only replaces the
    role cap for the merge role (the single authorized change).
    """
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


def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'reason': r.fail_reason or r.error_type,
            'infra': r.infra}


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


def main():
    assert not os.environ.get('S5_RECOVERY_DRY', '')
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
        'run_id': 'stage5-formal-20261217-A1-recovery-r1', 'arm': 'A1rec', 'model': 'glm-5.2',
        'route': L.BASE_URL, 'response_models': ['glm-5.2'],
        'inputs': {'train.json': 'n/a', 'gate.json': 'n/a', 's0.md': R.hashed(prod['s0'].encode())},
        'max_attempts': MAX_CALLS, 'max_reserved_tokens': 200_000_000, 'output_cap_tokens': 20_000_000,
        'wall_seconds': 24 * 3600, 'framing_reserve': 1000, 'hint_mode': 'generic',
        'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
        'a1_system': {'merge': P.A1_MERGE_SYSTEM, 'compose': V2.COMPOSE_INTENT_SYSTEM},
        'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
        'role_caps': {**{k: v[0] for k, v in R.ROLE.items()}, 'merge': MERGE_CAP},
        'recovery_of': 'stage5-formal-20261217-A1/round1',
        'changed': {'merge_max_tokens': [2000, MERGE_CAP]},
        'version': VERSION,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'VERSION.json').write_text(json.dumps({
        'version': VERSION, 'script_sha256': sha256_file(__file__),
        'prod_v2_sha256': sha256_file(HERE / 'stage5_prod_v2.py'),
        'run_v1_sha256': sha256_file(HERE / 'stage5_run.py'),
        'patch_builder_sha256': sha256_file(HERE / 'stage5_patch_builder.py'),
        'merge_cap': MERGE_CAP, 'parent_sha256': s0.sha256,
        'evidence_count': len(evidence)}, indent=1))
    db = OUT / 'journal.sqlite'
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            result = _run(j, transport, manifest, s0, evidence, gate)
        except BaseException:
            import traceback
            traceback.print_exc()
            print('[A1rec] CRASH', flush=True)
            raise
        finally:
            j.db.close()


def _deterministic_decisions(raw_rows, evidence):
    """Fill missing knowledge_id deterministically (operator-approved 2026-12-18).

    GLM omitted the optional knowledge_id on every retained row (34) and on the 5 dedup
    rows; representative_id links are intact. Program mints knw id = stable_id('knw',
    evidence_id) for retained rows and copies it to dedup rows via representative_id.
    All other checks stay in check_decisions (disposition set, rationale, dedup lineage,
    pool cap, unique knowledge ids). Nothing semantic is repaired or invented.
    """
    from stage5_knowledge_mock import Decision, check_decisions, stable_id
    rows = [dict(r) for r in raw_rows]
    by_ev = {r['evidence_id']: r for r in rows}
    kid_of = {}
    for r in rows:
        if r.get('disposition') == 'retained':
            if not r.get('knowledge_id'):
                r['knowledge_id'] = stable_id('knw', r['evidence_id'])
            kid_of[r['evidence_id']] = r['knowledge_id']
    for r in rows:
        if r.get('disposition') == 'deduplicated':
            rep = by_ev.get(r.get('representative_id'))
            if rep is None or rep.get('disposition') != 'retained':
                raise ValueError('dedup representative missing after id fill')
            if not r.get('knowledge_id'):
                r['knowledge_id'] = rep.get('knowledge_id') or kid_of.get(rep['evidence_id'])
    semantics = [{k: v for k, v in r.items() if k not in ('knowledge_id',)} for r in rows]
    decisions = tuple(Decision(**r) for r in rows)
    all_dec = check_decisions(evidence, decisions, {})
    keep = [d for d in all_dec.values() if d.disposition == 'retained']
    if len(keep) > 12 or len({d.knowledge_id for d in keep}) != len(keep):
        raise ValueError('pool cap exceeded or duplicate knowledge ids')
    return decisions, None, semantics


def _run(j, transport, m, parent, evidence, gate):
    stored = j.db.execute('SELECT value FROM rounds WHERE round=1').fetchone()
    if stored:
        print('[A1rec] round 1 already stored; nothing to redo', flush=True)
        return json.loads(stored[0])
    # --- merge (1 call, 8192 cap) ---
    merge_rows = {}
    raw_rows = {}

    def merge_call(role, prompt):
        r = guarded_request(j, transport, m, 1, role, '-', parent.sha256, m['a1_system'][role], prompt,
                            cap_override=MERGE_CAP)
        merge_rows['finish_reason'] = r.get('finish_reason')
        merge_rows['completion_tokens'] = (r.get('usage') or {}).get('completion_tokens')
        # keep the exact raw response text for the artifact (audit trail)
        raw_rows['content'] = r.get('content')
        return r

    # A1 journal already holds the successful merge call (A1rec/1/merge/-/-); journal.call
    # returns the cached receipt, no new paid call happens on re-run.
    try:
        r = merge_call('merge', None)
        text = R.get_text(r)
        parsed = V2.parse_json_lenient(text)
        if not isinstance(parsed, list):
            raise ValueError('invalid merge shape')
        decisions, merge_error, semantics = _deterministic_decisions(parsed, tuple(evidence))
    except (R.RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
        semantics, merge_error = [], type(e).__name__
        decisions = {d.evidence_id: d for d in
                     __import__('stage5_knowledge_mock').check_decisions(
                         tuple(evidence), tuple(Decision(e2.evidence_id, 'unknown', 'invalid merge output')
                                                for e2 in evidence), {})}
    j.artifact('1/merge', {'decisions': [asdict(d) for d in decisions.values()], 'error': merge_error,
                           'finish_reason': merge_rows.get('finish_reason'),
                           'completion_tokens': merge_rows.get('completion_tokens'),
                           'merge_truncated': merge_rows.get('finish_reason') == 'length',
                           'knowledge_id_fill': 'stable_id(knw, evidence_id) for retained; dedup via representative_id',
                           'semantics': semantics})
    print('[A1rec] merge error=', merge_error, 'finish=', merge_rows,
          'retained=', sum(d.disposition == 'retained' for d in decisions.values()), flush=True)
    if merge_error is not None:
        row = {'round': 1, 'parent_sha256': parent.sha256, 'candidate_sha256': parent.sha256,
               'committed_sha256': parent.sha256, 'skill': [asdict(c) for c in parent.clauses],
               'applied_patch': [], 'patch_error': f'merge_error:{merge_error}', 'merge_error': merge_error,
               'accepted': False, 'best': 0, 'gate': {}, 'rescues': 0, 'true_regressions': 0,
               'candidate_infra': 0, 'merge_finish_reason': merge_rows.get('finish_reason'),
               'merge_truncated': merge_rows.get('finish_reason') == 'length'}
        j.commit(1, row)
        (OUT / 'recovery_result.json').write_text(json.dumps(row, indent=1, ensure_ascii=False))
        return row
    # --- compose (1 call) ---
    records = {}
    for (value,) in j.db.execute('SELECT value FROM artifacts'):
        for e in json.loads(value).get('occurrences', []):
            records[e['id']] = e
    protected = frozenset({'s0/0', *(c.clause_id for c in parent.clauses if __import__('re').match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    patch_error, candidate, ops, created = None, parent, [], []
    if any(d.disposition == 'retained' for d in decisions.values()):
        prompt = V2.build_compose_prompt(parent, decisions, records, protected)
        def compose_call(role, p):
            return guarded_request(j, transport, m, 1, role, '-', parent.sha256, m['a1_system'][role], p)
        try:
            candidate, ops, created = V2.compose_from_intents(
                parent, R.get_text(compose_call('compose', prompt)), decisions, protected)
        except (R.RemoteFailure, R.StopRun, ValueError, KeyError, TypeError, AttributeError) as e:
            patch_error, candidate, ops = f'{type(e).__name__}: {e}'[:200], parent, []
    else:
        patch_error = 'PatchIntentError: no intents proposed (no retained evidence after merge)'
    # --- 337-Val gate only if a legal non-empty candidate differs from parent ---
    scores = {}
    if candidate.sha256 != parent.sha256:
        for qid, it in gate.items():
            scores[qid] = solve(j, transport, evaluator, m, 1, 'gate', it, candidate.render(),
                                parent.sha256)['hard']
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
           'candidate_preview_len': len(candidate.render()), 'spent': j.spent}
    j.commit(1, row)
    (OUT / 'recovery_result.json').write_text(json.dumps(row, indent=1, ensure_ascii=False))
    print('[A1rec] accepted=', accepted, 'net=', net, 'rescue=', rescue, 'regress=', regress,
          'cand!=parent=', candidate.sha256 != parent.sha256, 'patch_error=', patch_error, flush=True)
    return row


if __name__ == '__main__':
    main()

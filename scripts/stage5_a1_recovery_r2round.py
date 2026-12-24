"""A1 round-2 (on the recovered round-1 committed parent 4dd1fea6...) for the weekend plan.

Prereq: A1 recovery round 1 accepted (net=+15) → new parent Skill = 4dd1fea6...
This runs the SAME formal protocol for round 2, with the recovered parent:
  * 70 Train qids = formal A1 manifest round_qids[1] (same frozen order, overlap 0 with round 1)
  * parent solve -> 4 rewrites -> 4 train solves -> A1 distill (anchored only on current_fail)
  * Merge: full a1_merge once; if the output cannot be validated ONLY because retained > 12 or
    missing knowledge_id (deterministic format), do NOT resend the full merge: use the
    operator-approved decoupled independent selection call (cap 1024) to select the
    excess knowledge_ids to drop. Truncation (finish_reason=length) is retried once with
    cap 8192 (authorized in weekend plan: "输出截断最多提高 cap 重试一次").
  * Compose -> Patch Builder -> 337-Val Gate; acceptance: net > prev_best (15) or (== and shorter).
  * Journal/version separate: outputs/stage5_formal_20261217/A1_r2_recovery/
No Test access. A0 untouched.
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
sys.path.insert(0, str(HERE)); sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R  # noqa: E402
import stage5_prod_v2 as V2  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402
from stage5_knowledge_mock import Decision, Evidence, check_decisions, stable_id  # noqa: E402,F401

VERSION = 'stage5-a1-r2-recovery-v1'
OUT = ROOT / 'outputs/stage5_formal_20261217/A1_r2_recovery'
A1_JOURNAL = ROOT / 'outputs/stage5_formal_20261217/A1/journal.sqlite'
R4_RESULT = ROOT / 'outputs/stage5_formal_20261217/A1_recovery_r4/recovery_result.json'
R4_JOURNAL = ROOT / 'outputs/stage5_formal_20261217/A1_recovery_r4/journal.sqlite'
HIST_TRAIN_CACHE = ROOT / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json'
HIST_VAL_RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'
G = 4
MERGE_CAP = 8192
SELECT_CAP = 1024
MAX_CALLS = 70 * 9 + 1 + 1 + 12 + 1 + 337  # generous
SELECT_SYSTEM = (
    'You are an APPS-Plus knowledge curator. You will receive candidate retained knowledge items '
    '(each has a knowledge_id = stable program id, qid, trigger, scope, recipe). '
    'Return ONLY a JSON list of the knowledge_id strings that should be ELIMINATED so that at most 12 '
    'remain. Return exactly len(items)-12 ids. Choose the weakest / most overlapping / least transferable '
    'items. Output a JSON array of strings such as ["knw:...."]. No explanations.'
)


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'reason': r.fail_reason or r.error_type,
            'infra': r.infra}


def g_request(j, transport, m, rnd, role, qid, parent, system, user, slot=None, cap_override=None):
    cap, temperature = R.ROLE.get(role, (SELECT_CAP, 0.3))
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


def solve(j, transport, evaluator, m, rnd, role, item, text, parent_hash, slot=None):
    section = f'## Skill\n{text.strip()}\n\n' if text.strip() else ''
    response = g_request(j, transport, m, rnd, role, str(item['id']), parent_hash,
                         m['solver_system_template'].format(skill_section=section), item['solver_user'], slot)
    if not isinstance(response.get('content'), str) or response.get('infra'):
        return {'hard': None, 'soft': 0., 'reason': 'infra', 'response': response}
    result = evaluator(item, response['content'])
    if (result['hard'] not in (0, 1, None) or not 0 <= result['soft'] <= 1 or
            not isinstance(result['reason'], str)):
        raise R.StopRun('invalid judge status')
    return {**result, 'response': response}


def fill_ids(raw_rows, evidence):
    rows = [dict(r) for r in raw_rows]
    by = {r['evidence_id']: r for r in rows}
    for r in rows:
        if r.get('disposition') == 'retained' and not r.get('knowledge_id'):
            r['knowledge_id'] = stable_id('knw', r['evidence_id'])
    for r in rows:
        if r.get('disposition') == 'deduplicated' and not r.get('knowledge_id'):
            rep = by.get(r.get('representative_id'))
            if rep is not None and rep.get('disposition') == 'retained':
                r['knowledge_id'] = rep['knowledge_id']
    all_dec = check_decisions(evidence, tuple(Decision(**r) for r in rows), {})
    keep = [d for d in all_dec.values() if d.disposition == 'retained']
    return all_dec, keep


def main():
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    prod = P.load_frozen_inputs()
    s0 = R.parse_skill(prod['s0'])
    r4 = json.loads(R4_RESULT.read_text())
    parent = R.skill_from(r4['skill'])
    assert parent.sha256 == r4['committed_sha256']
    prev_best = r4['best']
    # prior pool from r4 merge decisions
    import sqlite3
    j4 = sqlite3.connect(R4_JOURNAL)
    pool = json.loads(j4.execute("select value from artifacts where id='1/merge'").fetchone()[0])['decisions']
    j4.close()
    a1m = json.loads(sqlite3.connect(A1_JOURNAL).execute("select v from meta where k='manifest'").fetchone()[0])
    qids = a1m['round_qids'][1]
    train = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                            'test_repr': 'stdin/stdout', 's0_soft': 0.0} for x in prod['train']}
    hist = json.loads(HIST_TRAIN_CACHE.read_text())
    gate_rows = P.gate_rows_with_s0(prod, HIST_VAL_RUN)
    gate = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                           'test_repr': 'stdin/stdout'} for x in gate_rows}
    protected = frozenset({'s0/0', *(c.clause_id for c in s0.clauses if re.match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    manifest = {
        'mode': 'live-glm-smallbatch', 'paid_authorized': True,
        'run_id': 'stage5-formal-20261217-A1-r2-recovery', 'arm': 'A1r2', 'model': 'glm-5.2',
        'route': L.BASE_URL, 'response_models': ['glm-5.2'],
        'inputs': {'train.json': 'n/a', 'gate.json': 'n/a', 's0.md': R.hashed(prod['s0'].encode())},
        'max_attempts': MAX_CALLS, 'max_reserved_tokens': 500_000_000, 'output_cap_tokens': 40_000_000,
        'wall_seconds': 24 * 3600, 'framing_reserve': 1000, 'hint_mode': 'generic',
        'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
        'a1_system': {'distill': P.A1_DISTILL_SYSTEM, 'merge': P.A1_MERGE_SYSTEM, 'compose': V2.COMPOSE_INTENT_SYSTEM,
                      'select': SELECT_SYSTEM},
        'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
        'role_caps': {**{k: v[0] for k, v in R.ROLE.items()}, 'merge': MERGE_CAP, 'select': SELECT_CAP},
        'recovery_of': 'stage5-formal-20261217-A1/round2 on recovered parent',
        'parent_sha256': parent.sha256, 'prev_best': prev_best,
        'changed': {'merge_max_tokens': [2000, MERGE_CAP],
                    'decoupled_selection': 'if retained>12 use independent selection call cap 1024 (no full resend)',
                    'truncation_retry': 'merge cap retried once at 8192 if finish_reason=length'},
        'version': VERSION,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'VERSION.json').write_text(json.dumps({
        'version': VERSION, 'script_sha256': sha256_file(__file__),
        'prod_v2_sha256': sha256_file(HERE / 'stage5_prod_v2.py'),
        'run_v1_sha256': sha256_file(HERE / 'stage5_run.py'),
        'patch_builder_sha256': sha256_file(HERE / 'stage5_patch_builder.py'),
        'parent_sha256': parent.sha256, 'prev_best': prev_best,
        'train_qids': qids, 'prior_pool_retained': sum(1 for d in pool if d.get('disposition') == 'retained')},
        indent=1))
    db = OUT / 'journal.sqlite'
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            _T[0] = transport
            _run(j, transport, manifest, parent, train, gate, protected, qids, pool, hist, prev_best)
        finally:
            j.db.close()


def _run(j, transport, m, parent, train, gate, protected, qids, prior_pool, hist, prev_best):
    rnd = 2
    stored = j.db.execute('SELECT value FROM rounds WHERE round=?', (rnd,)).fetchone()
    if stored:
        print('[A1r2] already stored; nothing to redo', flush=True)
        return json.loads(stored[0])
    old = R.legacy_functions(R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes(), _legacy_llm(j, m, parent))
    evidence, item_obs = [], []
    for qid in qids:
        it = train[qid]
        try:
            p = R.solve(j, transport, evaluator, m, rnd, 'parent', it, parent.render(), parent.sha256)
        except R.StopRun:
            raise
        h = hist.get(str(qid)) or {}
        hh = h.get('hard') if h.get('agent_ok') else None
        p['state'] = V2.classify_parent({'hard': p['hard'], 'infra': p.get('reason') == 'infra' or p['hard'] is None}, hh)
        candidates = []
        pool_text = R.canonical([x for x in prior_pool if x.get('disposition') == 'retained'])
        for slot in range(G):
            hint = f'Produce variation #{slot+1}: take a slightly different angle on the failure modes.'
            user = old['make_rewriter_user'](parent.render(), it['question'], it.get('test_repr', 'stdin/stdout'),
                                             pool_text, hint)
            try:
                res = R.request(j, transport, m, rnd, 'rewrite', qid, parent.sha256, old['REWRITER_SYSTEM'], user, slot)
                c = old['clean_skill_text'](res['content'], parent.render()) if (
                    isinstance(res.get('content'), str) and not res.get('infra')) else parent.render()
            except R.StopRun:
                raise
            candidates.append(c)
        variants = []
        for slot, cand in enumerate(candidates):
            try:
                v = R.solve(j, transport, evaluator, m, rnd, 'train', it, cand, parent.sha256, slot)
            except R.StopRun:
                raise
            variants.append({'slot': slot, 'skill': cand, 'hard': v['hard'], 'pass': v['soft'],
                             'delta': v['soft'] - it.get('s0_soft', 0.0),
                             'real': cand.strip() != parent.render().strip(), 'reason': v['reason']})
        rescues = [v['slot'] for v in variants if v['hard'] == 1 and v['real']]
        if p['state'] != V2.FAIL_CURRENT:
            es, err = [], f'not_anchored:{p["state"]}'
        else:
            def stage(role, prompt, _q=qid):
                return R.request(j, transport, m, rnd, role, _q, parent.sha256, m['a1_system'][role], prompt)
            es, err = V2.a1_distill(m, rnd, qid, p, variants, stage)
            evidence.extend(es)
        j.artifact(f'{rnd}/distill/{qid}', {'occurrences': [asdict(e) | {'id': e.evidence_id} for e in es],
                                            'error': err, 'parent_state': p['state']})
        item_obs.append({'qid': qid, 'parent_state': p['state'], 'parent_hard': p['hard'],
                         'candidate_rescues': rescues, 'n_candidates_real': sum(v['real'] for v in variants)})
        print(f"[A1r2] r{rnd} {qid} state={p['state']} rescues={rescues}", flush=True)
    # ---- merge (decoupled) ----
    records = {}
    for (value,) in j.db.execute('SELECT value FROM artifacts'):
        for e in json.loads(value).get('occurrences', []):
            records[e['id']] = e
    for e in evidence:
        records.setdefault(e.evidence_id, asdict(e) | {'id': e.evidence_id})
    merge_error, decisions, sel_eliminated = None, None, []
    raw_rows = None
    if not evidence:
        decisions = check_decisions((), (), {})
    else:
        def merge_prompt():
            return R.canonical({'task': 'Return one decision per occurrence as JSON list with evidence_id, disposition, '
                                        'reason, optional knowledge_id/representative_id. Deduplicate only equivalent '
                                        'trigger, scope and behavior; mark uncertain cases unknown.',
                                'evidence': [asdict(e) | {'evidence_id': e.evidence_id} for e in evidence],
                                'prior': prior_pool})
        try:
            r = g_request(j, transport, m, rnd, 'merge', '-', parent.sha256, m['a1_system']['merge'], merge_prompt())
            if r.get('finish_reason') == 'length':
                r = g_request(j, transport, m, rnd, 'merge', '-', parent.sha256, m['a1_system']['merge'],
                              merge_prompt() + ' ', cap_override=MERGE_CAP)
            text = R.get_text(r)
            parsed = V2.parse_json_lenient(text)
            if not isinstance(parsed, list):
                raise ValueError('invalid merge shape')
            raw_rows = parsed
            all_dec, keep = fill_ids(parsed, tuple(evidence))
            if len(keep) > 12 or len({d.knowledge_id for d in keep}) != len(keep):
                # decoupled selection: ask which (len-12) knowledge ids to eliminate
                n_elim = len(keep) - 12
                rk = [x for x in parsed if x.get('disposition') == 'retained']
                byid = {e.evidence_id: e for e in evidence}
                items = [{'knowledge_id': x['knowledge_id'], 'qid': byid[x['evidence_id']].qid,
                          'trigger': byid[x['evidence_id']].trigger[:300],
                          'scope': byid[x['evidence_id']].scope[:300],
                          'recipe': byid[x['evidence_id']].recipe[:400]} for x in rk]
                sel = g_request(j, transport, m, rnd, 'select', '-', parent.sha256, m['a1_system']['select'],
                                R.canonical({'task': f'Return ONLY a JSON list of exactly {n_elim} knowledge_id strings to eliminate (so 12 remain).',
                                             'items': items}), cap_override=SELECT_CAP)
                elim = V2.parse_json_lenient(R.get_text(sel))
                valid = {x['knowledge_id'] for x in rk}
                if not isinstance(elim, list) or len(elim) != n_elim or set(elim) - valid or len(set(elim)) != len(elim):
                    raise ValueError('selection output invalid')
                sel_eliminated = elim
                elim_ev = {x['evidence_id'] for x in rk if x['knowledge_id'] in set(elim)}
                new_rows = []
                for x in parsed:
                    d = dict(x)
                    if d.get('disposition') == 'retained' and d.get('knowledge_id') in set(elim):
                        d['disposition'] = 'dropped'
                        d['reason'] = (d.get('reason', '') + ' | eliminated by selection call (pool cap 12)').strip()
                        d.pop('knowledge_id', None)
                    elif d.get('disposition') == 'deduplicated' and d.get('representative_id') in elim_ev:
                        d['disposition'] = 'dropped'
                        d['reason'] = (d.get('reason', '') + ' | representative eliminated').strip()
                        d.pop('representative_id', None)
                        d.pop('knowledge_id', None)
                    new_rows.append(d)
                all_dec = check_decisions(tuple(evidence), tuple(Decision(**x) for x in new_rows), {})
                keep = [d for d in all_dec.values() if d.disposition == 'retained']
                if len(keep) > 12 or len({d.knowledge_id for d in keep}) != len(keep):
                    raise ValueError('pool cap exceeded after selection')
                j.artifact(f'{rnd}/select', {'eliminated': elim})
            decisions = all_dec
        except (R.RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
            merge_error = type(e).__name__
            decisions = check_decisions(tuple(evidence), tuple(
                Decision(x.evidence_id, 'unknown', 'invalid merge output') for x in evidence), {})
    j.artifact(f'{rnd}/merge', {'decisions': [asdict(d) for d in decisions.values()], 'error': merge_error,
                               'selection_eliminated': sel_eliminated})
    print(f'[A1r2] merge error={merge_error} retained={sum(d.disposition=="retained" for d in decisions.values())}', flush=True)
    # ---- compose ----
    candidate, ops, patch_error = parent, [], None
    try:
        if any(d.disposition == 'retained' for d in decisions.values()):
            cp = V2.build_compose_prompt(parent, decisions, records, protected)
            rr = g_request(j, transport, m, rnd, 'compose', '-', parent.sha256, m['a1_system']['compose'], cp)
            candidate, ops, created = V2.compose_from_intents(parent, R.get_text(rr), decisions, protected)
        else:
            patch_error = 'PatchIntentError: no intents proposed (no retained evidence after merge)'
    except (R.RemoteFailure, R.StopRun, ValueError, KeyError, TypeError, AttributeError) as e:
        patch_error, candidate, ops = f'{type(e).__name__}: {e}'[:200], parent, []
    print(f'[A1r2] compose patch_error={patch_error} cand!=parent={candidate.sha256 != parent.sha256} ops={len(ops)}', flush=True)
    # ---- gate ----
    scores = {}
    if candidate.sha256 != parent.sha256:
        for i, (qid, it) in enumerate(gate.items(), 1):
            try:
                scores[qid] = R.solve(j, transport, evaluator, m, rnd, 'gate', it, candidate.render(),
                                      parent.sha256)['hard']
            except R.StopRun:
                raise
            if i % 50 == 0:
                print(f'[A1r2] gate {i}/{len(gate)}', flush=True)
    rescue = sum(gate[q]['s0_hard'] == 0 and v == 1 for q, v in scores.items())
    regress = sum(gate[q]['s0_hard'] == 1 and v == 0 for q, v in scores.items())
    uncertain = sum(gate[q]['s0_hard'] == 1 and v is None for q, v in scores.items())
    net = rescue - regress - uncertain
    accepted = bool(scores) and (net > prev_best or (net == prev_best and len(candidate.render()) < len(parent.render())))
    committed = candidate if accepted else parent
    row = {'round': rnd, 'parent_sha256': parent.sha256, 'candidate_sha256': candidate.sha256,
           'committed_sha256': committed.sha256, 'skill': [asdict(c) for c in committed.clauses],
           'applied_patch': [asdict(p) for p in ops] if accepted else [],
           'patch_error': patch_error, 'merge_error': merge_error, 'accepted': accepted,
           'best': net if accepted else prev_best, 'net': net, 'prev_best': prev_best,
           'gate': scores, 'rescues': rescue, 'true_regressions': regress,
           'candidate_infra': sum(v is None for v in scores.values()),
           'selection_eliminated': sel_eliminated, 'items': item_obs,
           'n_validated_evidence': len(evidence), 'spent': j.spent,
           'candidate_changed': candidate.sha256 != parent.sha256}
    j.commit(rnd, row)
    (OUT / 'round2_result.json').write_text(json.dumps(row, indent=1, ensure_ascii=False))
    print(f'[A1r2] accepted={accepted} net={net} prev_best={prev_best} rescue={rescue} regress={regress} '
          f'uncertain={uncertain} gate_n={len(scores)} committed={committed.sha256[:12]}', flush=True)
    return row


def _legacy_llm(j, m, parent):
    scope = {'rnd': 0, 'qid': '-'}
    def llm(system, user, *, max_tokens, temperature, stage):
        role = stage.removeprefix('tf_')
        if R.ROLE[role] != (max_tokens, temperature):
            raise R.StopRun('old role cap or temperature changed')
        return R.get_text(R.request(j, _T[0], m, scope['rnd'], role, scope['qid'], parent.sha256,
                                    system, user))
    return llm


_T = [None]


if __name__ == '__main__':
    main()

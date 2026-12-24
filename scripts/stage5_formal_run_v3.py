"""Stage 5 formal A0/A1 experiment — runner v3 (fixes key-scope and A1 merge issues).

Versioned fixes vs stage5_formal_run.py (original records kept in outputs/stage5_formal_20261217):
  F1  Legacy A0 llm call keys: _legacy_llm scope was fixed {rnd:0, qid:'-'} so all legacy
      distill/merge/compose calls collided on one journal key -> identity drift -> 69/70 distill
      failed in R1 and R2 merge/compose reused R1 receipts. Fixed: scope is set per call
      ({rnd:rnd, qid:qid} for distill, {rnd:rnd, qid:'-'} for merge/compose).
  F2  A1 merge output cap: ROLE['merge'] 2000 -> 8192 (truncation was length-caused). Prompt,
      temperature, validator unchanged.
  F3  Decoupled capacity selection for A1: if merge yields a valid decision list but >12
      retained (pool cap), run ONE independent selection call (cap 1024) that returns the
      knowledge_ids to eliminate, instead of resending the full merge. Program fills
      knowledge_id deterministically (stable_id('knw', evidence_id)); dedup inherits rep id;
      eliminated reps + their dedup children are marked dropped (lineage not re-hung).
  F4  Truncation retry (both arms, once): if a legacy/merge call ends with finish_reason=length,
      retry once with cap doubled (max 8192) under a distinct key suffix '#c2'.
  F5  A1 round 2 carries prior retained pool as `prior` into merge, and A0 carries prior pool
      string across rounds (as originally intended).
  F6  A1 R1/R2 accepted iff net > best (or equal and shorter), best carried across rounds.

Everything else (qids, g=4, S0, temps, Net formula, gate 337, evaluator sandbox, journal,
prompts) identical to the frozen protocol. Own output dir, own run_id.
Usage: python scripts/stage5_formal_run_v3.py A0|A1
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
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
from stage5_knowledge_mock import Decision, Evidence, check_decisions, digest, stable_id  # noqa: E402,F401

VERSION = 'stage5-formal-v3'
TRAIN_N = int(os.environ.get('S5_TRAIN_N', 70))
ROUNDS = int(os.environ.get('S5_ROUNDS', 2))
G = int(os.environ.get('S5_G', 4))
OUT_ROOT = ROOT / 'outputs/stage5_formal_20261219'
HIST_TRAIN_CACHE = ROOT / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json'
HIST_VAL_RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'
MERGE_CAP = 8192
SELECT_CAP = 1024
SELECT_SYSTEM = (
    'You are an APPS-Plus knowledge curator. You will receive candidate retained knowledge items '
    '(each has a knowledge_id = stable program id, qid, trigger, scope, recipe). '
    'Return ONLY a JSON list of the knowledge_id strings that should be ELIMINATED so that at most 12 '
    'remain. Return exactly len(items)-12 ids. Choose the weakest / most overlapping / least transferable '
    'items. Output a JSON array of strings such as ["knw:...."]. No explanations.'
)


class SystemicStop(RuntimeError):
    pass


def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'reason': r.fail_reason or r.error_type,
            'infra': r.infra}


def training_order(fail_qids):
    import random
    rng = random.Random(42)
    pool = sorted(fail_qids, key=int)
    rng.shuffle(pool)
    order = pool * ((ROUNDS * TRAIN_N) // len(pool) + 2)
    return [order[i * TRAIN_N:(i + 1) * TRAIN_N] for i in range(ROUNDS)]


_T = [None]


def call_role(j, transport, m, rnd, role, qid, parent, system, user, slot=None, cap_override=None,
              key_suffix=''):
    cap, temperature = R.ROLE.get(role, (SELECT_CAP, 0.3))
    if cap_override is not None:
        cap = cap_override
    if role == 'rewrite':
        temperature = R.TEMP[slot]
    body = {'model': m['model'], 'chat_template_kwargs': {'enable_thinking': False},
            'stream': True, 'temperature': temperature, 'max_tokens': cap,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    key = f'{m["arm"]}/{rnd}/{role}/{qid}/{slot if slot is not None else "-"}{key_suffix}'
    payload = {'route': m['route'], 'role': role, 'qid': qid, 'round': rnd, 'slot': slot,
               'parent_sha256': parent, 'prompt_skill_sha256': R.digest(system), 'attempt': 1, 'body': body}
    out = j.call(key, payload, transport)
    if not out.get('infra') and out.get('model') not in m['response_models']:
        raise SystemicStop(f'missing or mismatched model echo: {key}')
    return out


def call_with_truncation_retry(j, transport, m, rnd, role, qid, parent, system, user, slot=None,
                               cap_override=None):
    """F4: if output ends with finish_reason=length, retry ONCE with doubled cap (<=8192)."""
    r = call_role(j, transport, m, rnd, role, qid, parent, system, user, slot, cap_override)
    if not r.get('infra') and r.get('finish_reason') == 'length':
        base = cap_override if cap_override is not None else R.ROLE[role][0]
        r = call_role(j, transport, m, rnd, role, qid, parent, system, user, slot,
                      min(base * 2, 8192), key_suffix='#c2')
    return r


def solve(j, transport, evaluator, m, rnd, role, item, text, parent_hash, slot=None):
    section = f'## Skill\n{text.strip()}\n\n' if text.strip() else ''
    response = call_role(j, transport, m, rnd, role, str(item['id']), parent_hash,
                         m['solver_system_template'].format(skill_section=section), item['solver_user'], slot)
    if not isinstance(response.get('content'), str) or response.get('infra'):
        return {'hard': None, 'soft': 0., 'reason': 'infra', 'response': response}
    result = evaluator(item, response['content'])
    if (result['hard'] not in (0, 1, None) or not 0 <= result['soft'] <= 1 or
            not isinstance(result['reason'], str)):
        raise SystemicStop('invalid judge status')
    return {**result, 'response': response}


def run_arm(arm):
    assert arm in ('A0', 'A1')
    out = OUT_ROOT / arm
    out.mkdir(parents=True, exist_ok=True)
    prod = P.load_frozen_inputs()
    s0 = R.parse_skill(prod['s0'])
    train = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                            'test_repr': 'stdin/stdout', 's0_soft': 0.0} for x in prod['train']}
    hist = json.loads(HIST_TRAIN_CACHE.read_text())
    fail_pool = [q for q, v in hist.items() if q in train and v.get('agent_ok') is True and v.get('hard') == 0]
    order = training_order(fail_pool)
    gate_rows = P.gate_rows_with_s0(prod, HIST_VAL_RUN)
    gate = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                           'test_repr': 'stdin/stdout'} for x in gate_rows}
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    protected = frozenset({'s0/0', *(c.clause_id for c in s0.clauses if re.match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    manifest = {
        'mode': 'live-glm-smallbatch', 'paid_authorized': True, 'run_id': f'stage5-formal-20261219-{arm}',
        'arm': arm, 'model': 'glm-5.2', 'route': L.BASE_URL, 'response_models': ['glm-5.2'],
        'inputs': {'train.json': 'n/a', 'gate.json': 'n/a', 's0.md': R.hashed(prod['s0'].encode())},
        'round_qids': order, 'max_attempts': 8000, 'max_reserved_tokens': 1_200_000_000,
        'output_cap_tokens': 80_000_000, 'wall_seconds': 48 * 3600, 'framing_reserve': 1000,
        'hint_mode': 'generic', 'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
        'a1_system': {'distill': P.A1_DISTILL_SYSTEM, 'merge': P.A1_MERGE_SYSTEM,
                      'compose': V2.COMPOSE_INTENT_SYSTEM, 'select': SELECT_SYSTEM},
        'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
        'role_caps': {**{k: v[0] for k, v in R.ROLE.items()}, 'merge': MERGE_CAP, 'select': SELECT_CAP},
        'training_order': order, 'fail_pool': fail_pool, 'version': VERSION,
        'fixes': ['F1 legacy key scope per call', 'F2 A1 merge cap 8192', 'F3 decoupled selection >12',
                  'F4 truncation retry once x2 cap', 'F5 prior pool across rounds', 'F6 best carried'],
    }
    db = out / 'journal.sqlite'
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            _T[0] = transport
            return _run_arm(j, arm, transport, manifest, s0, train, gate, protected, out)
        except BaseException as e:
            import traceback
            traceback.print_exc()
            print(f'[{arm}] CRASH {type(e).__name__}: {e}', flush=True)
            raise
        finally:
            j.db.close()


def _legacy_llm(j, m, parent, rnd_box):
    scope = {'rnd': 0, 'qid': '-'}

    def llm(system, user, *, max_tokens, temperature, stage):
        role = stage.removeprefix('tf_')
        if R.ROLE[role] != (max_tokens, temperature):
            raise SystemicStop('old role cap or temperature changed')
        r = call_with_truncation_retry(j, _T[0], m, rnd_box[0], role, scope['qid'], parent.sha256,
                                       system, user, cap_override=None)
        return R.get_text(r)
    llm.scope = scope
    llm.rnd_box = rnd_box
    return llm


def _run_arm(j, arm, transport, m, parent, train, gate, protected, out):
    rnd_box = [0]
    old = R.legacy_functions(R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes(),
                             _legacy_llm(j, m, parent, rnd_box))
    best, pool, clause_lineage = 0, '' if arm == 'A0' else [], {}
    results = []
    for rnd, qids in enumerate(m['round_qids'], 1):
        rnd_box[0] = rnd
        stored = j.db.execute('SELECT value FROM rounds WHERE round=?', (rnd,)).fetchone()
        if stored:
            row = json.loads(stored[0])
            if row['parent_sha256'] != parent.sha256:
                raise SystemicStop('broken committed parent chain')
            R.check_skill_hash(R.skill_from(row['skill']), row['committed_sha256'], 'resumed parent')
        else:
            row = _one_round(j, rnd, qids, arm, transport, m, parent, train, gate, protected, old,
                             pool, best, clause_lineage)
            j.commit(rnd, row)
        parent = R.skill_from(row['skill'])
        if parent.sha256 != row['committed_sha256']:
            raise SystemicStop('invalid committed snapshot')
        pool, best, clause_lineage = row['pool'], row['best'], row.get('lineage', {})
        results.append(row)
        (out / 'rounds.json').write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print(f"[{arm}] round {rnd} accepted={row['accepted']} net={row['best']} "
              f"rescue={row['rescues']} regress={row['true_regressions']} "
              f"committed={row['committed_sha256'][:12]} spent={j.spent}", flush=True)
    return results


def _merge_a1(j, transport, m, rnd, parent, evidence, pool):
    """A1 merge with decoupled selection and deterministic IDs (F2, F3)."""
    known_n = len({x.get('evidence_id') for x in pool}) if pool else 0
    prompt = R.canonical({'task': 'Return one decision per occurrence as JSON list with evidence_id, disposition, '
                                'reason, optional knowledge_id/representative_id. Deduplicate only equivalent '
                                'trigger, scope and behavior; mark uncertain cases unknown.',
                          'evidence': [asdict(e) | {'evidence_id': e.evidence_id} for e in evidence],
                          'prior': pool})
    sel_eliminated = []
    try:
        r = call_with_truncation_retry(j, transport, m, rnd, 'merge', '-', parent.sha256,
                                       m['a1_system']['merge'], prompt, cap_override=MERGE_CAP)
        text = R.get_text(r)
        parsed = V2.parse_json_lenient(text)
        if not isinstance(parsed, list):
            raise ValueError('invalid merge shape')
        rows = [dict(x) for x in parsed]
        by = {x['evidence_id']: x for x in rows}
        for x in rows:
            if x.get('disposition') == 'retained' and not x.get('knowledge_id'):
                x['knowledge_id'] = stable_id('knw', x['evidence_id'])
        for x in rows:
            if x.get('disposition') == 'deduplicated' and not x.get('knowledge_id'):
                rep = by.get(x.get('representative_id'))
                if rep is not None and rep.get('disposition') == 'retained':
                    x['knowledge_id'] = rep['knowledge_id']
        all_dec = check_decisions(tuple(evidence), tuple(Decision(**x) for x in rows), {})
        keep = [d for d in all_dec.values() if d.disposition == 'retained']
        if len(keep) > 12 or len({d.knowledge_id for d in keep}) != len(keep):
            if len({d.knowledge_id for d in keep}) != len(keep):
                raise ValueError('duplicate knowledge ids')
            # F3 decoupled selection
            n_elim = len(keep) - 12
            ev_by = {e.evidence_id: e for e in evidence}
            rk = [x for x in rows if x.get('disposition') == 'retained']
            items = [{'knowledge_id': x['knowledge_id'], 'qid': ev_by[x['evidence_id']].qid,
                      'trigger': ev_by[x['evidence_id']].trigger[:300],
                      'scope': ev_by[x['evidence_id']].scope[:300],
                      'recipe': ev_by[x['evidence_id']].recipe[:400]} for x in rk]
            sel = call_role(j, transport, m, rnd, 'select', '-', parent.sha256, m['a1_system']['select'],
                            R.canonical({'task': f'Return ONLY a JSON list of exactly {n_elim} knowledge_id strings to eliminate (so 12 remain).',
                                         'items': items}), cap_override=SELECT_CAP)
            elim = V2.parse_json_lenient(R.get_text(sel))
            valid = {x['knowledge_id'] for x in rk}
            if not isinstance(elim, list) or len(elim) != n_elim or set(elim) - valid or len(set(elim)) != len(elim):
                raise ValueError('selection output invalid')
            sel_eliminated = elim
            elim_ev = {x['evidence_id'] for x in rk if x['knowledge_id'] in set(elim)}
            new_rows = []
            for x in rows:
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
        j.artifact(f'{rnd}/merge', {'decisions': [asdict(d) for d in all_dec.values()], 'error': None,
                                    'selection_eliminated': sel_eliminated, 'known_prior': known_n})
        return all_dec, None, sel_eliminated
    except (R.RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
        err = type(e).__name__
        all_dec = check_decisions(tuple(evidence), tuple(
            Decision(x.evidence_id, 'unknown', 'invalid merge output') for x in evidence), {})
        j.artifact(f'{rnd}/merge', {'decisions': [asdict(d) for d in all_dec.values()], 'error': err,
                                    'selection_eliminated': sel_eliminated, 'known_prior': known_n})
        return all_dec, err, sel_eliminated


def _one_round(j, rnd, qids, arm, transport, m, parent, train, gate, protected, old, pool, best, clause_lineage):
    distilled, evidence, item_obs = [], [], []
    ev = evaluator
    pool_str = pool if arm == 'A0' else None
    pool_list = pool if arm == 'A1' else None
    for qid in qids:
        it = train[qid]
        try:
            p = R.solve(j, transport, ev, m, rnd, 'parent', it, parent.render(), parent.sha256)
        except R.StopRun:
            raise
        h = _HIST.get(str(qid)) or {}
        hh = h.get('hard') if h.get('agent_ok') else None
        p['state'] = V2.classify_parent({'hard': p['hard'], 'infra': p.get('reason') == 'infra' or p['hard'] is None}, hh)
        candidates = []
        for slot in range(G):
            hint = f'Produce variation #{slot+1}: take a slightly different angle on the failure modes.'
            ptxt = pool_str if arm == 'A0' else R.canonical([x for x in pool_list if x.get('disposition') == 'retained'])
            user = old['make_rewriter_user'](parent.render(), it['question'], it.get('test_repr', 'stdin/stdout'),
                                             ptxt, hint)
            try:
                res = call_role(j, transport, m, rnd, 'rewrite', qid, parent.sha256, old['REWRITER_SYSTEM'], user, slot)
                c = old['clean_skill_text'](res['content'], parent.render()) if (
                    isinstance(res.get('content'), str) and not res.get('infra')) else parent.render()
            except R.StopRun:
                raise
            candidates.append(c)
        variants = []
        for slot, cand in enumerate(candidates):
            try:
                v = R.solve(j, transport, ev, m, rnd, 'train', it, cand, parent.sha256, slot)
            except R.StopRun:
                raise
            variants.append({'slot': slot, 'skill': cand, 'hard': v['hard'], 'pass': v['soft'],
                             'delta': v['soft'] - it.get('s0_soft', 0.0),
                             'real': cand.strip() != parent.render().strip(), 'reason': v['reason']})
        rescues = [v['slot'] for v in variants if v['hard'] == 1 and v['real']]
        if arm == 'A0':
            old['llm'].scope.update({'rnd': rnd, 'qid': qid})
            try:
                exp = old['distill_experiences'](it['question'], variants, num_exp=3, v2=False)
            except BaseException as e:  # noqa
                exp = f'(distill failed: {e!r})'
            distilled.append(exp)
            j.artifact(f'{rnd}/distill/{qid}', {'legacy_text': exp})
        else:
            if p['state'] != V2.FAIL_CURRENT:
                es, err = [], f'not_anchored:{p["state"]}'
            else:
                def stage(role, prompt, _q=qid):
                    return call_role(j, transport, m, rnd, role, _q, parent.sha256, m['a1_system'][role], prompt)
                es, err = V2.a1_distill(m, rnd, qid, p, variants, stage)
                evidence.extend(es)
            j.artifact(f'{rnd}/distill/{qid}', {'occurrences': [asdict(e) | {'id': e.evidence_id} for e in es],
                                                'error': err, 'parent_state': p['state']})
        item_obs.append({'qid': qid, 'parent_state': p['state'], 'parent_hard': p['hard'],
                         'candidate_rescues': rescues, 'n_candidates_real': sum(v['real'] for v in variants)})
        print(f"[{arm}] r{rnd} {qid} state={p['state']} rescues={rescues}", flush=True)

    patch_error, merge_error, sel_eliminated = None, None, []
    proposed_lineage = dict(clause_lineage)
    ops = []
    if arm == 'A0':
        old['llm'].scope.update({'rnd': rnd, 'qid': '-'})
        try:
            next_pool = old['merge_experiences'](distilled, pool_str, max_exp=12, v2=False)
            candidate = R.parse_skill(old['compose_global_skill'](parent.render(), next_pool, v2=False))
        except BaseException as e:  # noqa
            patch_error, next_pool, candidate = f'{type(e).__name__}', pool_str, parent
    else:
        records = {}
        for (value,) in j.db.execute('SELECT value FROM artifacts'):
            for e in json.loads(value).get('occurrences', []):
                records[e['id']] = e
        for e in evidence:
            records.setdefault(e.evidence_id, asdict(e) | {'id': e.evidence_id})
        decisions, merge_error, sel_eliminated = _merge_a1(j, transport, m, rnd, parent, tuple(evidence), pool_list)
        next_pool = [asdict(d) for d in decisions.values()]
        if any(d.evidence_id not in records for d in decisions.values() if d.disposition == 'retained'):
            # retained evidence has no occurrence blob (empty evidence list): patch_error
            patch_error, candidate = 'missing retained evidence blob', parent
        else:
            try:
                if any(d.disposition == 'retained' for d in decisions.values()):
                    cp = V2.build_compose_prompt(parent, decisions, records, protected)
                    rr = call_role(j, transport, m, rnd, 'compose', '-', parent.sha256,
                                   m['a1_system']['compose'], cp)
                    candidate, ops, created = V2.compose_from_intents(parent, R.get_text(rr), decisions, protected)
                else:
                    candidate = parent
                    patch_error = 'PatchIntentError: no intents proposed (no retained evidence after merge)'
            except (R.RemoteFailure, R.StopRun, ValueError, KeyError, TypeError, AttributeError) as e:
                patch_error, candidate, ops = f'{type(e).__name__}: {e}'[:200], parent, []
    scores = {}
    if candidate.sha256 != parent.sha256:
        for qid, it in gate.items():
            try:
                scores[qid] = R.solve(j, transport, evaluator, m, rnd, 'gate', it, candidate.render(),
                                      parent.sha256)['hard']
            except R.StopRun:
                raise
    rescue = sum(gate[q]['s0_hard'] == 0 and v == 1 for q, v in scores.items())
    regress = sum(gate[q]['s0_hard'] == 1 and v == 0 for q, v in scores.items())
    uncertain = sum(gate[q]['s0_hard'] == 1 and v is None for q, v in scores.items())
    net = rescue - regress - uncertain
    accepted = bool(scores) and (net > best or (net == best and len(candidate.render()) < len(parent.render())))
    committed = candidate if accepted else parent
    return {'round': rnd, 'parent_sha256': parent.sha256, 'candidate_sha256': candidate.sha256,
            'committed_sha256': committed.sha256, 'skill': [asdict(c) for c in committed.clauses],
            'applied_patch': [asdict(p) for p in ops] if accepted else [], 'patch_error': patch_error,
            'merge_error': merge_error, 'accepted': accepted, 'pool': next_pool,
            'best': net if accepted else best, 'gate': scores,
            'true_regressions': regress, 'rescues': rescue,
            'candidate_infra': sum(v is None for v in scores.values()), 'spent': j.spent,
            'items': item_obs, 'n_validated_evidence': len(evidence),
            'selection_eliminated': sel_eliminated, 'net': net if scores else None,
            'gate_executed': bool(scores)}


_HIST = {}


if __name__ == '__main__':
    arm = sys.argv[1] if len(sys.argv) > 1 else 'A1'
    _HIST.update(json.loads(HIST_TRAIN_CACHE.read_text()))
    run_arm(arm)

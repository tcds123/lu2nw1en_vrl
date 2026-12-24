"""Stage 5 formal A0/A1 experiment: live GLM, 2 rounds x 70 Train qids, g=4, Net gate on 337 Val.

Adapts frozen v1 `_run` semantics to production v2:
  * live transport (stage5_live) + sandboxed APPS-Plus evaluator (stage5_os_sandbox)
  * fence-tolerant A1 parsing (stage5_prod_v2) and deterministic intent-based Compose
  * failure classification: knowledge anchoring only on CURRENT parent failure
  * per-item fault tolerance: ordinary solve failures / illegal patches / non-promotion are
    observations, not run-stopping; only systemic faults stop the run.
Journal, attempt caps, crash-safe commits and manual recovery come from frozen v1 Journal.

Usage: python scripts/stage5_formal_run.py A0|A1
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R  # noqa: E402  frozen v1 helpers
import stage5_prod_v2 as V2  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402
from dataclasses import asdict  # noqa: E402
from stage5_knowledge_mock import Decision, Evidence, check_decisions, digest  # noqa: E402,F401

TRAIN_N = int(os.environ.get('S5_TRAIN_N', 70))
ROUNDS = int(os.environ.get('S5_ROUNDS', 2))
G = int(os.environ.get('S5_G', 4))
OUT_ROOT = ROOT / 'outputs/stage5_formal_20261217'
HIST_TRAIN_CACHE = ROOT / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json'
HIST_VAL_RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'


class SystemicStop(RuntimeError):
    pass


def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'reason': r.fail_reason or r.error_type,
            'infra': r.infra}


def training_order(fail_qids):
    """Deterministic covering rotation over the current-fail pool (seed 42, round-robin)."""
    import random
    rng = random.Random(42)
    pool = sorted(fail_qids, key=int)
    rng.shuffle(pool)
    order = pool * ((ROUNDS * TRAIN_N) // len(pool) + 2)
    return [order[i * TRAIN_N:(i + 1) * TRAIN_N] for i in range(ROUNDS)]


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
    gate_rows = P.gate_rows_with_s0(prod, HIST_VAL_RUN)  # 337 eligible historical Val (gate only)
    gate = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                           'test_repr': 'stdin/stdout'} for x in gate_rows}
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    protected = frozenset({'s0/0', *(c.clause_id for c in s0.clauses if __import__('re').match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    manifest = {
        'mode': 'live-glm-smallbatch', 'paid_authorized': True, 'run_id': f'stage5-formal-20261217-{arm}',
        'arm': arm, 'model': 'glm-5.2', 'route': L.BASE_URL, 'response_models': ['glm-5.2'],
        'inputs': {'train.json': 'n/a', 'gate.json': 'n/a', 's0.md': R.hashed(prod['s0'].encode())},
        'round_qids': order, 'max_attempts': 6000, 'max_reserved_tokens': 900_000_000,
        'output_cap_tokens': 60_000_000, 'wall_seconds': 24 * 3600, 'framing_reserve': 1000,
        'hint_mode': 'generic', 'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
        'a1_system': {'distill': P.A1_DISTILL_SYSTEM, 'merge': P.A1_MERGE_SYSTEM, 'compose': P.COMPOSE_INTENT_SYSTEM
                      if hasattr(P, 'COMPOSE_INTENT_SYSTEM') else V2.COMPOSE_INTENT_SYSTEM},
        'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
        'role_caps': {k: v[0] for k, v in R.ROLE.items()},
        'training_order': order, 'fail_pool': fail_pool,
    }
    db = out / 'journal.sqlite'
    t0 = time.monotonic()
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            return _run_arm(j, arm, transport, manifest, s0, train, gate, protected, out)
        except BaseException as e:
            import traceback
            traceback.print_exc()
            print(f'[{arm}] CRASH {type(e).__name__}: {e}', flush=True)
            raise
        finally:
            j.db.close()


def _run_arm(j, arm, transport, m, parent, train, gate, protected, out):
    old = R.legacy_functions(R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes(), _legacy_llm(j, m, parent))
    best, pool, clause_lineage = 0, '' if arm == 'A0' else [], {}
    results = []
    for rnd, qids in enumerate(m['round_qids'], 1):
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
        pool, best, clause_lineage = row['pool'], row['best'], row['lineage']
        results.append(row)
        (out / 'rounds.json').write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print(f"[{arm}] round {rnd} accepted={row['accepted']} net={row['best']} "
              f"rescue={row['rescues']} regress={row['true_regressions']} "
              f"committed={row['committed_sha256'][:12]} spent={j.spent}", flush=True)
    return results


def _legacy_llm(j, m, parent):
    scope = {'rnd': 0, 'qid': '-'}
    def llm(system, user, *, max_tokens, temperature, stage):
        role = stage.removeprefix('tf_')
        if R.ROLE[role] != (max_tokens, temperature):
            raise SystemicStop('old role cap or temperature changed')
        return R.get_text(R.request(j, _TRANSPORT[0], m, scope['rnd'], role, scope['qid'], parent.sha256,
                                    system, user))
    llm.scope = scope
    return llm


_TRANSPORT = [None]


def _one_round(j, rnd, qids, arm, transport, m, parent, train, gate, protected, old, pool, best, clause_lineage):
    _TRANSPORT[0] = transport
    distilled, evidence, item_obs = [], [], []
    ev = evaluator
    for qid in qids:
        it = train[qid]
        try:
            p = R.solve(j, transport, ev, m, rnd, 'parent', it, parent.render(), parent.sha256)
        except R.StopRun:
            raise
        p['state'] = V2.classify_parent({'hard': p['hard'], 'infra': p.get('reason') == 'infra' or p['hard'] is None},
                                        _hist_hard(qid))
        candidates = []
        for slot in range(G):
            hint = f'Produce variation #{slot+1}: take a slightly different angle on the failure modes.'
            pool_text = pool if arm == 'A0' else R.canonical([x for x in pool if x.get('disposition') == 'retained'])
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
                v = R.solve(j, transport, ev, m, rnd, 'train', it, cand, parent.sha256, slot)
            except R.StopRun:
                raise
            variants.append({'slot': slot, 'skill': cand, 'hard': v['hard'], 'pass': v['soft'],
                             'delta': v['soft'] - it.get('s0_soft', 0.0),
                             'real': cand.strip() != parent.render().strip(), 'reason': v['reason']})
        rescues = [v['slot'] for v in variants if v['hard'] == 1 and v['real']]
        if arm == 'A0':
            try:
                exp = old['distill_experiences'](it['question'], variants, num_exp=3, v2=False)
            except BaseException as e:  # noqa  legacy fallback string is fine
                exp = f'(distill failed: {e!r})'
            distilled.append(exp)
            j.artifact(f'{rnd}/distill/{qid}', {'legacy_text': exp})
        else:
            if p['state'] != V2.FAIL_CURRENT:
                anchored_variants = [{**v} for v in variants]  # record but do not anchor
                es, err = [], f'not_anchored:{p["state"]}'
            else:
                def stage(role, prompt, _q=qid):
                    return R.request(j, transport, m, rnd, role, _q, parent.sha256,
                                     m['a1_system'][role], prompt)
                es, err = V2.a1_distill(m, rnd, qid, p, variants, stage)
                evidence.extend(es)
            j.artifact(f'{rnd}/distill/{qid}', {'occurrences': [asdict(e) | {'id': e.evidence_id} for e in es],
                                                'error': err, 'parent_state': p['state']})
        item_obs.append({'qid': qid, 'parent_state': p['state'], 'parent_hard': p['hard'],
                         'candidate_rescues': rescues, 'n_candidates_real': sum(v['real'] for v in variants)})
        print(f"[{arm}] r{rnd} {qid} state={p['state']} rescues={rescues}", flush=True)

    patch_error, merge_error = None, None
    proposed_lineage = dict(clause_lineage)
    if arm == 'A0':
        try:
            next_pool = old['merge_experiences'](distilled, pool, max_exp=12, v2=False)
            candidate = R.parse_skill(old['compose_global_skill'](parent.render(), next_pool, v2=False))
        except BaseException as e:  # noqa
            patch_error, next_pool, candidate = f'{type(e).__name__}', pool, parent
        ops = []
    else:
        def stage(role, prompt):
            return R.request(j, transport, m, rnd, role, '-', parent.sha256, m['a1_system'][role], prompt)
        decisions, merge_error = V2.a1_merge(tuple(evidence), pool, stage)
        next_pool = [asdict(d) for d in decisions.values()]
        j.artifact(f'{rnd}/merge', {'decisions': next_pool, 'error': merge_error})
        candidate, ops = parent, []
        try:
            records = {}
            for (value,) in j.db.execute('SELECT value FROM artifacts'):
                for e in json.loads(value).get('occurrences', []):
                    records[e['id']] = e
            if any(d.evidence_id not in records for d in decisions.values() if d.disposition == 'retained'):
                raise ValueError('missing retained evidence blob')
            prompt = V2.build_compose_prompt(parent, decisions, records, protected)
            candidate, ops, created = V2.compose_from_intents(parent, R.get_text(stage('compose', prompt)),
                                                              decisions, protected)
            for op in ops:
                support = {eid for source in op.sources for eid in proposed_lineage.pop(source, [])}
                support.update(op.evidence_ids)
                for clause in op.outputs:
                    proposed_lineage[clause.clause_id] = sorted(support)
        except (R.RemoteFailure, R.StopRun, ValueError, KeyError, TypeError, AttributeError) as e:
            patch_error, candidate, ops = f'{type(e).__name__}: {e}'[:200], parent, []
    scores = {}
    if candidate.sha256 != parent.sha256:
        for qid, it in gate.items():
            try:
                scores[qid] = R.solve(j, transport, evaluator, m, rnd, 'gate', it, candidate.render(), parent.sha256)['hard']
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
            'merge_error': merge_error, 'accepted': accepted, 'pool': next_pool, 'best': net if accepted else best,
            'lineage': proposed_lineage if accepted else clause_lineage, 'gate': scores,
            'true_regressions': regress, 'rescues': rescue,
            'candidate_infra': sum(v is None for v in scores.values()), 'spent': j.spent,
            'items': item_obs, 'n_validated_evidence': len(evidence)}


_HIST = {}


def _hist_hard(qid):
    if not _HIST:
        _HIST.update(json.loads(HIST_TRAIN_CACHE.read_text()))
    v = _HIST.get(str(qid)) or {}
    return v.get('hard') if v.get('agent_ok') else None


if __name__ == '__main__':
    arm = sys.argv[1] if len(sys.argv) > 1 else 'A1'
    run_arm(arm)

"""A1 v3 round-2 Compose recovery (authorized 2026-12-22): reuse the paid merge + selection
results from v3 A1 journal, re-issue ONLY the compose call (new key) with an explicit
byte-limit reminder, then Patch Builder + 337-Val gate in a separate journal.

Why: v3 A1 R2 compose proposed an add clause of 2328 bytes (>1600 limit) -> PatchBuilder
rejected deterministically; merge (43 decisions -> 12 retained after selection) is intact.
Avoids re-running 70*9 training calls.

Recovery adjustments (versioned, original records untouched):
  * same COMPOSE_INTENT_SYSTEM + same canonical prompt, plus a short suffix reminding the
    model the 1600-byte UTF-8 limit and asking to shorten text if needed.
  * same parent (ccbf651f...), same prior best (16), same decisions.
Output dir: outputs/stage5_formal_20261219/A1_r2_compose_recovery/
No Test access. A0 untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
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
from stage5_knowledge_mock import Decision, check_decisions  # noqa: E402

VERSION = 'stage5-a1-r2-compose-recovery-v1'
OUT = ROOT / 'outputs/stage5_formal_20261219/A1_r2_compose_recovery'
SRC_JOURNAL = ROOT / 'outputs/stage5_formal_20261219/A1/journal.sqlite'
HIST_VAL_RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'

REMINDER = ('\n\nREMINDER: each "text" string MUST be at most 1600 UTF-8 bytes (count bytes). '
            'If longer, shorten the bullets; never exceed 1600 bytes.')


def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'reason': r.fail_reason or r.error_type,
            'infra': r.infra}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    prod = P.load_frozen_inputs()
    s0 = R.parse_skill(prod['s0'])
    src = sqlite3.connect(SRC_JOURNAL)
    r1 = json.loads(src.execute('select value from rounds where round=1').fetchone()[0])
    r2 = json.loads(src.execute('select value from rounds where round=2').fetchone()[0])
    parent = R.skill_from(r1['skill'])
    assert parent.sha256 == r1['committed_sha256']
    decisions_blob = json.loads(src.execute("select value from artifacts where id='2/merge'").fetchone()[0])
    decisions = {x['evidence_id']: Decision(**x) for x in decisions_blob['decisions']}
    records = {}
    for (v,) in src.execute("select value from artifacts where id like '2/distill/%'"):
        for e in json.loads(v).get('occurrences', []):
            records[e['id']] = e
    prior_pool = r1['pool']
    gate_rows = P.gate_rows_with_s0(prod, HIST_VAL_RUN)
    gate = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                           'test_repr': 'stdin/stdout'} for x in gate_rows}
    protected = frozenset({'s0/0', *(c.clause_id for c in s0.clauses if re.match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    manifest = {
        'mode': 'live-glm-smallbatch', 'paid_authorized': True,
        'run_id': 'stage5-formal-20261219-A1-r2-compose-recovery', 'arm': 'A1c', 'model': 'glm-5.2',
        'route': L.BASE_URL, 'response_models': ['glm-5.2'],
        'inputs': {'train.json': 'n/a', 'gate.json': 'n/a', 's0.md': R.hashed(prod['s0'].encode())},
        'max_attempts': 400, 'max_reserved_tokens': 200_000_000, 'output_cap_tokens': 10_000_000,
        'wall_seconds': 12 * 3600, 'framing_reserve': 1000, 'hint_mode': 'generic',
        'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
        'a1_system': {'compose': V2.COMPOSE_INTENT_SYSTEM},
        'role_caps': {**{k: v[0] for k, v in R.ROLE.items()}},
        'parent_sha256': parent.sha256, 'best': r1['best'],
        'recovery_of': 'stage5-formal-20261219-A1 round2 compose',
        'changed': {'compose_prompt_suffix': REMINDER.strip()},
        'version': VERSION,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'VERSION.json').write_text(json.dumps({
        'version': VERSION, 'script_sha256': sha(__file__),
        'prod_v2_sha256': sha(HERE / 'stage5_prod_v2.py'),
        'patch_builder_sha256': sha(HERE / 'stage5_patch_builder.py'),
        'parent_sha256': parent.sha256, 'best': r1['best']}, indent=1))
    db = OUT / 'journal.sqlite'
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            _run(j, transport, manifest, parent, decisions, records, protected, gate, r1['best'])
        finally:
            j.db.close()


def _call(j, transport, m, role, qid, parent, system, user, slot=None):
    cap, temperature = R.ROLE[role]
    body = {'model': m['model'], 'chat_template_kwargs': {'enable_thinking': False},
            'stream': True, 'temperature': temperature, 'max_tokens': cap,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    key = f'{m["arm"]}/2/{role}/{qid}/{slot if slot is not None else "-"}'
    payload = {'route': m['route'], 'role': role, 'qid': qid, 'round': 2, 'slot': slot,
               'parent_sha256': parent, 'prompt_skill_sha256': R.digest(system), 'attempt': 1, 'body': body}
    return j.call(key, payload, transport)


def _solve(j, transport, m, item, text, parent_hash):
    section = f'## Skill\n{text.strip()}\n\n' if text.strip() else ''
    system = m['solver_system_template'].format(skill_section=section)
    key = f'{m["arm"]}/2/gate/{item["id"]}/-'
    payload = {'route': m['route'], 'role': 'gate', 'qid': str(item['id']), 'round': 2, 'slot': None,
               'parent_sha256': parent_hash, 'prompt_skill_sha256': R.digest(system), 'attempt': 1,
               'body': {'model': m['model'], 'chat_template_kwargs': {'enable_thinking': False},
                        'stream': True, 'temperature': 0.0, 'max_tokens': R.ROLE['gate'][0],
                        'messages': [{'role': 'system', 'content': system},
                                     {'role': 'user', 'content': item['solver_user']}]}}
    r = j.call(key, payload, transport)
    if r.get('infra') or not isinstance(r.get('content'), str):
        return None
    return evaluator(item, r['content'])['hard']


def _run(j, transport, m, parent, decisions, records, protected, gate, best):
    stored = j.db.execute('SELECT value FROM rounds WHERE round=1').fetchone()
    if stored:
        print('[A1c] already done', flush=True)
        return json.loads(stored[0])
    prompt = V2.build_compose_prompt(parent, decisions, records, protected) + REMINDER
    patch_error, candidate, ops = None, parent, []
    try:
        rr = _call(j, transport, m, 'compose', '-', parent.sha256, m['a1_system']['compose'], prompt)
        candidate, ops, created = V2.compose_from_intents(parent, R.get_text(rr), decisions, protected)
        print('[A1c] compose ok, ops', len(ops), 'cand!=parent', candidate.sha256 != parent.sha256, flush=True)
    except (R.RemoteFailure, R.StopRun, ValueError, KeyError, TypeError, AttributeError) as e:
        patch_error, candidate, ops = f'{type(e).__name__}: {e}'[:200], parent, []
        print('[A1c] compose patch_error', patch_error, flush=True)
    scores = {}
    if candidate.sha256 != parent.sha256:
        for i, (qid, it) in enumerate(gate.items(), 1):
            scores[qid] = _solve(j, transport, m, it, candidate.render(), parent.sha256)
            if i % 50 == 0:
                print(f'[A1c] gate {i}/{len(gate)}', flush=True)
    rescue = sum(gate[q]['s0_hard'] == 0 and v == 1 for q, v in scores.items())
    regress = sum(gate[q]['s0_hard'] == 1 and v == 0 for q, v in scores.items())
    uncertain = sum(gate[q]['s0_hard'] == 1 and v is None for q, v in scores.items())
    net = rescue - regress - uncertain
    accepted = bool(scores) and (net > best or (net == best and len(candidate.render()) < len(parent.render())))
    committed = candidate if accepted else parent
    row = {'round': 2, 'parent_sha256': parent.sha256, 'candidate_sha256': candidate.sha256,
           'committed_sha256': committed.sha256, 'skill': [asdict(c) for c in committed.clauses],
           'applied_patch': [asdict(p) for p in ops] if accepted else [],
           'patch_error': patch_error, 'accepted': accepted, 'net': net, 'best': net if accepted else best,
           'rescues': rescue, 'true_regressions': regress, 'candidate_infra': sum(v is None for v in scores.values()),
           'gate': scores, 'gate_executed': bool(scores), 'spent': j.spent,
           'candidate_changed': candidate.sha256 != parent.sha256}
    j.commit(1, row)
    (OUT / 'result.json').write_text(json.dumps(row, indent=1, ensure_ascii=False))
    print(f'[A1c] accepted={accepted} net={net} rescue={rescue} regress={regress} uncertain={uncertain} '
          f'gate_n={len(scores)} committed={committed.sha256[:12]}', flush=True)
    return row


if __name__ == '__main__':
    main()

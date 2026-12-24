"""Stage 5 live small-batch driver (22 logical calls, authorized A item only).

Reuses stage5_run's request/solve/journal/evidence helpers so the wire and
records match the frozen Stage 5 code, but executes the exact small-batch
sequence from SMALLBATCH_22_EXECUTION_SCOPE.md:

  parent x2 -> rewrite x8 (2 qids x 4 slots) -> train x8 -> distill x2 -> merge x1 -> compose x1

Hard caps enforced before any call:
  attempts <= 32, output cap tokens <= 205,704, reserved tokens <= 2,000,000, wall <= 30 min.
Stop conditions from the scope file are checked after every response.

Does NOT run gate/audit/ablation, does NOT touch Val or Test, does NOT modify the frozen v1 files.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402

QIDS = ['1', '10']
MAX_ATTEMPTS = 32
MAX_RESERVED = 2_000_000
MAX_OUTPUT_CAP = 205_704
WALL_SECONDS = 1800
OUT_DIR = REPO / 'outputs/stage5_smallbatch_20261216'


class BatchStop(RuntimeError):
    """A scope stop condition fired; the remaining calls must not run."""


def _now():
    return datetime.now(timezone.utc).isoformat()


def build_inputs(directory, prod):
    """Materialise intake (train.json/gate.json/s0.md) with the 2 Train qids only.

    gate.json is present because stage5_run.read_inputs requires the 3 files;
    it is exercised by NO call in this small batch (gate is out of scope).
    """
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    train_items = [x for x in prod['train'] if str(x['id']) in QIDS]
    if len(train_items) != 2:
        raise BatchStop('2 Train qids not found in frozen train')
    train = [{'id': x['id'], 'question': x['question'], 's0_soft': 0.0,
              'test_repr': 'stdin/stdout',
              'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question'])} for x in train_items]
    gate = [{'id': q, 'question': 'placeholder-not-used', 's0_hard': 0, 'test_repr': 'stdin/stdout',
             'solver_user': 'unused'} for q in ('__gate_unused__',)]
    s0 = prod['s0']
    payload = {'train.json': R.canonical(train), 'gate.json': R.canonical(gate), 's0.md': s0}
    hashes = {}
    for name, text in payload.items():
        (d / name).write_bytes(text.encode())
        hashes[name] = R.hashed((d / name).read_bytes())
    return hashes


def evaluator(item, content):
    """Local trivial evaluator for the small batch is NOT used for gate; returns a
    placeholder status so stage5_run.solve can record a consistent shape.

    The small batch does not measure performance: hard/soft are recorded as None/0
    with reason 'not_evaluated_in_smallbatch' (no Test/Val execution).
    """
    return {'hard': None, 'soft': 0.0, 'reason': 'not_evaluated_in_smallbatch'}


def run_batch(directory, db_path, manifest, creds, *, log=None, transport=None):
    """Execute the 22-call sequence with caps; returns the per-call receipt list."""
    L.validate_live_manifest(manifest)
    if transport is None:
        transport = L.make_transport(creds)
    data = R.read_inputs(directory, manifest)
    train = {str(x['id']): x for x in data['train.json']}
    s0 = R.parse_skill(data['s0.md'])
    parent_skill = s0
    protected = frozenset({'s0/0', *(c.clause_id for c in s0.clauses if __import__('re').match(
        r'(?i)^## (input parsing|output format|interface|contract)\b', c.text))})
    engine, templates = R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes()
    if manifest['legacy_sha256'] != [R.hashed(engine), R.hashed(templates)]:
        raise BatchStop('legacy source hash mismatch')
    old = R.legacy_functions(engine, templates, lambda *a, **k: None)

    db_path = Path(db_path).absolute()
    if db_path.parent.resolve() != db_path.parent or db_path.is_symlink() or \
            any(x.lower() in {'test', 'tests'} for x in db_path.parts):
        raise BatchStop('unsafe checkpoint location')
    t_start = time.monotonic()
    receipts = []
    sent_attempts = 0
    output_cap_used = 0
    stop_reason = None

    with R.locked(db_path):
        fd = os.open(db_path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
        os.close(fd)
        j = R.Journal(db_path, manifest, lambda *a: None)
        try:
            def check_caps():
                if time.monotonic() - t_start > WALL_SECONDS:
                    raise BatchStop('wall clock > 30 min')
                if sent_attempts > MAX_ATTEMPTS:
                    raise BatchStop('attempts > 32')
                if output_cap_used > MAX_OUTPUT_CAP:
                    raise BatchStop('output cap tokens > 205704')
                if j.spent > MAX_ATTEMPTS:
                    raise BatchStop('journal spent > 32')

            def do_call(role, qid, item, skill_text, system, user, slot=None, *, kind='wire'):
                """One logical call through Journal (reserve->transport->receipt)."""
                nonlocal sent_attempts, output_cap_used
                check_caps()
                rnd = 1
                before = j.spent
                # stage5_run.request builds the payload and checks model echo
                try:
                    res = R.request(j, transport, manifest, rnd, role, qid, parent_skill.sha256,
                                    system, user, slot)
                except R.StopRun as e:
                    raise BatchStop(str(e))
                # Normalise legacy journal receipts (first billed call was stored unflattened).
                if isinstance(res.get('choices'), list) and res['choices']:
                    ch = res['choices'][0] or {}
                    msg = ch.get('message') or {}
                    res = {**res, 'content': msg.get('content'),
                           'reasoning_content': msg.get('reasoning_content'),
                           'finish_reason': ch.get('finish_reason'),
                           'usage': res.get('usage'), 'model': res.get('model')}
                now_spent = j.spent
                sent_attempts += max(0, now_spent - before)
                cap = manifest['role_caps'][role]
                output_cap_used += cap
                model_echo = res.get('model')
                thinking = res.get('reasoning_content')
                finish = res.get('finish_reason')
                usage = res.get('usage')
                content = res.get('content')
                rec = {
                    'role': role, 'qid': qid, 'slot': slot, 'round': rnd,
                    'key': f'{manifest["arm"]}/{rnd}/{role}/{qid}/{slot if slot is not None else "-"}',
                    'model_echo': model_echo, 'finish_reason': finish,
                    'usage': usage, 'thinking_empty': not bool(thinking),
                    'content_chars': len(content) if isinstance(content, str) else None,
                    'latency_s': res.get('_latency_s'),
                    'content_sha256': R.hashed((content or '').encode()) if isinstance(content, str) else None,
                }
                receipts.append(rec)
                if log:
                    log(rec)
                # Stop conditions (SMALLBATCH_22_EXECUTION_SCOPE §4)
                if model_echo not in manifest['response_models']:
                    raise BatchStop(f'model echo mismatch: {model_echo!r}')
                if thinking:
                    raise BatchStop('reasoning_content non-empty (thinking not off)')
                if not isinstance(usage, dict) or 'prompt_tokens' not in usage or \
                        'completion_tokens' not in usage:
                    raise BatchStop('usage fields missing')
                if finish is None:
                    raise BatchStop('finish_reason missing')
                return res

            # 1) parent x2 (S0 solve, temp 0, cap 16384)
            parent_results = {}
            for qid in QIDS:
                it = train[qid]
                section = f'## Skill\n{parent_skill.render().strip()}\n\n'
                sysmsg = P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=section)
                parent_results[qid] = do_call('parent', qid, it, parent_skill.render(), sysmsg,
                                              it['solver_user'], None)

            # 2) rewrite x8 (2 qids x 4 slots)  temp 0.7/0.8/0.9/0.7 cap 4096
            candidates = {qid: [] for qid in QIDS}
            for qid in QIDS:
                it = train[qid]
                for slot in range(4):
                    hint = f'Produce variation #{slot+1}: take a slightly different angle on the failure modes.'
                    user = old['make_rewriter_user'](parent_skill.render(), it['question'], it['test_repr'], '', hint)
                    res = do_call('rewrite', qid, it, parent_skill.render(), old['REWRITER_SYSTEM'],
                                  user, slot)
                    content = res.get('content') if isinstance(res.get('content'), str) else ''
                    cand = old['clean_skill_text'](content, parent_skill.render())
                    candidates[qid].append(cand)

            # 3) train solver x8 (2 qids x 4 candidate variants) temp 0 cap 16384
            variant_styles = []
            for qid in QIDS:
                it = train[qid]
                for slot, cand in enumerate(candidates[qid]):
                    section = f'## Skill\n{cand.strip()}\n\n'
                    sysmsg = P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=section)
                    res = do_call('train', qid, it, cand, sysmsg, it['solver_user'], slot)
                    variant_styles.append({
                        'slot': slot, 'skill': cand, 'hard': None, 'pass': 0.0,
                        'delta': 0.0, 'real': cand.strip() != parent_skill.render().strip(),
                        'test_fail_reason': 'not_evaluated_in_smallbatch',
                    })

            # 4) distill x2 (A1 JSON), 5) merge x1, 6) compose x1
            # Small batch checks FORMAT ONLY: parent is not scored in scope (no Val/Test),
            # so the prompt shows allowed_slots=[] and the parser accepts JSON list of
            # {slot, trigger, scope, recipe} without semantic anchoring.
            from stage5_knowledge_mock import Evidence, digest
            evidence = []
            for qid in QIDS:
                it = train[qid]
                prompt = R.canonical({
                    'task': 'Return a JSON list, at most 3 records with slot, trigger, scope, recipe. '
                            'Return [] if no supported new knowledge. Use only allowed rescue slots.',
                    'qid': qid, 'parent_failure': 'not_evaluated_in_smallbatch', 'allowed_slots': [],
                    'rollouts': [{k: v[k] for k in ('slot', 'hard', 'delta')} for v in variant_styles],
                })
                res = do_call('distill', qid, it, parent_skill.render(), manifest['a1_system']['distill'], prompt, None)
                err = None
                try:
                    raw = L.parse_json_lenient(R.get_text(res))
                    if not isinstance(raw, list) or len(raw) > 3:
                        raise ValueError('invalid distill shape')
                    for row in raw:
                        if set(row) != {'slot', 'trigger', 'scope', 'recipe'}:
                            raise ValueError('field set mismatch')
                        if not all(isinstance(row[k], str) and row[k].strip() for k in ('trigger', 'scope', 'recipe')):
                            raise ValueError('empty fields')
                    receipts[-1]['a1_parse_error'] = None
                    receipts[-1]['a1_parsed_count'] = len(raw)
                except Exception as e:  # noqa
                    receipts[-1]['a1_parse_error'] = f'{type(e).__name__}: {e}'
                    receipts[-1]['a1_parsed_count'] = 0

            def stage_merge(role, prompt):
                return do_call(role, '-', {'id': '-'}, parent_skill.render(), manifest['a1_system'][role], prompt, None)
            decisions, merge_error = L.a1_merge_lenient(tuple(evidence), '', stage_merge)
            receipts[-1]['a1_parse_error'] = merge_error
            decisions_list = [asdict(d) for d in decisions.values()]

            def stage_compose(role, prompt):
                return do_call(role, '-', {'id': '-'}, parent_skill.render(), manifest['a1_system'][role], prompt, None)
            patch_prompt = R.canonical({
                'task': 'Return JSON {parent_sha256, operations}. Only add/modify/delete/merge. '
                        'Each operation must have action,sources,before_hashes,outputs,evidence_ids,reason,after_id. '
                        'outputs are objects {clause_id,text}; if no safe edit return empty operations.',
                'parent_sha256': parent_skill.sha256, 'protected': sorted(protected),
                'clauses': [asdict(c) | {'sha256': R.digest(c.text)} for c in parent_skill.clauses],
                'retained': [],
            })
            patch_error = None; applied = None; ops = []
            try:
                applied, ops = R.accepted_patch(parent_skill,
                                                L.strip_json_fence(R.get_text(stage_compose('compose', patch_prompt))),
                                                decisions, protected)
            except Exception as e:  # noqa
                patch_error = type(e).__name__
            receipts[-1]['a1_parse_error'] = patch_error

            # final summary
            summary = {
                'calls': [r['role'] for r in receipts],
                'n_calls': len(receipts),
                'attempts': sent_attempts,
                'journal_spent': j.spent,
                'output_cap_used': output_cap_used,
                'wall_s': round(time.monotonic() - t_start, 1),
                'merge_error': merge_error, 'patch_error': patch_error,
                'distill_occurrences': len(evidence),
                'decisions': decisions_list,
                'patch_ops': len(ops), 'patch_applied': applied is not None,
                'finish_reasons': [r['finish_reason'] for r in receipts],
                'thinking_nonempty': sum(0 if r['thinking_empty'] else 1 for r in receipts),
                'models': sorted({str(r['model_echo']) for r in receipts}),
                'length_ratio': sum(1 for r in receipts if r['finish_reason'] == 'length') / max(1, len(receipts)),
            }
        finally:
            j.db.close()
    return receipts, summary

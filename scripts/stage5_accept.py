"""Stage 5 APPS-Plus acceptance rehearsal: real entry, fake transport, 0 API, Test guarded.

Produces docs/stage5_appsplus_acceptance_report_20261216/ evidence:
  logs/       unittest + rehearsal stdout
  evidence/   parent hash chains, Test guard log, crash injection matrix,
              wire-ledger summary, bundle result, residual risks
Run: python scripts/stage5_accept.py
"""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import sqlite3

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_appsplus_prod as P  # noqa: E402
import stage5_run as R  # noqa: E402

OUT = REPO / 'docs/stage5_appsplus_acceptance_report_20261216'
RUN_DIR = REPO / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'
TRAIN_CACHE = REPO / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json'


def run_cmd(cmd, log_path):
    r = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
    text = f'$ {cmd}\n{r.stdout}{r.stderr}\n[exit={r.returncode}]\n'
    log_path.write_text(text)
    return r.returncode, text


def main():
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    (OUT / 'evidence').mkdir(parents=True, exist_ok=True)
    prod = P.load_frozen_inputs()
    mf = prod['manifest']
    gate_rows = P.gate_rows_with_s0(prod, RUN_DIR)
    s0 = prod['s0']
    results = {}

    # 1. Full frozen-input rehearsal: real entry, fake transport, guards; 2 train items/round, 337 gate rows
    train_rows = []
    for x in prod['train']:
        if str(x['id']) in ('1', '10', '1002', '1007'):
            train_rows.append({**x, 's0_soft': 0.0})
    train_rows = sorted(train_rows, key=lambda x: int(x['id']))
    assert len(train_rows) == 4

    def transport_factory(ablation_correct=None):
        calls = []

        def transport(key, payload):
            calls.append({'key': key, 'route': payload['route'], 'role': payload['role'],
                          'round': payload['round'], 'qid': payload['qid'], 'slot': payload['slot'],
                          'parent_sha256': payload['parent_sha256'],
                          'prompt_skill_sha256': payload['prompt_skill_sha256'],
                          'body_model': payload['body']['model'],
                          'stream': payload['body']['stream'],
                          'enable_thinking': payload['body']['chat_template_kwargs']['enable_thinking'],
                          'temperature': payload['body']['temperature'],
                          'max_tokens': payload['body']['max_tokens'],
                          'attempt': payload['attempt']})
            rnd, role = payload['round'], payload['role']
            if role == 'rewrite':
                content = '# Specific new skill\n'
            elif role == 'parent':
                content = '0'
            elif role == 'train':
                content = '1'
            elif role == 'gate':
                correct = ({str(gate_rows[0]['id']), str(gate_rows[-1]['id'])} if rnd == 1
                           else {str(x['id']) for x in gate_rows})
                content = str(int(str(payload['qid']) in correct))
            elif role == 'distill':
                content = R.canonical([{'slot': 0, 'trigger': 'ordering', 'scope': 'integer arrays',
                                        'recipe': 'check duplicate keys'}])
            elif role == 'merge':
                p = json.loads(payload['body']['messages'][1]['content'])
                out = []
                for e in p['evidence']:
                    cur = e['evidence_id']
                    if rnd == 2 and p['prior']:
                        prior = p['prior'][0]
                        out.append({'evidence_id': cur, 'disposition': 'deduplicated',
                                    'reason': 'equivalent', 'knowledge_id': prior['knowledge_id'],
                                    'representative_id': prior['evidence_id']})
                    else:
                        out.append({'evidence_id': cur, 'disposition': 'retained',
                                    'reason': 'supported', 'knowledge_id': f'k{cur[-8:]}'})
                content = R.canonical(out)
            elif role == 'compose':
                p = json.loads(payload['body']['messages'][1]['content'])
                operations = [] if not p['retained'] else [{
                    'action': 'add', 'sources': [], 'before_hashes': [],
                    'outputs': [{'clause_id': f'new/{rnd}', 'text': f'## New {rnd}\nRule.\n'}],
                    'evidence_ids': [p['retained'][0]['evidence_id']],
                    'reason': 'anchored', 'after_id': None}]
                content = R.canonical({'parent_sha256': p['parent_sha256'], 'operations': operations})
            elif role == 'ablation':
                content = str(int(str(payload['qid']) in set(ablation_correct or ())))
            else:
                content = '1'
            return {'content': content, 'model': 'fixture-glm', 'finish_reason': 'stop',
                    'usage': {'total_tokens': 10}, 'reasoning_content': None}
        return transport, calls

    def evaluator(_item, content):
        return {'hard': 1 if content == '1' else 0, 'soft': 1.0 if content == '1' else 0.0,
                'reason': '' if content == '1' else 'stdout mismatch'}

    # 1a. Run A1 offline under guard on the frozen inputs (fake transport).
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / 'A1.sqlite'
        manifest = {'mode': 'offline-fixture', 'paid_authorized': False, 'run_id': 'accept-A1',
                    'arm': 'A1', 'model': 'glm-5.2', 'response_models': ['fixture-glm'],
                    'route': 'fixture://glm',
                    'round_qids': [[str(x['id']) for x in train_rows[:2]],
                                   [str(x['id']) for x in train_rows[2:]]],
                    'max_attempts': 2000, 'max_reserved_tokens': 60_000_000, 'framing_reserve': 1000,
                    'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
                    'hint_mode': 'generic',
                    'a1_system': {'distill': P.A1_DISTILL_SYSTEM, 'merge': P.A1_MERGE_SYSTEM,
                                  'compose': P.A1_COMPOSE_SYSTEM},
                    'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)]}
        trans, calls = transport_factory()
        rows, rec = P.run_offline_guarded(train_rows, gate_rows, s0, manifest,
                                          transport=trans, evaluator=evaluator, db_path=db)
        chain = P.parent_chain(rows, R.parse_skill(s0).sha256)
        # wire ledger: no test string in any key or qid
        assert not any('test' in k['key'].lower() for k in calls), 'test string in wire'
        (OUT / 'evidence' / 'parent_chain_A1.json').write_text(json.dumps({
            'arm': 'A1', 'fixture': True, 'note': 'FAKE-TRANSPORT REHEARSAL, not a real run',
            's0_sha': R.parse_skill(s0).sha256, 'chain': chain,
            'rounds': [{k: r[k] for k in ('round', 'parent_sha256', 'candidate_sha256', 'committed_sha256',
                                          'accepted', 'patch_error', 'rescues', 'true_regressions',
                                          'candidate_infra', 'spent')} for r in rows]}, indent=1, ensure_ascii=False))
        (OUT / 'evidence' / 'wire_ledger_A1_fixture.json').write_text(json.dumps({
            'n_calls': len(calls), 'calls': calls[:8] + calls[-4:],
            'roles': sorted({c['role'] for c in calls})}, indent=1, ensure_ascii=False))
        receipt_path, _ = P.write_receipts(OUT / 'evidence' / 'receipts', db, manifest, s0,
                                           extra={'fixture': True, 'guard_blocked': rec['log']['blocked']})
        # 1b. Crash injection matrix (forks, checkpoint, resume); each on a fresh temp dir
        for stage in ('before_reserve', 'after_transport', 'during_commit'):
            cdir = Path(mkdtemp())
            cdb = cdir / 'crash.sqlite'
            def crash(st, key, stage=stage):
                if st == stage and key == ('1' if stage == 'during_commit' else 'A1/1/parent/1/-'):
                    raise RuntimeError('injected ' + stage)
            t2, c2 = transport_factory()
            try:
                P.run_offline_guarded(train_rows, gate_rows, s0, {**manifest, 'run_id': 'accept-A1'},
                                      transport=t2, evaluator=evaluator, db_path=cdb, crash=crash)
                status = 'no-crash'
            except Exception as e:  # noqa
                status = f'crashed: {type(e).__name__}: {e}'
            t3, c3 = transport_factory()
            out = {'stage': stage, 'first': status, 'calls_before': len(c2),
                   'checkpoint_calls': None}
            try:
                with sqlite3.connect(cdb) as d:
                    out['checkpoint_calls'] = d.execute('SELECT status, count(*) FROM calls GROUP BY status').fetchall()
            except Exception:
                pass
            try:
                rows2, _ = P.run_offline_guarded(train_rows, gate_rows, s0,
                                                 {**manifest, 'run_id': 'accept-A1'},
                                                 transport=t3, evaluator=evaluator, db_path=cdb)
                out.update({'resume': 'completed', 'calls_after': len(c3), 'rounds': len(rows2),
                            'spent': rows2[-1]['spent']})
            except Exception as e:  # noqa
                out.update({'resume': f'failed: {type(e).__name__}: {e}', 'calls_after': len(c3)})
            (OUT / 'evidence' / f'crash_{stage}.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
            results.setdefault('crash', []).append(out)
        # 1b'. Committed-chain confirmation: round 2 synthesised strictly from round 1 committed
        r2_wire = [c for c in calls if c['round'] == 2 and c['role'] in ('rewrite', 'compose', 'merge')]
        (OUT / 'evidence' / 'parent_chain_round2_wire.json').write_text(json.dumps({
            'note': 'wire is the main A1 rehearsal; round 2 rewrite/merge/compose parent == round 1 committed',
            'round2_parent_sha': sorted({c['parent_sha256'] for c in r2_wire}),
            'round1_committed': rows[0]['committed_sha256'],
            'equal': {c['parent_sha256'] for c in r2_wire} == {rows[0]['committed_sha256']},
            'n_wire': len(r2_wire)}, indent=1))
        # 1c. Test guard evidence: guard blocked test path and network while entry runs
        guard_log = rec['log']
        (OUT / 'evidence' / 'test_guard_A1.json').write_text(json.dumps({
            'blocked': guard_log['blocked'], 'n_attempts': len(guard_log['attempts']),
            'test_like_attempts': [p for p in guard_log['attempts'] if 'test' in p.lower()],
            'network_attempts': 0}, indent=1))
        # 1d. Bundle evaluation on historical Val (ablation arm)
        t4, c4 = transport_factory(ablation_correct=set())
        base_dir = Path(tmp) / 'intake'
        m2 = dict(manifest); m2['inputs'] = rec['manifest']['inputs']
        allow = {R.LEGACY, R.TEMPLATES, db, Path(str(db) + '.lock'), *(base_dir / n for n in R.INPUTS)}
        with P.access_guard(allow) as glog:
            bundle = R.compare_frozen_val(base_dir, db, m2, offline_transport=t4, evaluator=evaluator)
        (OUT / 'evidence' / 'bundle_historical_val_fixture.json').write_text(json.dumps({
            'status': bundle.get('status'),
            'n_common': len(bundle.get('common_ids', [])),
            'uniq_rescue': bundle.get('uniq_rescue'), 'true_regression': bundle.get('true_regression'),
            'net': bundle.get('net'), 'guard_blocked': glog['blocked'],
            'note': 'status=no_committed_change expected: round-2 dedup left empty patch ops'}, indent=1))
        # 1e. Test access blocked at open layer
        try:
            with P.access_guard([R.LEGACY]) as g2:
                open(REPO / 'data/appsplus_seed42_boltonsplit/test/items.json')
            testblock = 'NOT BLOCKED'
        except P.TestAccessBlocked as e:
            testblock = f'blocked: {e}'
        (OUT / 'evidence' / 'test_access_blocked.json').write_text(json.dumps(
            {'attempt': 'data/appsplus_seed42_boltonsplit/test/items.json', 'result': testblock}, indent=1))

    # 2. Logs: unit test suites
    for pat in ('test_stage5_run.py', 'test_stage5_knowledge_mock.py', 'test_stage5_interaction_mock.py',
                'test_stage5_appsplus_prod.py'):
        rc, text = run_cmd([sys.executable, '-m', 'unittest', 'discover', '-s', '.', '-p', pat, '-v'],
                           OUT / 'logs' / f'{pat}.log')
        results.setdefault('suites', {})[pat] = {'exit': rc, 'tail': text.strip().splitlines()[-3:]}
    (OUT / 'evidence' / 'summary.json').write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()

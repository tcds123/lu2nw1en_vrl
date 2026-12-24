"""Run the actual Stage 5 entry point inside a file and transport guard."""
import builtins
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import stage5_run as r


class InjectedCrash(BaseException):
    pass


class EntrypointTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / 'journal.sqlite'
        self.inputs = self.root / 'intake'
        self.inputs.mkdir()
        self.s0 = '# Initial α\n\n## Input Parsing\nPreserve this.\n\n## Strategy\nBase.\n'
        self.train = [self.item('t1'), self.item('t2')]
        self.gate = [self.item('g1') | {'s0_hard': 0}, self.item('g2') | {'s0_hard': 0},
                     self.item('g3') | {'s0_hard': 1}]
        texts = {'train.json': r.canonical(self.train), 'gate.json': r.canonical(self.gate), 's0.md': self.s0}
        for name, text in texts.items():
            (self.inputs / name).write_bytes(text.encode())
        self.manifest = {'mode': 'offline-fixture', 'paid_authorized': False, 'run_id': 'fixture',
                         'arm': 'A1', 'model': 'glm-5.2', 'response_models': ['fixture-glm'], 'route': 'fixture://glm',
                         'inputs': {k: r.digest(v) for k,v in texts.items()}, 'round_qids': [['t1'], ['t2']],
                         'max_attempts': 50, 'max_reserved_tokens': 2_000_000, 'framing_reserve': 1000,
                         'solver_system_template': 'Fixture solver\n{skill_section}',
                         'legacy_sha256': [r.hashed(p.read_bytes()) for p in (r.LEGACY, r.TEMPLATES)]}
        self.calls = []
        self.malformed = False
        self.reject_first = False
        self.dedup = True
        self.reads = []

    def item(self, qid):
        return {'id': qid, 'question': 'fixture ' + qid, 'solver_user': 'solve ' + qid,
                's0_soft': 0., 'test_repr': 'fixture I/O only'}

    def transport(self, key, payload):
        self.calls.append((key, payload))
        role, rnd, qid, body = (payload[k] for k in ('role','round','qid','body'))
        system, user = (x['content'] for x in body['messages'])
        model = 'fixture-glm'
        if role == 'rewrite':
            content = '# Specific new skill\n'
        elif role == 'parent':
            content = '0'
        elif role == 'train':
            content = '1'
        elif role == 'gate':
            content = str(int(qid in ({'g3'} if self.reject_first and rnd == 1 else
                                      {'g1','g3'} if rnd == 1 else {'g1','g2','g3'})))
        elif role == 'distill':
            if key.startswith('A0/'):
                content = '<Experiences>Legacy ' + str(rnd) + '</Experiences>'
            else:
                content = r.canonical([{'slot': 0, 'trigger': 'ordering', 'scope': 'integer arrays',
                                        'recipe': 'check duplicate keys'}])
        elif role == 'merge':
            if key.startswith('A0/'):
                content = f'<Experiences>Pool {rnd}</Experiences>'
            else:
                p = json.loads(user)
                current = p['evidence'][0]['evidence_id']
                if rnd == 2 and self.dedup:
                    prior = p['prior'][0]
                    content = r.canonical([{'evidence_id': current, 'disposition': 'deduplicated', 'reason': 'equivalent',
                                            'knowledge_id': prior['knowledge_id'], 'representative_id': prior['evidence_id']}])
                else:
                    content = r.canonical([{'evidence_id': current, 'disposition': 'retained', 'reason': 'supported',
                                            'knowledge_id': f'k{rnd}'}])
        elif role == 'compose':
            if key.startswith('A0/'):
                content = f'# Full rewrite {rnd}\n\n## Improve\nNew {rnd}\n'
            else:
                p = json.loads(user)
                content = r.canonical({'parent_sha256': 'stale' if self.malformed and rnd == 2 else p['parent_sha256'],
                                       'operations': [{'action':'add','sources':[],'before_hashes':[],
                                                       'outputs':[{'clause_id': f'new/{rnd}', 'text': f'## New {rnd}\nRule.\n'}],
                                                       'evidence_ids':[p['retained'][0]['evidence_id']],
                                                       'reason':'anchored','after_id':None}]})
        else:
            content = '1'
        return {'content': content, 'model': model, 'finish_reason': 'stop', 'usage': {'total_tokens': 10},
                'reasoning_content': None}

    @staticmethod
    def evaluate(_item, content):
        return {'hard': int(content), 'soft': float(content), 'reason': 'stdout mismatch' if content == '0' else ''}

    def exercise(self, crash=lambda *_: None, *, transport=None, entry=r.run):
        # Observe real Python reads and forbid any unlisted data opening. Also block sockets.
        allow = {str(x) for x in (r.LEGACY, r.TEMPLATES, self.db.with_suffix('.sqlite.lock'), self.db)}
        allow |= {str(self.inputs / n) for n in r.INPUTS}
        with ExitStack() as stack:
            for module, meth in ((builtins,'open'), (io,'open'), (os,'open')):
                orig = getattr(module, meth)
                def guard(path, *a, orig=orig, **kw):
                    if not isinstance(path, int):
                        name = os.fsdecode(path)
                        self.reads.append(name)
                        if name not in allow:
                            raise AssertionError(f'not allowlisted: {name}')
                    return orig(path, *a, **kw)
                stack.enter_context(patch.object(module, meth, guard))
            for meth in ('create_connection', 'socket', 'getaddrinfo'):
                stack.enter_context(patch.object(socket, meth, side_effect=AssertionError('network forbidden')))
            return entry(self.inputs, self.db, self.manifest, offline_transport=transport or self.transport,
                         evaluator=self.evaluate, crash=crash)

    def rows(self, sql):
        with sqlite3.connect(self.db) as d:
            return d.execute(sql).fetchall()

    def test_a0_and_a1_inherit_and_role_wire(self):
        for arm in ('A0','A1'):
            with self.subTest(arm=arm):
                self.manifest['arm'] = arm
                self.db = self.root / (arm + '.sqlite')
                self.calls.clear()
                a, b = self.exercise()
                self.assertTrue(a['accepted'] and b['accepted'])
                self.assertEqual(a['committed_sha256'], b['parent_sha256'])
                self.assertEqual(len(self.calls), 30)
                for key, request in self.calls:
                    role = request['role']
                    body = request['body']
                    self.assertEqual(request['attempt'], 1)
                    self.assertTrue(body['stream'])
                    self.assertEqual(body['model'], 'glm-5.2')
                    self.assertEqual(body['chat_template_kwargs'], {'enable_thinking':False})
                    self.assertEqual(body['max_tokens'], r.ROLE[role][0])
                    self.assertEqual(body['temperature'], r.TEMP[request['slot']] if role == 'rewrite' else r.ROLE[role][1])
                    if request['round'] == 2:
                        self.assertEqual(request['parent_sha256'], a['committed_sha256'])
                    if role == 'rewrite':
                        self.assertIn('slightly different angle', body['messages'][1]['content'])
                if arm == 'A1':
                    self.assertTrue(r.skill_from(b['skill']).render().startswith(self.s0))
                    representative = b['pool'][0]['evidence_id']
                    dedup = [x for x in b['pool'] if x['disposition'] == 'deduplicated'][0]
                    self.assertEqual(dedup['representative_id'], representative)
                    self.assertIn(representative, b['lineage']['new/2'])
                else:
                    merge = [req for _,req in self.calls if req['role']=='merge'][-1]
                    self.assertIn('Legacy 2', merge['body']['messages'][1]['content'])
                    self.assertIn('Pool 1', merge['body']['messages'][1]['content'])

    def test_rejected_or_stale_patch_does_not_change_parent(self):
        self.malformed = True
        self.reject_first = True
        a, b = self.exercise()
        self.assertFalse(a['accepted'] or b['accepted'])
        self.assertEqual(a['parent_sha256'], b['committed_sha256'])
        self.assertEqual(b['patch_error'], 'ValueError')
        self.assertEqual((b['lineage'], b['gate']), ({}, {}))

    def test_crash_commit_recovers_without_replaying_receipts(self):
        def crash(stage, key):
            if stage == 'during_commit' and key == '1':
                raise InjectedCrash()
        with self.assertRaises(InjectedCrash):
            self.exercise(crash)
        self.assertEqual(self.rows('select count(*) from rounds'), [(0,)])
        count = len(self.calls)
        a, b = self.exercise()
        self.assertEqual(count, 15)
        self.assertEqual(len(self.calls), 30)
        self.assertEqual(a['committed_sha256'], b['parent_sha256'])
        self.assertEqual(b['spent'], 30)
        self.exercise()
        self.assertEqual(len(self.calls), 30)

    def test_process_death_during_commit(self):
        # os._exit bypasses Python exception/rollback handlers: test SQLite recovery.
        pid = os.fork()
        if not pid:
            try:
                self.exercise(lambda stage, key: os._exit(73) if stage == 'during_commit' and key == '1' else None)
            except BaseException:
                os._exit(72)
            os._exit(71)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 73)
        self.assertEqual(self.rows('select count(*) from rounds'), [(0,)])
        self.assertEqual(self.rows("select count(*) from calls where status='receipt'"), [(15,)])
        a, b = self.exercise()
        self.assertEqual(len(self.calls), 15)
        self.assertTrue(all(key.startswith('A1/2/') for key, _ in self.calls))
        self.assertEqual(a['committed_sha256'], b['parent_sha256'])
        self.assertEqual(b['spent'], 30)

    def test_hard_crash_window_fails_closed(self):
        with self.assertRaises(InjectedCrash):
            self.exercise(lambda stage, _: (_ for _ in ()).throw(InjectedCrash()) if stage == 'after_transport' else None)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.rows('select status from calls'), [('reserved',)])
        with self.assertRaisesRegex(r.StopRun, 'ambiguous request'):
            self.exercise()
        self.assertEqual(len(self.calls), 1)

    def test_paid_or_non_allowlisted_input_rejected(self):
        self.manifest['paid_authorized'] = True
        with self.assertRaises(r.StopRun):
            self.exercise()
        self.assertEqual(self.reads, [])
        self.manifest['paid_authorized'] = False
        (self.inputs / 'train.json').unlink()
        (self.inputs / 'train.json').symlink_to(self.inputs / 'gate.json')
        with self.assertRaisesRegex(r.StopRun, 'regular intake'):
            self.exercise()
        self.assertEqual(self.calls, [])

    def test_attempt_budget_not_reset(self):
        self.manifest['max_attempts'] = 3
        for _ in range(2):
            with self.assertRaisesRegex(r.StopRun, 'attempt cap'):
                self.exercise()
        self.assertEqual(len(self.calls), 3)
        self.manifest['max_attempts'] = 4
        with self.assertRaisesRegex(r.StopRun, 'changed manifest'):
            self.exercise()

    def test_one_bundle_only_after_both_commits(self):
        with self.assertRaises(r.StopRun):
            self.exercise(entry=r.compare_frozen_val)
        self.exercise()
        before = self.rows('select * from rounds')

        def transport(key, payload):
            response = self.transport(key, payload)
            if payload['role'] == 'ablation':
                self.assertIn(self.s0.strip(), payload['body']['messages'][0]['content'])
                response['content'] = str(int(payload['qid'] == 'g3'))
            return response

        result = self.exercise(transport=transport, entry=r.compare_frozen_val)
        self.assertEqual(result['status'], 'historical_val_descriptive')
        self.assertEqual(result['uniq_rescue'], ['g1','g2'])
        self.assertEqual(result['net'], 2)
        self.assertEqual(self.rows('select * from rounds'), before)
        self.assertEqual(len(self.calls), 36)
        self.exercise(transport=transport, entry=r.compare_frozen_val)
        self.assertEqual(len(self.calls), 36)


if __name__ == '__main__':
    unittest.main()

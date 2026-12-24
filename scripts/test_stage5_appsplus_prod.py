"""Production-profile rehearsal for Stage 5 APPS-Plus: real entry, fake transport, 0 API.

Runs the actual `stage5_run.run` / `compare_frozen_val` entry on the frozen
Train / historical-Val / S0 inputs (pinned SHA-256 from the 2026-12-16 manifest)
under a file+network guard, with:
  * the shared stage5_run fake transport (never touches a socket);
  * a real stdin evaluator?  No: judge calls here are stubbed hard/soft labels so
    nothing executes candidate code; only contract/ledger/chain is exercised.
"""
import builtins
import io
import json
import os
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import stage5_appsplus_prod as P
import stage5_run as R

REPO = Path(__file__).resolve().parents[1]
RUN_DIR = REPO / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'
TRAIN_CACHE = REPO / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json'


class InjectedCrash(BaseException):
    pass


class ProdRehearsalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prod = P.load_frozen_inputs()
        cls.gate = P.gate_rows_with_s0(cls.prod, RUN_DIR)
        cls.train = cls.prod['train']
        cls.manifest = cls.prod['manifest']

    def setUp(self):
        self._calls = []
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / 'journal.sqlite'
        self.inputs = self.root / 'intake'
        self.inputs.mkdir()
        # frozen fixture subset: 2 train items per round, 3 gate rows incl. one S0-pass
        self.train_rows = [{**x, 's0_soft': 0.0} for x in self.train if str(x['id']) in ('1', '10')]
        self.gate_rows = [g for g in self.gate if g['s0_hard'] == 0][:2] + [g for g in self.gate if g['s0_hard'] == 1][:1]
        self.s0 = self.prod['s0']
        self.hashes = None
        self.manifest = self.base_manifest('A1')

    def base_manifest(self, arm, qids=None):
        return {'mode': 'offline-fixture', 'paid_authorized': False, 'run_id': 'prod-rehearsal',
                'arm': arm, 'model': 'glm-5.2', 'response_models': ['fixture-glm'],
                'route': 'fixture://glm', 'inputs': None,
                'round_qids': qids or [[str(self.train_rows[0]['id'])], [str(self.train_rows[1]['id'])]],
                'max_attempts': 200, 'max_reserved_tokens': 5_000_000, 'framing_reserve': 1000,
                'solver_system_template': 'Fixture solver\n{skill_section}',
                'hint_mode': 'generic',
                'a1_system': {'distill': P.A1_DISTILL_SYSTEM, 'merge': P.A1_MERGE_SYSTEM,
                              'compose': P.A1_COMPOSE_SYSTEM},
                'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)]}

    def evaluate(self, _item, content):
        return {'hard': int(content == '1'), 'soft': 1.0 if content == '1' else 0.0,
                'reason': '' if content == '1' else 'stdout mismatch'}

    def calls(self):
        self._calls = []
        return self._calls

    def transport(self, key, payload):
        self._calls.append((key, payload))
        role, rnd, qid, body = (payload[k] for k in ('role', 'round', 'qid', 'body'))
        assert body['stream'] is True and body['model'] == 'glm-5.2'
        model = 'fixture-glm'
        if role == 'rewrite':
            content = '# Specific new skill\n'
        elif role == 'parent':
            content = '0'
        elif role == 'train':
            content = '1'
        elif role == 'gate':
            content = str(int(qid in ({self.gate_rows[0]['id'], self.gate_rows[2]['id']} if rnd == 1
                                      else {g['id'] for g in self.gate_rows})))
        elif role == 'distill':
            content = R.canonical([{'slot': 0, 'trigger': 'ordering', 'scope': 'integer arrays',
                                    'recipe': 'check duplicate keys'}])
        elif role == 'merge':
            p = json.loads(body['messages'][1]['content'])
            cur = p['evidence'][0]['evidence_id']
            if rnd == 2 and p['prior']:
                prior = p['prior'][0]
                content = R.canonical([{'evidence_id': cur, 'disposition': 'deduplicated', 'reason': 'equivalent',
                                        'knowledge_id': prior['knowledge_id'],
                                        'representative_id': prior['evidence_id']}])
            else:
                content = R.canonical([{'evidence_id': cur, 'disposition': 'retained', 'reason': 'supported',
                                        'knowledge_id': f'k{rnd}'}])
        elif role == 'compose':
            p = json.loads(body['messages'][1]['content'])
            content = R.canonical({'parent_sha256': p['parent_sha256'],
                                   'operations': [{'action': 'add', 'sources': [], 'before_hashes': [],
                                                   'outputs': [{'clause_id': f'new/{rnd}',
                                                                'text': f'## New {rnd}\nRule.\n'}],
                                                   'evidence_ids': [p['retained'][0]['evidence_id']],
                                                   'reason': 'anchored', 'after_id': None}]})
        else:
            content = '1'
        return {'content': content, 'model': model, 'finish_reason': 'stop',
                'usage': {'total_tokens': 10}, 'reasoning_content': None}

    def guarded(self, entry, crash=lambda *_: None, transport=None):
        m = dict(self.manifest)
        if entry is R.compare_frozen_val:
            base = Path(self.db).parent / 'intake'
            m = self._shaped_manifest(base)
            allow = {R.LEGACY, R.TEMPLATES, self.db, Path(str(self.db) + '.lock'),
                     *(base / n for n in R.INPUTS)}
            with P.access_guard(allow) as log:
                out = entry(base, self.db, m, offline_transport=transport or self.transport,
                            evaluator=self.evaluate, crash=crash)
            return out, log
        out, receipt = P.run_offline_guarded(self.train_rows, self.gate_rows, self.s0, m,
                                             transport=transport or self.transport, evaluator=self.evaluate,
                                             db_path=self.db, crash=crash)
        return out, receipt['log']

    def _shaped_manifest(self, base):
        # the intake exists after the rehearsal that produced the journal; pin its hashes
        if not (base / 'train.json').exists():
            raise AssertionError('run the rehearsal before compare_frozen_val')
        m = dict(self.manifest)
        m['inputs'] = {n: R.hashed((base / n).read_bytes()) for n in R.INPUTS}
        return m

    def test_real_inputs_guard_and_no_test_access(self):
        self.calls()
        result, log = self.guarded(R.run)
        self.assertTrue(len(result) == 2)
        self.assertEqual(log['blocked'], [])
        # every attempt must be inside the allowlist; nothing under a test dir
        self.assertFalse(any('test' in x.lower() for x in log['attempts']))
        # the guard saw only intake/journal/legacy-source opens; nothing Test-like
        self.assertTrue(log['attempts'])
        self.assertTrue(all('appsplus_seed42_boltonsplit/test' not in p.lower() for p in log['attempts']))
        self.assertEqual(result[1]['spent'], 30)

    def test_test_path_blocked_at_open_layer(self):
        with self.assertRaises(P.TestAccessBlocked):
            with P.access_guard([R.LEGACY]) as log:
                open(REPO / 'data/appsplus_seed42_boltonsplit/test/items.json')
        self.assertTrue(any('test' in p.lower() for p in log['attempts']))

    def test_parent_hash_chain_and_no_test_strings(self):
        self.calls()
        result, _ = self.guarded(R.run)
        self._calls = []
        chain = P.parent_chain(result, R.parse_skill(self.s0).sha256)
        self.assertEqual(chain[1]['parent_sha256'], chain[0]['committed_sha256'])
        self.assertEqual(chain[2]['parent_sha256'], chain[1]['committed_sha256'])
        self.assertNotEqual(chain[1]['committed_sha256'], chain[0]['committed_sha256'])
        for row in result:
            self.assertNotIn('/test/', json.dumps(row).lower())
            self.assertNotIn('boltonsplit/test', json.dumps(row).lower())

    def test_crash_recovery_keeps_chain_and_budget(self):
        def crash(stage, key):
            if stage == 'during_commit' and key == '1':
                raise InjectedCrash()
        with self.assertRaises(InjectedCrash):
            self.guarded(R.run, crash)
        self.assertEqual(P.committed_rows(self.db), [])
        result, _ = self.guarded(R.run)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1]['spent'], 30)

    def test_bundle_on_historical_val_label(self):
        self.calls()
        self.guarded(R.run)
        def transport(key, payload):
            response = self.transport(key, payload)
            if payload['role'] == 'ablation':
                response['content'] = '0'
            return response
        out, log = self.guarded(R.compare_frozen_val, transport=transport)
        self.assertEqual(out['status'], 'historical_val_descriptive')
        self.assertTrue(set(out['common_ids']) <= {str(g['id']) for g in self.gate_rows})


if __name__ == '__main__':
    unittest.main()

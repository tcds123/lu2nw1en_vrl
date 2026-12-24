"""Stage 5.2 manual recovery through the real stage5_run entry (fake transport)."""
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data/zhuldz/skillopt')
import stage5_run as R  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_manual_recovery as M  # noqa: E402

REPO = HERE.parent
RUN_DIR = REPO / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'


class Crash(BaseException):
    pass


class ManualRecoveryE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prod = P.load_frozen_inputs()
        cls.s0 = cls.prod['s0']
        cls.gate = P.gate_rows_with_s0(cls.prod, RUN_DIR)
        cls.train = [{**x, 's0_soft': 0.0} for x in cls.prod['train'] if str(x['id']) in ('1', '10')]
        cls.manifest = {'mode': 'offline-fixture', 'paid_authorized': False, 'run_id': 'recover-e2e',
                        'arm': 'A1', 'model': 'glm-5.2', 'response_models': ['fixture-glm'],
                        'route': 'fixture://glm', 'round_qids': [['1'], ['10']],
                        'max_attempts': 5000, 'max_reserved_tokens': 80_000_000, 'framing_reserve': 1000,
                        'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE, 'hint_mode': 'generic',
                        'a1_system': {'distill': P.A1_DISTILL_SYSTEM, 'merge': P.A1_MERGE_SYSTEM,
                                      'compose': P.A1_COMPOSE_SYSTEM},
                        'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)]}

    def transport(self, calls):
        def tr(key, payload):
            calls.append(key)
            rnd, role = payload['round'], payload['role']
            if role == 'rewrite':
                c = '# Specific new skill\n'
            elif role == 'parent':
                c = '0'
            elif role == 'train':
                c = '1'
            elif role == 'gate':
                c = '0'
            elif role == 'distill':
                c = json.dumps([{'slot': 0, 'trigger': 't', 'scope': 's', 'recipe': 'r'}])
            elif role == 'merge':
                p = json.loads(payload['body']['messages'][1]['content'])
                c = json.dumps([{'evidence_id': e['evidence_id'], 'disposition': 'retained', 'reason': 'ok',
                                 'knowledge_id': 'k' + e['evidence_id'][-6:]} for e in p['evidence']]) if p['evidence'] else '[]'
            elif role == 'compose':
                p = json.loads(payload['body']['messages'][1]['content'])
                ops = [] if not p['retained'] else [{
                    'action': 'add', 'sources': [], 'before_hashes': [],
                    'outputs': [{'clause_id': f'n/{rnd}', 'text': f'## N{rnd}\nR.\n'}],
                    'evidence_ids': [p['retained'][0]['evidence_id']], 'reason': 'x', 'after_id': None}]
                c = json.dumps({'parent_sha256': p['parent_sha256'], 'operations': ops})
            else:
                c = '1'
            return {'content': c, 'model': 'fixture-glm', 'finish_reason': 'stop',
                    'usage': {'total_tokens': 10}, 'reasoning_content': None}
        return tr

    @staticmethod
    def ev(i, c):
        return {'hard': int(c == '1'), 'soft': float(c == '1'), 'reason': ''}

    def test_ambiguous_fails_closed_until_human_decision_then_replays_once(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = os.path.join(tmp.name, 'j.sqlite')
        def crash(st, key):
            if st == 'after_transport' and key == 'A1/1/parent/1/-':
                raise Crash()
        with self.assertRaises(Crash):
            P.run_offline_guarded(self.train, self.gate, self.s0, self.manifest,
                                  transport=self.transport([]), evaluator=self.ev, db_path=db, crash=crash)
        amb = M.list_ambiguous(db)
        self.assertEqual([a['call_id'] for a in amb], ['A1/1/parent/1/-'])
        # no decision -> resume must fail closed
        with self.assertRaisesRegex(R.StopRun, 'ambiguous request'):
            P.run_offline_guarded(self.train, self.gate, self.s0, self.manifest,
                                  transport=self.transport([]), evaluator=self.ev, db_path=db)
        # human replay decision -> one re-issue under #r2, original stays voided
        M.record_decision(db, 'A1/1/parent/1/-', 'replay', operator='tester',
                          reason='gateway log: request never charged', evidence='mock log')
        calls2 = []
        rows, _ = P.run_offline_guarded(self.train, self.gate, self.s0, self.manifest,
                                        transport=self.transport(calls2), evaluator=self.ev, db_path=db)
        self.assertEqual([k for k in calls2 if k.endswith('#r2')], ['A1/1/parent/1/-#r2'])
        self.assertEqual(len(rows), 2)
        with sqlite3.connect(db) as d:
            st = dict(d.execute("select id,status from calls where id like 'A1/1/parent/1%'").fetchall())
        self.assertEqual(st, {'A1/1/parent/1/-': 'voided', 'A1/1/parent/1/-#r2': 'receipt'})
        # idempotent third resume: zero calls
        calls3 = []
        P.run_offline_guarded(self.train, self.gate, self.s0, self.manifest,
                              transport=self.transport(calls3), evaluator=self.ev, db_path=db)
        self.assertEqual(calls3, [])

    def test_accept_infra_marks_charged_infra_without_replay(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = os.path.join(tmp.name, 'j.sqlite')
        def crash(st, key):
            if st == 'after_transport' and key == 'A1/1/parent/1/-':
                raise Crash()
        with self.assertRaises(Crash):
            P.run_offline_guarded(self.train, self.gate, self.s0, self.manifest,
                                  transport=self.transport([]), evaluator=self.ev, db_path=db, crash=crash)
        M.record_decision(db, 'A1/1/parent/1/-', 'accept_infra', operator='tester', reason='charged, no response')
        calls2 = []
        rows, _ = P.run_offline_guarded(self.train, self.gate, self.s0, self.manifest,
                                        transport=self.transport(calls2), evaluator=self.ev, db_path=db)
        self.assertNotIn('A1/1/parent/1/-', calls2)
        self.assertNotIn('A1/1/parent/1/-#r2', calls2)
        with sqlite3.connect(db) as d:
            status = d.execute("select status from calls where id='A1/1/parent/1/-'").fetchone()[0]
        self.assertEqual(status, 'manual_infra')
        self.assertEqual(len(rows), 2)


if __name__ == '__main__':
    unittest.main()

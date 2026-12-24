"""Tests for Stage 5.2 manual recovery of reserved-without-receipt calls."""
import json
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

import stage5_manual_recovery as M


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / 'j.sqlite'
        with sqlite3.connect(self.db) as d:
            d.execute('CREATE TABLE calls(id TEXT PRIMARY KEY, request TEXT NOT NULL, response TEXT, status TEXT NOT NULL, reserved_tokens INTEGER NOT NULL)')
            d.execute("INSERT INTO calls VALUES('k1', ?, NULL, 'reserved', 100)", (json.dumps({'role': 'parent', 'round': 1, 'qid': '1', 'slot': None}),))
            d.execute("INSERT INTO calls VALUES('k2', ?, '{}', 'receipt', 100)", (json.dumps({'role': 'parent', 'round': 1, 'qid': '2'}),))

    def test_list_only_reserved(self):
        amb = M.list_ambiguous(self.db)
        self.assertEqual([a['call_id'] for a in amb], ['k1'])
        self.assertEqual(amb[0]['latest_decision'], None)

    def test_no_decision_means_no_apply(self):
        self.assertIsNone(M.apply_decision(self.db, 'k1'))

    def test_replay_requires_operator_and_voids_once(self):
        with self.assertRaises(ValueError):
            M.record_decision(self.db, 'k1', 'replay', operator='', reason='x')
        M.record_decision(self.db, 'k1', 'replay', operator='alice', reason='gateway 0 charge confirmed', evidence='log line 12')
        self.assertEqual(M.apply_decision(self.db, 'k1')['status'], 'voided')
        # decision is append-only and cannot be re-applied
        with self.assertRaises(RuntimeError):
            M.record_decision(self.db, 'k1', 'accept_infra', operator='bob', reason='x')

    def test_accept_infra_writes_infra_receipt(self):
        M.record_decision(self.db, 'k1', 'accept_infra', operator='alice', reason='charged, no response')
        r = M.apply_decision(self.db, 'k1')
        self.assertEqual(r['status'], 'manual_infra')
        with sqlite3.connect(self.db) as d:
            row = d.execute("SELECT status, response FROM calls WHERE id='k1'").fetchone()
        self.assertEqual(row[0], 'manual_infra')
        self.assertIn('manual_recovery', row[1])

    def test_abort_stops(self):
        M.record_decision(self.db, 'k1', 'abort', operator='alice', reason='budget cap')
        with self.assertRaises(RuntimeError):
            M.apply_decision(self.db, 'k1')

    def test_decision_on_receipt_row_rejected(self):
        with self.assertRaises(RuntimeError):
            M.record_decision(self.db, 'k2', 'replay', operator='alice', reason='x')

    def test_unknown_key(self):
        with self.assertRaises(KeyError):
            M.record_decision(self.db, 'nope', 'replay', operator='alice', reason='x')

    def test_append_only_audit(self):
        M.record_decision(self.db, 'k1', 'replay', operator='alice', reason='ok', evidence='e')
        with sqlite3.connect(self.db) as d:
            rows = d.execute('SELECT call_id, decision, operator, reason, evidence_sha256, ts FROM recovery_decisions').fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], 'replay')
        self.assertIsNotNone(rows[0][4])


if __name__ == '__main__':
    unittest.main()

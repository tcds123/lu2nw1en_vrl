"""Key tests for production v2 (fence-tolerant A1) — only the necessary checks."""
import json
import sys
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data/zhuldz/skillopt')
import stage5_prod_v2 as V2  # noqa: E402
import stage5_run as V1  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402

S0 = '# T\n\n## Input Parsing\nKeep.\n\n## Strategy\nBase.\n'


class FenceParse(unittest.TestCase):
    def test_pure_and_fenced(self):
        self.assertEqual(V2.parse_json_lenient('[]'), [])
        self.assertEqual(V2.parse_json_lenient('```json\n[]\n```'), [])
        self.assertEqual(V2.parse_json_lenient('```json\n{"a": 1}\n```'), {'a': 1})
        with self.assertRaises(json.JSONDecodeError):
            V2.parse_json_lenient('not json')

    def test_merge_fenced_real_shape(self):
        ev = [V1.Evidence('r', 1, '1', 'A1/1/train/1/0', 'stdout mismatch', 'a'*64,
                          'A1/1/parent/1/-', 'trig', 'scope', 'recipe')]
        text = '```json\n' + json.dumps([{"evidence_id": ev[0].evidence_id, "disposition": "retained",
                                          "reason": "ok", "knowledge_id": "k1"}]) + '\n```'
        dec, err = V2.a1_merge(tuple(ev), '', lambda role, prompt: {'content': text})
        self.assertIsNone(err)
        self.assertEqual(dec[ev[0].evidence_id].disposition, 'retained')

    def test_merge_invalid_still_fails(self):
        ev = [V1.Evidence('r', 1, '1', 'A1/1/train/1/0', 'stdout mismatch', 'a'*64,
                          'A1/1/parent/1/-', 'trig', 'scope', 'recipe')]
        bad = '```json\n' + json.dumps([{"evidence_id": ev[0].evidence_id, "disposition": "made_up",
                                          "reason": "x"}]) + '\n```'
        dec, err = V2.a1_merge(tuple(ev), '', lambda role, prompt: {'content': bad})
        self.assertEqual(err, 'ValueError')
        self.assertEqual(dec[ev[0].evidence_id].disposition, 'unknown')

    def test_compose_fenced_patch_applies_with_all_checks(self):
        parent = V1.parse_skill(S0)
        protected = frozenset({'s0/0'})
        import hashlib
        def d(t): return hashlib.sha256(t.encode()).hexdigest()
        doc = {'parent_sha256': parent.sha256, 'operations': [{
            'action': 'add', 'sources': [], 'before_hashes': [],
            'outputs': [{'clause_id': 'new/1', 'text': '## New\nRule.\n'}],
            'evidence_ids': ['exp:1'], 'reason': 'r', 'after_id': None}]}
        dec = {'exp:1': V1.Decision('exp:1', 'retained', 'ok', 'k1')}
        sk, ops = V2.accepted_patch(parent, '```json\n' + json.dumps(doc) + '\n```', dec, protected)
        self.assertEqual(len(ops), 1)
        self.assertNotEqual(sk.sha256, parent.sha256)
        # stale parent still rejected
        doc2 = dict(doc, parent_sha256='deadbeef')
        with self.assertRaises(ValueError):
            V2.accepted_patch(parent, '```json\n' + json.dumps(doc2) + '\n```', dec, protected)
        # protected clause still rejected
        doc3 = dict(doc, operations=[{'action': 'modify', 'sources': ['s0/0'],
                                      'before_hashes': [d(parent.clauses[0].text)],
                                      'outputs': [{'clause_id': 's0/0', 'text': '## X\nY.\n'}],
                                      'evidence_ids': ['exp:1'], 'reason': 'r', 'after_id': None}])
        with self.assertRaises(ValueError):
            V2.accepted_patch(parent, '```json\n' + json.dumps(doc3) + '\n```', dec, protected)

    def test_frozen_v1_untouched(self):
        from hashlib import sha256
        self.assertEqual(sha256(Path(V1.__file__).read_bytes()).hexdigest(), V2.V1_SHA)


class ComposeIntents(unittest.TestCase):
    def setUp(self):
        self.parent = V1.parse_skill(S0)

    def test_decision_table(self):
        self.assertEqual(V2.classify_parent({'hard': 0, 'infra': False}, 0), V2.FAIL_CURRENT)
        self.assertEqual(V2.classify_parent({'hard': 1, 'infra': False}, 0), V2.FAIL_CURRENT_PASS)
        self.assertEqual(V2.classify_parent({'hard': None, 'infra': True}, 0), V2.FAIL_INFRA)
        self.assertEqual(V2.classify_parent({'hard': 0, 'infra': False}, 1), V2.FAIL_HISTORICAL)
        self.assertTrue(V2.may_anchor(V2.FAIL_CURRENT))
        for s in (V2.FAIL_CURRENT_PASS, V2.FAIL_INFRA, V2.FAIL_HISTORICAL):
            self.assertFalse(V2.may_anchor(s))

    def test_compose_from_intents_fenced(self):
        dec = {'exp:1': V1.Decision('exp:1', 'retained', 'ok', 'knw:k1')}
        intents = [{'intent': 'add', 'text': '## New Rule\n- do it.\n', 'evidence_ids': ['exp:1'],
                    'reason': 'r', 'knowledge_id': 'knw:k1'}]
        sk, ops, created = V2.compose_from_intents(
            self.parent, '```json\n' + json.dumps(intents) + '\n```', dec, frozenset({'s0/0'}))
        self.assertEqual(len(ops), 1)
        self.assertNotEqual(sk.sha256, self.parent.sha256)

    def test_empty_intents_rejected(self):
        with self.assertRaises(ValueError):
            V2.compose_from_intents(self.parent, '[]', {}, frozenset({'s0/0'}))


if __name__ == '__main__':
    unittest.main()

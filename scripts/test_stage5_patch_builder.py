"""Key tests: deterministic patch builder + end-to-end apply on the real 1758 merge output."""
import json, sys
from pathlib import Path
import unittest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, '/data/zhuldz/skillopt')
import stage5_run as V1, stage5_prod_v2 as V2, stage5_patch_builder as B
from stage5_knowledge_mock import Decision

S0 = open('/data/zhuldz/skillopt/skillopt/envs/appsplus/skills/initial.md').read()
PROTECTED = frozenset({'s0/0'})


class Builder(unittest.TestCase):
    def setUp(self):
        self.parent = V1.parse_skill(S0)
        self.dec = {'exp:1': Decision('exp:1', 'retained', 'ok', 'knw:demo-fix')}
        self.add = {'intent': 'add', 'text': '## Boundary-State Validation in DP\n- Validate the last cell.\n',
                    'after_clause_id': None, 'evidence_ids': ['exp:1'],
                    'reason': 'anchored to terminal-validation failure', 'knowledge_id': 'knw:demo-fix'}

    def test_add_from_real_1758_intent_applies(self):
        ops, created = B.build_operations(self.parent, [self.add], self.dec, PROTECTED)
        self.assertEqual(len(ops), 1)
        self.assertTrue(created[0].startswith('new/demo-fix-boundary-state'))
        self.assertEqual(ops[0].sources, ()) and self.assertEqual(ops[0].before_hashes, ())
        sk, applied = V1.accepted_patch(self.parent, json.dumps({
            'parent_sha256': self.parent.sha256,
            'operations': [{'action': o.action, 'sources': list(o.sources),
                            'before_hashes': list(o.before_hashes),
                            'outputs': [{'clause_id': c.clause_id, 'text': c.text} for c in o.outputs],
                            'evidence_ids': list(o.evidence_ids), 'reason': o.reason, 'after_id': o.after_id}
                           for o in ops]}), self.dec, PROTECTED)
        self.assertEqual(len(applied), 1)
        self.assertEqual([c.clause_id for c in sk.clauses][-1], created[0])
        # untouched bytes preserved
        self.assertEqual(sk.render()[:-len(ops[0].outputs[0].text)], self.parent.render())

    def test_anchor_inserts_in_place(self):
        intent = dict(self.add, after_clause_id='s0/1')
        ops, _ = B.build_operations(self.parent, [intent], self.dec, PROTECTED)
        sk, _ = V1.accepted_patch(self.parent, json.dumps({
            'parent_sha256': self.parent.sha256,
            'operations': [{'action': 'add', 'sources': [], 'before_hashes': [],
                            'outputs': [{'clause_id': ops[0].outputs[0].clause_id,
                                         'text': ops[0].outputs[0].text}],
                            'evidence_ids': ['exp:1'], 'reason': 'r', 'after_id': 's0/1'}]}), self.dec, PROTECTED)
        ids = [c.clause_id for c in sk.clauses]
        self.assertEqual(ids[:3], ['s0/0', 's0/1', ops[0].outputs[0].clause_id])

    def test_deterministic_ids_collision_safe(self):
        a, _ = B.build_operations(self.parent, [self.add], self.dec, PROTECTED)
        b, _ = B.build_operations(self.parent, [dict(self.add, text='## Boundary-State Validation in DP\n- x\n')],
                                  self.dec, PROTECTED)
        self.assertEqual(a[0].outputs[0].clause_id, b[0].outputs[0].clause_id)
        taken = {a[0].outputs[0].clause_id}
        self.assertNotEqual(B.new_clause_id('knw:demo-fix', 'Boundary-State Validation in DP', taken),
                            a[0].outputs[0].clause_id)

    def test_rejections_never_repaired(self):
        bad = [
            dict(self.add, evidence_ids=['exp:unknown']),            # not retained evidence
            dict(self.add, text='No heading\n'),                    # not a rendered section
            dict(self.add, text='## A\n## B\n'),                    # two sections
            dict(self.add, text='## ' + 'x' * 1700 + '\n'),         # too long
            dict(self.add, evidence_ids=[]),                        # no evidence
            {'intent': 'modify', 'target': 's0/0', 'text': '## X\n- y\n', 'evidence_ids': ['exp:1'], 'reason': 'r'},
            {'intent': 'modify', 'target': 's0/99', 'text': '## X\n- y\n', 'evidence_ids': ['exp:1'], 'reason': 'r'},
            {'intent': 'merge', 'targets': ['s0/1'], 'text': '## Input Parsing\n- y\n', 'evidence_ids': ['exp:1'], 'reason': 'r'},
            {'intent': 'rewrite-all', 'text': 'x', 'evidence_ids': ['exp:1'], 'reason': 'r'},
        ]
        for intent in bad:
            with self.subTest(intent=str(intent)[:60]):
                with self.assertRaises(B.PatchIntentError):
                    B.build_operations(self.parent, [intent], self.dec, PROTECTED)

    def test_max_two_touched(self):
        two = [dict(self.add, text='## X1\n- a\n'), dict(self.add, text='## X2\n- b\n')]
        ops, _ = B.build_operations(self.parent, two, self.dec, PROTECTED)
        self.assertEqual(len(ops), 2)
        three = two + [dict(self.add, text='## X3\n- c\n')]
        with self.assertRaises(B.PatchIntentError):
            B.build_operations(self.parent, three, self.dec, PROTECTED)

    def test_real_1758_merge_output_end_to_end(self):
        """Reuse 1758's real distill+merge artefacts: retained knowledge -> built patch -> commit."""
        out = Path('/data/zhuldz/lunwen/docs/stage5_overnight_report/1758/validation_result.json')
        if not out.exists():
            self.skipTest('1758 artefacts missing')
        res = json.loads(out.read_text())
        dec = {k: Decision(**v) for k, v in res['merge_decisions'].items()}
        retained = [v for v in res['merge_decisions'].values() if v['disposition'] == 'retained']
        self.assertEqual(len(retained), 1)
        rec = res['distill_raw'][0]
        text = f"## Boundary-State Validation in DP\n- When: {rec['trigger']}\n- Where: {rec['scope']}\n- Fix: {rec['recipe']}\n"
        ops, created = B.build_operations(self.parent, [{
            'intent': 'add', 'text': text, 'after_clause_id': None,
            'evidence_ids': [retained[0]['evidence_id']], 'reason': 'real 1758 retained knowledge',
            'knowledge_id': retained[0]['knowledge_id']}], dec, PROTECTED)
        sk, applied = V1.accepted_patch(self.parent, json.dumps({
            'parent_sha256': self.parent.sha256,
            'operations': [{'action': o.action, 'sources': list(o.sources),
                            'before_hashes': list(o.before_hashes),
                            'outputs': [{'clause_id': c.clause_id, 'text': c.text} for c in o.outputs],
                            'evidence_ids': list(o.evidence_ids), 'reason': o.reason, 'after_id': o.after_id}
                           for o in ops]}), dec, PROTECTED)
        self.assertEqual(len(applied), 1)
        self.assertNotEqual(sk.sha256, self.parent.sha256)
        print('\n  1758 committed skill sha:', sk.sha256, 'clause:', created[0])


if __name__ == '__main__':
    unittest.main()

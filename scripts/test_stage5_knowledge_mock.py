import unittest
from dataclasses import replace

from stage5_knowledge_mock import (
    Clause, Decision, Evidence, MockPlan, Patch, Skill, apply_patches,
    ablate_committed_bundle, audit_frozen, check_decisions, compare, digest, paired_inference, run_mock,
)


class KnowledgeMock(unittest.TestCase):
    def setUp(self):
        self.s0 = Skill((Clause('contract', 'Contract\n'), Clause('io', 'Read input\n'), Clause('types', 'Use integers\n')))
        self.plan = MockPlan((('t1', 't2'), ('t3', 't4')), ('g1', 'g2', 'g3'), ('a1', 'a2', 'a3', 'a4'))
        self.ref = {'g1': 0, 'g2': 0, 'g3': 1}

    def evidence(self, arm='A1', rnd=1, qid='t1'):
        return Evidence(arm, rnd, qid, f'{rnd}/{qid}/0', 'duplicate value breaks order', digest('raw response'),
                        f'raw/{qid}', 'sorted stream with duplicate values', 'stable-order tasks', 'retain equal values')

    def test_two_round_budget_parent_and_gate_parity(self):
        calls = {}
        for arm in ('A0', 'A1'):
            calls[arm] = []

            def generate(parent, qid, rnd, slot):
                calls[arm].append((rnd, qid, slot, parent.sha256))
                return f'{rnd}/{qid}/{slot}'

            def compose(arm, parent, rollouts, rnd):
                e = self.evidence(arm, rnd, next(iter(rollouts)))
                decision = Decision(e.evidence_id, 'retained', 'independent trigger', f'k{rnd}')
                new = Clause(f'c{rnd}', ('Rescue one\n' if rnd == 1 else 'Regression\n'))
                op = Patch('add', (), (), (new,), (e.evidence_id,), 'anchored local addition')
                proposal = (parent.sha256, (op,)) if arm == 'A1' else Skill((*parent.clauses, new))
                return proposal, (e,), (decision,)

            def evaluate(skill, ids):
                self.assertEqual(ids, self.plan.gate_ids)
                return dict(zip(ids, (1, 0, int('Regression' not in skill.render()))))

            r1, r2 = run_mock(self.plan, arm, self.s0, generate, compose, evaluate, self.ref,
                              frozenset({'contract'}))
            self.assertTrue(r1.accepted)
            self.assertFalse(r2.accepted)
            self.assertEqual(r2.parent, r1.committed)
            self.assertEqual(r2.committed, r1.committed)
            self.assertTrue(all(p == r1.committed.sha256 for rnd, _, _, p in calls[arm] if rnd == 2))
            self.assertEqual(len(calls[arm]), 16)
            self.assertEqual(r2.metrics['regression'], 1)
            if arm == 'A1':
                self.assertEqual(ablate_committed_bundle((r1, r2)).render(), self.s0.render())
                with self.assertRaises(ValueError):
                    ablate_committed_bundle((replace(r1, committed=self.s0), r2))
        self.assertEqual(calls['A0'], calls['A1'])

    def test_successful_local_operations(self):
        e = self.evidence()
        decisions = check_decisions((e,), (Decision(e.evidence_id, 'retained', 'supported', 'k'),))
        for action, sources, outputs, expected in [
            ('add', (), (Clause('new', 'Check duplicates\n'),), 'Contract\nCheck duplicates\nRead input\nUse integers\n'),
            ('modify', ('io',), (Clause('io', 'Read all input\n'),), 'Contract\nRead all input\nUse integers\n'),
            ('delete', ('io',), (), 'Contract\nUse integers\n'),
            ('merge', ('io', 'types'), (Clause('io', 'Read integer input\n'),), 'Contract\nRead integer input\n'),
        ]:
            with self.subTest(action=action):
                by_id = {c.clause_id: c for c in self.s0.clauses}
                op = Patch(action, sources, tuple(digest(by_id[x].text) for x in sources), outputs,
                           (e.evidence_id,), 'supported local edit', 'contract' if action == 'add' else None)
                result = apply_patches(self.s0, self.s0.sha256, (op,), decisions, frozenset({'contract'}))
                self.assertEqual(result.render(), expected)
                self.assertEqual(result.clauses[0], self.s0.clauses[0])

    def test_reject_blind_and_nonlocal_patches(self):
        e = self.evidence()
        keep = Decision(e.evidence_id, 'retained', 'supported', 'k')
        addition = Patch('add', (), (), (Clause('x', 'New\n'),), (e.evidence_id,), 'add')
        delete_contract = Patch('delete', ('contract',), (digest('Contract\n'),), (), (e.evidence_id,), 'delete')
        unknown_operation = replace(addition, action='rewrite')
        for patches, digest_, decisions in [
            ((addition,), 'wrong parent', {e.evidence_id: keep}),
            ((addition,), self.s0.sha256, {}),
            ((delete_contract,), self.s0.sha256, {e.evidence_id: keep}),
            ((unknown_operation,), self.s0.sha256, {e.evidence_id: keep}),
            ((replace(delete_contract, sources=('io',)),), self.s0.sha256, {e.evidence_id: keep}),
            ((addition, replace(addition, outputs=(Clause('y', 'y'),)), replace(addition, outputs=(Clause('z', 'z'),))),
             self.s0.sha256, {e.evidence_id: keep}),
        ]:
            with self.subTest(patches=patches):
                with self.assertRaises(ValueError):
                    apply_patches(self.s0, digest_, patches, decisions, frozenset({'contract'}))

    def test_dedup_unknown_conflict_and_missing(self):
        e1 = self.evidence()
        e2 = replace(e1, rollout_id='another')
        e3 = replace(e2, trigger='distinct trigger')
        e4 = replace(e2, scope='complement scope')
        e5 = replace(e2, recipe='proposal explicitly ruled out')
        e6 = replace(e2, recipe='proposal omitted without semantic representative')
        kept = Decision(e1.evidence_id, 'retained', 'reference', 'k')
        dedup = Decision(e2.evidence_id, 'deduplicated', 'same verified trigger/scope/recipe', 'k', e1.evidence_id)
        unknown = Decision(e3.evidence_id, 'unknown', 'no evidence to decide')
        conflict = Decision(e4.evidence_id, 'conflict', 'contradictory recipe in overlapping scope')
        rejected = Decision(e5.evidence_id, 'rejected', 'negative paired evidence')
        dropped = Decision(e6.evidence_id, 'dropped', 'audited omission')
        all_e = (e1, e2, e3, e4, e5, e6)
        all_d = (kept, dedup, unknown, conflict, rejected, dropped)
        self.assertEqual(len(check_decisions(all_e, all_d)), 6)
        with self.assertRaises(ValueError):
            check_decisions(all_e, all_d[:-1])
        with self.assertRaises(ValueError):
            check_decisions((e1, e2), (kept, replace(dedup, representative_id='missing')))
        with self.assertRaises(ValueError):
            replace(e1, failure_reason=' ')

    def test_audit_counterfactual_and_infra(self):
        full = Skill((*self.s0.clauses, Clause('new', 'New\n')))
        scores = {full.sha256: (1, 0, 0, None), self.s0.sha256: (0, 1, 1, 1)}
        r = audit_frozen(self.plan, full, self.s0, lambda skill, ids: dict(zip(ids, scores[skill.sha256])),
                         dict(zip(self.plan.audit_ids, (0, 0, 1, 1))))
        self.assertEqual(r['unique_rescue_ids'], ['a1'])
        self.assertEqual(r['regression_ids'], ['a3'])
        self.assertEqual(r['effect']['net'], -1)
        self.assertEqual(r['excluded_infra'], 1)
        self.assertEqual(compare({'g': 1}, {'g': None})['regression'], 0)
        with self.assertRaises(ValueError):
            compare({'g': 1}, {})

    def test_paired_statistics(self):
        base = {str(i): 0 for i in range(8)}
        candidate = {str(i): 1 for i in range(8)}
        same = paired_inference(base, base, draws=100)
        improved = paired_inference(base, candidate, draws=100)
        self.assertEqual((same['mcnemar_p'], same['bootstrap_ci95']), (1., (0., 0.)))
        self.assertEqual((improved['mcnemar_p'], improved['bootstrap_ci95']), (2 / 256, (1., 1.)))
        with self.assertRaises(ValueError):
            paired_inference({'x': 1}, {'x': None}, draws=100)

    def test_missing_and_leaked_split_ids(self):
        with self.assertRaises(ValueError):
            replace(self.plan, audit_ids=('t1',))
        with self.assertRaises(ValueError):
            replace(self.plan, gate_ids=('a1',))
        with self.assertRaises(ValueError):
            replace(self.plan, g=5)
        with self.assertRaises(ValueError):
            replace(self.plan, train_by_round=(('t1', 't1'), ('t3', 't4')))

    def test_gate_keeps_operational_infra_separate_and_rejects_leaked_evidence(self):
        def generate(parent, qid, rnd, slot):
            return f'{rnd}/{qid}/{slot}'

        def composer(arm, parent, _rollouts, _rnd):
            return Skill((*parent.clauses, Clause('x', 'x'))), (), ()

        trace = run_mock(self.plan, 'A0', self.s0, generate, composer,
                         lambda *_: {'g1': 1, 'g2': 0, 'g3': None}, self.ref)[0]
        self.assertEqual((trace.metrics['net'], trace.metrics['operational_net'], trace.metrics['regression']), (1, 0, 0))
        self.assertFalse(trace.accepted)
        with self.assertRaises(ValueError):
            run_mock(self.plan, 'A0', self.s0, generate,
                     lambda *args: (self.s0, (self.evidence(qid='a1'),), ()), lambda *_: self.ref, self.ref)


if __name__ == '__main__':
    unittest.main()

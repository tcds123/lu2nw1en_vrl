from dataclasses import replace
import unittest

from stage5_knowledge_mock import Clause, Decision, Patch, Skill, apply_patches, digest
from stage5_interaction_mock import conflict_signals, interaction_skills, score_interaction


class TestInteraction(unittest.TestCase):
    def setUp(self):
        self.base = Skill((Clause('contract', 'Contract\n'), Clause('orig', 'Original\n')))
        self.kept = {key: Decision(key, 'retained', 'anchored', key) for key in ('a', 'b')}
        self.a = Patch('add', (), (), (Clause('A', 'Check bounds\n'),), ('a',), 'tested')
        self.b = Patch('add', (), (), (Clause('B', 'Check ordering\n'),), ('b',), 'tested')
        self.full = apply_patches(self.base, self.base.sha256, (self.a, self.b), self.kept, frozenset({'contract'}))

    def test_four_frozen_cells(self):
        cells = interaction_skills(self.base, self.full, self.a, self.b, self.kept, frozenset({'contract'}))
        self.assertEqual(cells['11'].sha256, self.full.sha256)
        self.assertEqual(cells['01'].render(), self.base.render() + 'Check ordering\n')
        self.assertEqual(cells['10'].render(), self.base.render() + 'Check bounds\n')
        with self.assertRaises(ValueError):
            interaction_skills(self.base, self.base, self.a, self.b, self.kept, frozenset())

    def test_dependency_and_conflict(self):
        dep = Patch('modify', ('A',), (digest('Check bounds\n'),), (Clause('A', 'Use bounds\n'),), ('b',), 'tested')
        with self.assertRaises(ValueError):
            interaction_skills(self.base, self.full, self.a, dep, self.kept, frozenset())
        signals = conflict_signals(self.a, dep, trigger_overlap=True, scope_overlap=True, incompatible_rules=True)
        self.assertEqual(signals, {'shared_clause_ids': ['A'], 'touched_anchor': False, 'semantic_conflict_review': True})
        self.assertTrue(conflict_signals(self.a, replace(self.b, after_id='A'), trigger_overlap=None,
                                         scope_overlap=True, incompatible_rules=True)['touched_anchor'])
        self.assertIsNone(conflict_signals(self.a, self.b, trigger_overlap=None, scope_overlap=True,
                                           incompatible_rules=True)['semantic_conflict_review'])

    def test_synergy_antagonism_and_common_infra(self):
        q = ('synergy', 'harm', 'infra', 'neutral')
        s0 = dict(zip(q, (0, 1, 1, 0)))
        cells = {k: dict(zip(q, v)) for k, v in {'00': (0,1,1,0), '10': (0,1,1,0),
                                                  '01': (0,1,None,0), '11': (1,0,1,0)}.items()}
        a = score_interaction(cells, s0, draws=250)
        self.assertEqual((a['n'], a['excluded'], a['interaction']), (3, 1, 0.))
        self.assertEqual(a['only_both_rescue_ids'], ['synergy'])
        self.assertEqual(a['both_regress_ids'], ['harm'])
        self.assertEqual(a['interaction_by_qid'], {'harm': -1, 'neutral': 0, 'synergy': 1})
        self.assertEqual(a['infra_by_cell']['01'], 1)
        self.assertEqual(a['contrasts']['11-01']['regression'], 1)
        self.assertEqual(a, score_interaction(cells, s0, draws=250))


if __name__ == '__main__':
    unittest.main()

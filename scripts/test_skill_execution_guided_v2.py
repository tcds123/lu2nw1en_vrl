"""Offline acceptance for the Execution-Guided v2 study; no model calls."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import skill_execution_guided_v2 as E


class StudyTests(unittest.TestCase):
    def test_blind_drops_labels_and_is_invariant_to_outcome_order(self):
        def row(q,a,b):
            return {'id':q,'interface':'stdin','statement':'task '+q,
                    'parent':{'code':a,'hard':0,'finish_reason':'length'},
                    'draft':{'code':b,'hard':1,'finish_reason':'stop'}}
        original=E.blind_programs({'rescued':[row('A','a','b')],'stable_success':[row('B','c','d')]},'seed')
        swapped=E.blind_programs({'regressed':[row('B','d','c')],'other':[row('A','b','a')]},'seed')
        self.assertEqual(original,swapped)
        self.assertTrue(all(set(r)=={'id','interface','statement','programs'} for r in original))

    def test_shared_question_uncertainty_cancels_opposite_draft_effects(self):
        matrix={'base':[[0,0],[1,1]],'one':[[1,1],[1,1]],'two':[[0,0],[0,0]]}
        # Make one draft's delta exactly cancel another on each shared qid.
        matrix.update(base2=[[1,1],[0,0]],one=[[1,1],[1,1]],two=[[0,0],[0,0]])
        r=E.aggregate(matrix,{'one':('one','base'),'two':('two','base2')})
        self.assertEqual(r['ci95_pp'],[0.0,0.0]);self.assertEqual(r['positive_drafts'],1);self.assertEqual(r['negative_drafts'],1)

    def test_same_receipt_reused_with_no_new_transport(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);gate=E.V.Slots(1)
            def send(_,req):return {'model':'glm-5.2','content':'fixed','finish_reason':'stop','usage':{}}
            source=E.V.Ledger(root/'source','glm',gate,transport=send,max_calls=1,max_reserve=42000)
            r=source.solver('multi/rep0/hash','11','skill','problem')
            def reject(*args):self.fail('cached receipt sent again')
            new=E.V.Ledger(root/'new','glm',gate,transport=reject,max_calls=1,max_reserve=42000,source=source.file,reuse=True)
            self.assertEqual(new.solver('multi/rep0/hash','11','skill','problem'),r)

    def test_false_gate_never_enters_live_evolution(self):
        with tempfile.TemporaryDirectory() as td, patch.object(E,'ROOT',Path(td)), patch.object(E,'gate_decision',return_value={'eligible':False}):
            E.evolve(None,{},None,None,None)
            self.assertFalse(E.S.load(E.ROOT/'evolution/entry.json')['eligible'])

    def test_here_frozen_panel_counts_and_disjointness(self):
        f=E.ROOT/'protocol_final.json'
        if not f.is_file():self.skipTest('local Train preflight not yet frozen')
        m=E.S.load(f)
        q=[v['id'] for p in m['panels'].values() for v in p]
        text=[v['statement_sha256'] for p in m['panels'].values() for v in p]
        self.assertEqual(len(q),len(set(q))); self.assertEqual(len(text),len(set(text)))
        self.assertLessEqual(len(m['panels']['P0']),96)
        self.assertEqual(m['fixed']['repeats'],2)


if __name__=='__main__':
    unittest.main()

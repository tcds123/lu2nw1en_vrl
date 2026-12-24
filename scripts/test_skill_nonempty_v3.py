"""Offline tests: larger real-shaped editor inputs, budget and request binding."""
from pathlib import Path
import sqlite3
import tempfile
import unittest

import skill_nonempty_v3 as V
import skill_exec_revision_v1 as M


class V3Test(unittest.TestCase):
    def test_editor_larger_than_old_limit_and_context_accounting(self):
        messages = [{'role':'user','content':'训练批次：' + '完整案例与代码\n'*5200}]
        req = V.build('glm','editor',messages)
        size = V.request_size(req)
        self.assertGreater(size['encoded_bytes'],40_000)
        self.assertLess(size['reserve_proxy'],V.CONTEXT['glm'])
        self.assertEqual(size['reserve_proxy']-size['encoded_bytes'],5096)
        self.assertNotEqual(size['encoded_bytes'],size['http_body_bytes'])
        sent = []
        def send(k,r):
            sent.append((k,r))
            return {'model':'glm-5.2','content':'# Updated\n','finish_reason':'stop','usage':{'prompt_tokens':18}}
        with tempfile.TemporaryDirectory() as temp:
            j = V.Ledger(Path(temp),'glm',V.Slots(1),transport=send,max_calls=1,max_reserve=size['reserve_proxy'])
            for _ in range(2):
                self.assertEqual(j.call('step','editor',messages)['usage']['prompt_tokens'],18)
            self.assertEqual(sent,[('step',req)])
            with self.assertRaisesRegex(V.R.StopRun,'budget rejected'):
                j.call('extra','editor',messages)
            self.assertTrue((Path(temp)/'local_rejection.json').is_file())
            self.assertEqual(j.stats()['calls'],1)

    def test_ambiguous_reservation_not_resent(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            j = V.Ledger(folder,'glm',V.Slots(1))
            with sqlite3.connect(j.file) as db:
                db.execute("insert into calls values ('slot','{}',null,'reserved',1)")
            with self.assertRaisesRegex(V.R.StopRun,'not resent'):
                V.Ledger(folder,'glm',V.Slots(1))

    def test_full_feedback_cases_preserved_within_bound(self):
        big = {'id':'big','code':'x'*63_000}
        good = {'id':'good','code':'y'*4_000}
        bad = {'id':'bad','code':'z'*4_000}
        example = M.select_examples({'rescue':[big,good],'regression':[bad]})
        self.assertEqual(example,{'rescue':[good],'regression':[bad]})


if __name__ == '__main__':
    unittest.main()

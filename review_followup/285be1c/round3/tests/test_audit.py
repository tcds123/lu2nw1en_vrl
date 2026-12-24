import json
from pathlib import Path
import sys
import unittest

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'scripts'))
from analyze import pair
from replay import finish, parse_last, parse_legacy, strict_record


class AuditTests(unittest.TestCase):
    def test_no_last_case_override(self):
        self.assertEqual(finish(['mismatch','pass','pass'],3)['hard'],0)
        self.assertEqual(finish(['pass','pass'],3)['hard'],0)
        self.assertEqual(finish(['pass','pass','pass'],3)['hard'],1)
        self.assertEqual(finish([],0)['hard'],0)

    def test_one_process_parsers(self):
        text='debug\n{"ok": true}\n'
        self.assertIsNone(parse_legacy(text))
        self.assertIs(parse_last(text),True)
        self.assertEqual(strict_record('',7),'missing_result')
        self.assertEqual(strict_record('ROUND3_DRIVER_RESULT {"ok": true, "case": 8}',7),'invalid_result')

    def test_pairwise_metrics(self):
        r=pair({'1','2'},{'2','3'},{'2','4'},{'1','2','3','4'})
        self.assertEqual((r['both_correct'],r['both_wrong'],r['a_only'],r['b_only']),(1,1,1,1))
        self.assertEqual((r['oracle_union'],r['extra_over_best']),(3,1))
        self.assertEqual(r['regress_overlap_vs_s0']['jaccard'],1)

    def test_saved_fixtures_equal_expected(self):
        blob=json.loads((BASE/'judging/fixture_results.json').read_text())
        self.assertEqual(blob['n'],23)
        self.assertTrue(all(r['actual']==r['expected'] for r in blob['fixtures']))
        self.assertTrue(all(r['contract']['n_expected']==r['contract']['n_dispatched'] or r['contract']['short_circuit'] for r in blob['fixtures']))


if __name__=='__main__': unittest.main()

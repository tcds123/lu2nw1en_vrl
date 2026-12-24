"""Reuse Round 3 cases at the new adapter boundary, with no Val/Test or network."""
import json
import subprocess
import sys
import unittest
from unittest.mock import patch

import skill_appsplus_contract as C

sys.path.insert(0,str(C.P.R3/'scripts'))
from fixtures import make


class FullContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.e=C.engine()

    def item(self,raw,spec=None):
        return C.bind({'id':'1','question':'Return the argument.','test_code':raw},spec)

    def grade(self,code,raw,spec=None):
        return C.grade(self.e,self.item(raw,spec),{'content':f'```python\n{code}\n```','finish_reason':'stop'})

    def test_round3_function_patterns_on_both_interfaces(self):
        for route in C.ROUTES[1:]:
            spec={'entry_kind':route,'entry_name':'echo','params':['x']}
            for pattern in ('P','PF','FP','FFF','PFP','PPP','EP','PE','DPP','PMP','PPM','B'):
                code,raw=make(pattern)
                if route=='class_method':
                    code='class Solution:\n'+'\n'.join('    '+x for x in code.replace('echo(x)','echo(self, x)').splitlines())
                with self.subTest(route=route,pattern=pattern):
                    r=self.grade(code,raw,spec)
                    self.assertEqual(r['n_dispatched'],len(pattern))
                    self.assertEqual(r['hard'],int(set(pattern)<=set('PD')))
                    self.assertEqual(r['soft'],sum(x in 'PD' for x in pattern)/len(pattern))

    def test_stdin_no_case_truncation_sorting_or_repair(self):
        raw=json.dumps({'stdin':[f'{i}\n' for i in range(12)], 'stdout':[str(i) for i in range(12)]})
        r=self.grade('x=int(input()); print(x if x!=11 else -1)',raw)
        self.assertEqual((r['n_expected'],r['n_dispatched'],r['hard']), (12,12,0))
        self.assertEqual(r['case_status'],['pass']*11+['mismatch'])
        r=self.grade('def solve(): print(input())',raw)
        self.assertEqual(r['case_status'],['mismatch']*12)

    def test_function_missing_import_not_repaired(self):
        _,raw=make('PP'); sp={'entry_kind':'top_function','entry_name':'echo','params':['x']}
        r=self.grade('def echo(x: List[int]): return x',raw,sp)
        self.assertEqual(r['case_status'],['runtime:NameError']*2)

    def test_invalid_no_min_pair_truncation(self):
        for raw in ('{}','null','{"stdin":[],"stdout":[]}',make('PP',missing_pair=True)[1]):
            with self.assertRaises(C.InvalidContract):self.item(raw)

    def test_timeout_is_scored_and_does_not_skip_next_case(self):
        raw=json.dumps({'stdin':['1','2'],'stdout':['1','2']})
        run=self.e.jail.run
        def first(*a,**kw):
            if kw['stdin']=='1': raise subprocess.TimeoutExpired('fixture',1)
            return run(*a,**kw)
        with patch.object(self.e.jail,'run',side_effect=first):
            r=self.grade('print(input())',raw)
        self.assertEqual((r['case_status'],r['hard'],r['soft']),(['timeout','pass'],0,.5))

    def test_transport_empty_and_jail_failure_are_not_conflated(self):
        _,raw=make('PP'); it=self.item(raw)
        model=C.grade(self.e,it,{'content':'','finish_reason':'stop'})
        self.assertEqual((model['hard'],model['case_status']),(0,['empty_code']*2))
        with self.assertRaisesRegex(C.P.R.StopRun,'infra_transport'):
            C.grade_native(self.e,it,{'infra':'429'})
        with patch.object(self.e.jail,'run',side_effect=OSError):
            with self.assertRaisesRegex(C.P.R.StopRun,'infra_jail'):
                C.grade_native(self.e,it,{'content':'print(1)','finish_reason':'stop'})

    def test_fixed_prompt_prioritizes_interface(self):
        _,raw=make('P'); it=self.item(raw,{'entry_kind':'class_method','entry_name':'echo','params':['x']})
        s,u=C.messages(it,'Always read stdin.')
        self.assertIn('overrides any generic skill advice',s)
        self.assertIn('Solution().echo(x)',u)
        self.assertNotIn('## Skill',C.messages(it,'')[0])


if __name__=='__main__':unittest.main()

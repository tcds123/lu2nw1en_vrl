from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import skill_local_pilot as P


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.applier=staticmethod(P.load_module('native_patch_for_tests',P.SK).apply_patch_with_report)
        cls.raw,cls.hashes,cls.panel,cls.val,cls.spec,cls.groups=P.frozen()

    def test_frozen_panels_and_calls(self):
        flat=sum(self.panel.values(),[])
        self.assertEqual(len(set(flat)),40)
        self.assertFalse({'4870','6775'}&set(flat))
        self.assertEqual(P.max_calls(self.panel),193)
        self.assertEqual([sum(q in self.spec for q in self.panel[k]) for k in self.panel],[4,4,6])

    def test_contract_prompt_matches_evidence(self):
        self.assertIn('Solution().uniquePaths(m, n)',P.contract_text(self.spec['2009']))
        self.assertIn('no stdin',P.contract_text(self.spec['2009']))
        self.assertIn('print',P.contract_text(None))

    def test_pairwise_round3_fixed_answers(self):
        steps={s:{} for s in (2,3,8)}
        for line in self.raw['ledger'].splitlines():
            r=json.loads(line)
            if r['model']=='pro' and r['step'] in steps:
                steps[r['step']][str(r['id'])]=r['contract']['hard']
        a=P.paired(steps[2],steps[3],limit=7); b=P.paired(steps[2],steps[8],limit=7)
        self.assertEqual((a['parent_pass'],a['child_pass'],a['rescue'],a['regress']),(58,62,11,7))
        self.assertEqual((b['parent_pass'],b['child_pass'],b['rescue'],b['regress']),(58,59,6,5))
        self.assertFalse({q for q,d in a['per_q_delta'].items() if d==[-1]}&{q for q,d in b['per_q_delta'].items() if d==[-1]})
        self.assertFalse(P.paired(steps[2],steps[3],limit=6)['accept'])

    def test_selection_rejects_infra_ties_and_missing_rows(self):
        self.assertFalse(P.paired({'x':0,'y':1},{'x':1,'y':None},limit=1)['accept'])
        self.assertFalse(P.paired({'x':0,'y':1},{'x':1,'y':0},limit=1)['accept'])
        with self.assertRaises(ValueError): P.paired({'x':0},{},limit=1)

    def test_lapse_target_no_redundant_append_and_abstain(self):
        base='Rule A.\nKeep this.\n'
        obj={'diagnosis':'lapse','existing_rule':'Rule A.', 'failure_ids':['1'],'preserve_ids':['2'],
             'patch':{'edits':[{'op':'replace','target':'Rule A.','content':'Rule A clarified.'}]}}
        f=lambda x:P.apply_candidate(base,x,self.applier,approach='contrast',failure_ids={'1'},success_ids={'2'})
        self.assertEqual(f(obj),('Rule A clarified.\nKeep this.\n','edited'))
        obj['patch']['edits'][0]['op']='append'
        self.assertEqual(f(obj)[1],'inconsistent_coverage')
        obj['patch']['edits']=[]
        self.assertEqual(f(obj)[1],'abstain')

    def test_neighbor_selection_ignores_infra(self):
        rows=[{'id':str(i),'group':g,'signal':s,'hard':h,'question':'abc dynamic grid for ' + str(i)}
              for i,(g,s,h) in enumerate([('other','infra',None),('function','entry',0),('function','entry',0),('other','pass',1),('function','pass',1)])]
        fail,wins=P.neighborhood(rows)
        self.assertEqual(([r['id'] for r in fail],[r['id'] for r in wins]),(['1','2'],['4']))
        self.assertEqual(P.neighborhood(rows[:-1]),([],[]))

    def test_match_prioritizes_behavior_then_io_then_route(self):
        def row(q, hard, question, code='', route='other'):
            return dict(id=str(q),group=route,hard=hard,signal='pass' if hard else 'runtime:ValueError',
                        question=question,code=code)
        rows=[row(1,0,'matrix integer'),row(2,0,'integer matrix'),row(3,1,'words'),
              row(4,1,'output integer matrix'),row(5,1,'words','v=int(data)'),
              row(6,1,'matrix integer','v=int(data)','function')]
        _,wins=P.neighborhood(rows,self.raw['s0'].decode())
        self.assertEqual([(x['id'],x['match']['level']) for x in wins],[('5',1),('4',2),('3',3)])
        self.assertIn('Decide input types',wins[0]['match']['related_s0_rule'])
        for r in rows[:2]: r['signal']='mismatch'
        self.assertEqual([x['match']['level'] for x in P.neighborhood(rows)[1]],[2,3,3])

    def test_research_review_cannot_reverse_frozen_decision(self):
        # Two edits: screen promotes only contrast; research review favors only failure-only.
        class Artifacts:
            data={}
            def artifact(self,key,value): self.data[key]=value
        journal=Artifacts()
        def invoke(key,sys,user,skill,editor):
            payload=json.loads(user)
            if key.startswith('editor/skillopt'): proposal={'patch':{'edits':[]}}
            else:
                positive=bool(payload['successes'])
                proposal={'diagnosis':'gap','existing_rule':'','failure_ids':['1'],
                          'preserve_ids':['3'] if positive else [],'patch':{'edits':[
                              {'op':'append','content':'Contrast rule.' if positive else 'Failure rule.'}]}}
            return {'content':json.dumps(proposal),'finish_reason':'stop'}
        called=[]
        def solve(stage,rep,q,skill):
            if stage=='review': self.assertEqual(journal.data['screen_decisions']['selected'],['contrast'])
            called.append((stage,rep,q,skill))
            hard=int(('Contrast rule.' if stage=='screen' else 'Failure rule.') in skill)
            return {'hard':hard,'group':'other','signal':'pass' if hard else 'mismatch'}
        base='Original rule.'
        evidence=lambda q,h:dict(id=q,group='other',signal='pass' if h else 'mismatch',hard=h,
                                  cases=['pass' if h else 'mismatch'],question='problem',answer='',match={'level':3})
        result=P._compare(journal,{'ids':{'screen':['4'],'review':['5']},'review_repeats':2,
                                  'screen_regress_cap':2,'review_regress_cap':4},invoke,solve,base,self.raw,
                          self.applier,[evidence('1',0),evidence('2',0)],[evidence('3',1)])
        self.assertEqual(result['policy_admitted'],['contrast'])
        self.assertEqual(result['screen_rejected_review_passed'],['failure_only'])
        self.assertEqual(result['screen_passed_review_rejected'],['contrast'])
        self.assertFalse(result['screen_review_rank']['consistent'])
        self.assertTrue(result['contrast_vs_failure_only']['skill_differs'])
        paired=result['contrast_vs_failure_only']['review_paired']
        self.assertEqual((paired['net'],paired['target_rescue_delta']),(-2,-2))
        self.assertEqual(len([x for x in called if x[0]=='review']),6)
        self.assertFalse(journal.data['editor_input/failure_only']['payload']['successes'])
        self.assertIn('+Contrast rule.',result['edits']['contrast']['diff'])

    def test_cost_guard_does_not_credit_cache_or_missing_usage(self):
        billing={'cap':'0.01','max_input_rate':'2','max_output_rate':'10'}
        payload={'body':{'max_tokens':100}}
        usage={'prompt_tokens':400,'completion_tokens':5,'prompt_tokens_details':{'cached_tokens':300}}
        receipt={'usage':usage}
        self.assertEqual(P.conservative_cost([('x',payload,300)],billing),Decimal('0.0014'))
        self.assertEqual(P.conservative_cost([('x',payload,300)],billing,{'x':receipt}),Decimal('0.0018'))
        self.assertEqual(P.usage_summary([receipt],billing)['provider_cache_tokens_reported'],300)
        self.assertIsNone(P.usage_summary([receipt,{'usage':None}],billing)['uncached_cost_at_approved_rates_cny'])
        with TemporaryDirectory() as d:
            j=P.R.Journal(Path(d)/'test.sqlite',{'framing_reserve':1},lambda *_:None)
            try:
                P.billing_guard(j,'x',payload,billing)
                with self.assertRaises(P.R.StopRun):
                    P.billing_guard(j,'x',payload,{**billing,'cap':'0.0001'})
                self.assertEqual(j.spent,0)
            finally:
                j.db.close()

    def test_json_and_candidate_arity(self):
        self.assertEqual(P.parse_editor('```json\n{"a":1}\n```'),{'a':1})
        self.assertIsNone(P.parse_editor('[]'))
        base='abc\nabc\n'
        arg={'patch':{'edits':[{'op':'replace','target':'abc','content':'xyz'}]}}
        self.assertEqual(P.apply_candidate(base,arg,self.applier,approach='skillopt')[1],'ambiguous_or_missing_target')

    def test_receipt_classification_no_judge_for_infra(self):
        self.assertEqual(P.judge(None,{},None,{'content':'','finish_reason':None}), (None,'infra_transport',[]))


if __name__=='__main__': unittest.main()

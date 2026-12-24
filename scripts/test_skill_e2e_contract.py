"""Zero-API assertions for the shared ledger and actual local A/B/C boundaries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import skill_e2e_compare as Q

class Pilot(TestCase):
    def test_receipt_reuse_and_configuration_cap(self):
        with TemporaryDirectory() as d:
            sent=[]
            def mock(key,p):
                sent.append((key,p));return {'model':Q.MODEL,'finish_reason':'stop','content':'pass','usage':{'total_tokens':3}}
            j=Q.Ledger(Path(d),mock,budget=1)
            self.assertEqual(j.solver('a','1','system','user'),j.solver('a','1','system','user'))
            self.assertEqual(len(sent),1)
            self.assertEqual(sent[0][1]['body']['chat_template_kwargs'],{'enable_thinking':False})
            with self.assertRaisesRegex(Q.R.StopRun,'request drift'):j.solver('a','1','system','other')
            with self.assertRaisesRegex(Q.R.StopRun,'cap reached'):j.solver('a','2','system','user')
            self.assertEqual(j.stats()['usage']['total_tokens'],3)

    def test_minimal_add_local_rewrite_delete(self):
        for op,anchor,content in [('append_section','','## Parse\nTokens'),('replace_local','Tokens','Lines'),
                                   ('rewrite_section','## Parse\nLines','## Input\nRead constraints'),('delete','## Input\nRead constraints','')]:
            if op=='append_section':t=''
            out,got=Q.minimal_edit(t,json.dumps({'op':op,'anchor':anchor,'content':content,'failure_ids':['1'],'diagnosis':'parser mismatch'}),{'1'})
            self.assertEqual(got,op);self.assertNotEqual(t,out);t=out
        self.assertEqual(t.strip(),'')
        self.assertEqual(Q.minimal_edit('',json.dumps({'op':'append_section','content':'## Bad','failure_ids':['2'],'diagnosis':'x'}),{'1'})[1],'invalid_evidence')

    def test_b_and_c_two_actual_algorithm_rounds_with_mock_models(self):
        class Rollouts:
            def batch(self,items,text,out,key):
                out.mkdir(parents=True,exist_ok=True)
                return [{'id':str(i['id']),'hard':int(bool(text)),'pass_rate':float(bool(text)),'question':i['question'],
                         'task_type':'stdin','case_status':['pass' if text else 'mismatch'],'agent_ok':True,'code':'print(0)'} for i in items]
        class Editor:
            def __init__(self):self.calls=[];self.fatal=type('Clean',(),{'is_set':lambda _:False})()
            def editor(self,key,sy,u):
                self.calls.append(key)
                if sy.startswith('Edit one'):
                    ids=[r['id'] for r in json.loads(u)['failures']]
                    return json.dumps({'op':'append_section','anchor':'','content':'## Parse\nCheck layout.','failure_ids':ids,'diagnosis':'parser mismatch'})
                return '## Parse\nCheck layout '+key
            def stats(self):return {'mock_calls':len(self.calls)}
        def items(q):return [{'id':str(q),'question':'Echo the input','test_code':'{"stdin":["1"],"stdout":["1"]}'}]
        batches=[items(1),items(2)];panel=items(3); confirm=items(4)
        with TemporaryDirectory() as d:
            path=Path(d); rr=Rollouts();j=Editor()
            text,h=Q.minimal(path/'b',batches,panel,confirm,rr,j)
            self.assertEqual(len(h),2);self.assertTrue(h[0]['accepted']);self.assertFalse(h[1]['accepted']);self.assertIn('## Parse',text)
            j=Editor();text,h=Q.original(path/'c',batches,panel,rr,j)
            self.assertEqual(len(h),2);self.assertTrue(h[0]['accepted']);self.assertFalse(h[1]['accepted']);self.assertEqual(len(h[0]['groups'][0]['variants']),2)
            self.assertIn('## Parse',text)

    def test_native_artifact_pipeline_saves_infra_before_abort(self):
        with TemporaryDirectory() as d:
            p=Path(d);e=Q.C.engine();it=Q.C.bind({'id':'1','question':'echo','test_code':'{"stdin":["1","2"],"stdout":["1","2"]}'},None)
            ok=Q.Native.ContractRollouts(e,lambda *a:{'content':'print(input())','finish_reason':'stop'})
            for phase in ('train','selection','development'):
                self.assertEqual(ok.batch([it],'',p/phase,phase)[0]['n_dispatched'],2)
                self.assertTrue((p/phase/'predictions/1/conversation.json').exists())
            no=Q.Native.ContractRollouts(e,lambda *a:{'infra':'bed'})
            with self.assertRaises(Q.R.StopRun):no.batch([it],'',p/'bad','bad')
            self.assertIsNone(Q.S.load(p/'bad/results.json')[0]['hard'])
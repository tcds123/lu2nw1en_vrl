"""Synthetic acceptance of nonempty paths, exact receipts and dispatch; no network."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from unittest import TestCase, main, mock

import skill_nonempty_night as X

Q,A,C=X.Q,X.A,X.C


def roster(offset=0):
    g={};q=offset
    for a,n in X.SIZES.items():
        g[a]=[]
        for i in range(n):
            q+=1
            g[a].append({'id':str(q),'question':f'Synthetic q{q}: echo an integer.','task_type':'stdin',
                         'test_code':'{"stdin":["1","2"],"stdout":["1","2"]}','contract_spec':None})
    return g


class MockModel:
    def __init__(self,s0):self.s0=s0.strip();self.calls=[];self.cut=None;self.first={}
    def __call__(self,key,req):
        role=req['role']; msgs=req['body']['messages']; data='\n'.join(m['content'] for m in msgs)
        self.calls.append(key)
        if self.cut and self.cut(key):raise KeyboardInterrupt('synthetic cut after reservation')
        if role=='solver':
            k=msgs[0]['content']; sy=msgs[0]['content']; self.first.setdefault(key,sy)
            q=int(key.rsplit('/q',1)[-1]);r=0
            if 'selection_baseline' in key or 'selection_eval_baseline' in key or 'selection-s0' in key:ok=False
            elif 'rollout/' in key:ok=(q%2==0)
            elif any(x in key for x in ('selection','confirmation')):
                if 'SkillOpt' in data:r=max([j for j in range(1,5) if f'Native {j}' in data] or [0])
                elif 'Round marker' in data:r=data.count('Round marker')
                elif 'Global round' in data:r=int(data.split('Global round ')[-1].split()[0])
                ok=q%8<r
            else:ok='Variant follows' in data
            out='print(input())' if ok else 'print(0)'
        elif '/analyst' in key or key.startswith('native/'):
            import re
            i=int(re.search(r'step_(\d+)',key)[1]);patch={'reasoning':'synthetic','edits':[{'op':'append','content':f'\n\n## SkillOpt Native {i}\nFollow the explicit interface.\n'}]}
            out=json.dumps({'patch':patch} if '/analyst' in key else patch)
        elif key.endswith('/editor'):
            u=json.loads(msgs[1]['content']); assert self.s0 in u['parent']
            out=json.dumps({'op':'append_section','anchor':'','content':'## Round marker\nRead constraints.', 'failure_ids':[u['failures'][0]['id']],'diagnosis':'synthetic'})
        elif 'global' in key:
            if 'INITIAL SYSTEM PROMPT (S_0)' in data:
                assert self.s0 in data
                out=f'# Global round {key[0]} \nPreserve the task interface and match output.'
            else:out=f'<Experiences>pool for {key[0]}</Experiences>'
        elif 'managing a pool' in data:out='<Experiences>training pool</Experiences>'
        elif 'expert in prompt engineering' in data:out='<Experiences>synthetic source</Experiences>'
        else:
            assert self.s0 in data and 'Hidden cases withheld' in data
            out='# Variant follows\nCheck the explicit interface.'
        return {'model':Q.MODEL,'finish_reason':'stop','content':out,'usage':{'total_tokens':3}}


class FastFixture:
    """Synthetic task results with the actual adapter/journal/optimizer controls."""
    def __init__(self,E,solver):self.solver=solver
    def batch(self,items,text,folder,stage):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);r=[]
        for it in items:
            q=it['id'];sy,us=C.messages(it,text);rr=self.solver(stage,q,sy,us)
            hard=int(rr['content']=='print(input())'); x={'id':q,'question':it['question'],'task_type':'stdin','agent_ok':True,'case_status':['pass' if hard else 'mismatch'],'response':rr['content'],'hard':hard,'soft':float(hard),'pass_rate':float(hard),'code':rr['content'],'predicted_answer':'PASS' if hard else 'FAIL','task_description':it['question'],'n_turns':1}
            p=folder/'predictions'/q;p.mkdir(parents=True,exist_ok=True)
            (p/'target_system_prompt.txt').write_text(sy);(p/'target_user_prompt.txt').write_text(us)
            X.dump(p/'conversation.json',[{'type':'message','turn':1,'content':rr['content']}]); r.append(x)
        X.dump(folder/'results.json',r);return r


class Offline(TestCase):
    def test_noncandidate_request_reserve_and_lock(self):
        with TemporaryDirectory() as t:
            p=Path(t); l=MockModel(X.checked_initial()); gate=threading.BoundedSemaphore(8)
            with X.R.locked(p/'supervisor'):
                with self.assertRaises(BlockingIOError):
                    with X.R.locked(p/'supervisor'):self.fail('duplicate')
            j=X.Ledger(p,l,'optimization',gate)
            j.solver('test','1','a','b');j.solver('test','1','a','b');self.assertEqual(len(l.calls),1)
            with self.assertRaisesRegex(X.R.StopRun,'request drift'):j.solver('test','1','different','b')
            l.cut=lambda k:True
            with self.assertRaises(KeyboardInterrupt):j.solver('interrupted','1','a','b')
            with self.assertRaisesRegex(X.R.StopRun,'ambiguous reservation'):X.Ledger(p,l,'optimization',gate)
            self.assertEqual(len(l.calls),2)
    def test_B_C_full_rounds_and_checkpoints(self):
        for a,expected in [('B',196),('C',160)]:
            with self.subTest(arm=a),TemporaryDirectory() as t,mock.patch.object(X.N,'ContractRollouts',FastFixture):
                p=Path(t); g=roster();s=X.checked_initial();f=MockModel(s);gate=threading.BoundedSemaphore(8)
                out=X.run_arm(None,p,a,g,s,f,gate)
                self.assertEqual(out['budget']['calls'],expected)
                self.assertTrue(next(iter(f.first.values())).endswith(s.strip()))
                self.assertEqual(out['rounds'][0]['parent'],s)
                if a=='B':self.assertTrue(all('confirmation' in r for r in out['rounds']))
                else:self.assertTrue(all(len(r['merge_entries'])==3 and len(r['groups'])==3 for r in out['rounds']))
                (p/a/'finished.json').unlink()  # synthetic crash before the completion marker
                out2=X.run_arm(None,p,a,g,s,f,gate)
                self.assertEqual(out2['text'],out['text']);self.assertEqual(len(f.calls),expected)
    def test_A_real_trainer_and_full_receipt_rebuild(self):
        with TemporaryDirectory() as t,mock.patch.object(X.N,'ContractRollouts',FastFixture):
            p=Path(t); g=roster();s=X.checked_initial();f=MockModel(s);gate=threading.BoundedSemaphore(8)
            X.live_import()
            out=X.run_arm(None,p,'A',g,s,f,gate)
            self.assertEqual(len(out['rounds']),4);self.assertLessEqual(out['budget']['calls'],136)
            self.assertEqual(out['rounds'][0]['parent'],s)
            self.assertTrue(next(iter(f.first.values())).endswith(s.strip()))
            self.assertTrue(any('step_0004' in k for k in f.calls));n=len(f.calls)
            (p/'A'/'finished.json').unlink()
            out2=X.run_arm(None,p,'A',g,s,f,gate)
            self.assertEqual(out2['text'],out['text']);self.assertEqual(n,len(f.calls))
    def test_dispatch_rotates_and_uses_completion_not_scores(self):
        order=[]
        class State:
            def event(self,**k):pass
            def render(self):pass
        def arm(e,p,a,g,s,t,l):
            order.append(p.name+a); x={'text':s};z=p/a;z.mkdir(exist_ok=True);X.S.freeze(z/'finished.json',x);return x
        def ev(e,p,*a):order.append(p.parent.name+'D');return {'elapsed_s':0.1,'complete':True}
        with TemporaryDirectory() as t,mock.patch.object(X,'run_arm',arm),mock.patch.object(X,'evaluate',ev),mock.patch.object(X,'diagnosis',return_value={'status':'skip'}):
            p=Path(t);X.dispatch(None,[roster(0),roster(100),roster(200)],{},None,None,State(),p,clock=lambda:X.T0+10)
            self.assertEqual(order,['G1A','G1B','G1C','G1D','G2B','G2C','G2A','G2D','G3C','G3A','G3B','G3D'])
    def test_same_text_and_repeat_reference(self):
        item=C.bind({'id':'91','question':'Echo.','test_code':'{"stdin":["1"],"stdout":["1"]}'},None)
        def responder(k,r):return {'model':Q.MODEL,'content':'print(input())','finish_reason':'stop'}
        with TemporaryDirectory() as t:
            d=X.evaluate(C.engine(),Path(t),{'D1':[item]},{a:X.checked_initial() for a in ('S0','A','B','C')},responder,threading.BoundedSemaphore(8),'development')
            self.assertEqual(d['budget']['calls'],2);self.assertTrue(d['complete']); self.assertEqual(len(d['rows'][0]['arms']),4)
            self.assertEqual(X.Report.contrasts(d['rows'],X.Report.PAIRS)['combined']['contrasts']['C-S0']['pp'],0)


if __name__=='__main__':main()

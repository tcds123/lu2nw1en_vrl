"""Zero-API controls for overnight pairing, cache identity, and stage selection."""
import ast
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import skill_overnight as O
import skill_overnight_followup as F


class OvernightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env=O.setup()
        cls.arc=O.archived(cls.env)

    def test_archive_covers_factorial_exactly(self):
        self.assertEqual(len(self.arc),640)
        O.run_stage1(self.env,self.arc)
        r=O.report(self.arc)['all']['cells']
        g=r['glm-5.2/new']['transitions']; p=r['deepseek-v4-pro/new']['transitions']
        self.assertEqual((g['initial_harm_restored'],g['new_beyond_both']), (8,6))
        self.assertEqual((p['initial_harm_restored'],p['new_beyond_both']), (3,1))

    def test_native_request_and_contract_compatible_variant(self):
        src=O.H.TEMPLATE.parent.parent/'rollout.py'
        parsed=ast.parse(src.read_text())
        ns={};exec(compile(ast.Module(body=[next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='_build_user')],type_ignores=[]),str(src),'exec'),ns)
        model=O.MODELS[0]; rows=self.env[1]
        q=self.env[0]['panel']['stdin'][0]['qid']
        b=O.body(self.env,model,'legacy','',q,None)
        self.assertEqual(b['messages'][1]['content'],ns['_build_user'](rows[q]))
        d=self.env[0]['panel']['class_method'][0]
        req=O.body(self.env,model,'legacy','',d['qid'],d['spec'])
        self.assertIn('Hidden tests call that interface directly',req['messages'][0]['content'])
        self.assertIn(O.P.contract_text(d['spec']),req['messages'][1]['content'])
        self.assertNotIn('reads from stdin', req['messages'][1]['content'].split('## Instruction\n')[1])
        for key in ('chat_template_kwargs','stream','temperature','max_tokens'):
            self.assertEqual(b[key],req[key])

    def test_pairwise_and_interaction(self):
        # q2 is missing a replicate in ONLY one legacy cell; do not drop it from new contrasts.
        values={('q1','new','s0'):[0,0],('q1','new','step15'):[1,1],
                ('q1','legacy','s0'):[0,0],('q1','legacy','step15'):[0,0],
                ('q2','new','s0'):[1,1],('q2','new','step15'):[1,1],
                ('q2','legacy','s0'):[1,1],('q2','legacy','step15'):[None,1]}
        rows=[dict(model=O.MODELS[0],qid=q,route='stdin',wrapper=w,arm=a,rep=k,hard=h,
                   signal='synthetic',code_chars=0,code_lines=0) for (q,w,a),v in values.items() for k,h in enumerate(v)]
        out=O.report(rows)['all']; m=O.MODELS[0]
        self.assertEqual(out['cells'][f'{m}/new']['paired']['step15-s0']['delta_pp'],50)
        self.assertEqual(out['contrasts'][f'legacy-minus-new/{m}/step15-s0']['pp'],-100)
        self.assertEqual(out['contrasts'][f'legacy-minus-new/{m}/step15-s0']['n'],1)

    def test_rule_controls_match_rendered_character_count(self):
        with tempfile.TemporaryDirectory() as d, patch.object(F,'OUT',Path(d)):
            info=F.freeze_rules(self.env,self.arc); t=info['texts']
            self.assertEqual(t['bulk_add']['chars'],t['bulk_placebo']['chars'])
            self.assertEqual(t['step15_mute']['chars'],info['parents']['step15']['chars'])
            self.assertLess(t['step15_delete']['chars'],info['parents']['step15']['chars'])
            self.assertNotIn(F.STEP_BULK,t['step15_delete']['text'])
            self.assertGreaterEqual(info['archive_evidence'][O.MODELS[1]]['counts']['step15']['bulk'],40)

    def test_execution_checkpoints_and_reuses_receipts(self):
        import time
        from collections import Counter
        env=self.env
        e=env[0]['panel']['stdin'][0] | {'route':'stdin'}
        model=O.MODELS[0]
        route=O.H.ROUTES[model]
        calls=Counter()
        def mock_transport(*_args,**_kwargs):
            def send(key,req):
                self.assertEqual(req['route'],route)
                self.assertEqual(set(req),{'body','route','role','skill_sha256'})
                calls[key]+=1
                return {'model':model,'content':'```python\nprint(1)\n```','finish_reason':'stop','usage':{'total_tokens':10}}
            return send
        providers={'providers':{model:{'model':model,'base_url':route,'api_key':'mock'}}}
        with tempfile.TemporaryDirectory() as d:
            cwd=Path(d); cred=cwd/'cred';cred.write_text('{}')
            plan=O.jobs([e],models=(model,),wrappers=('legacy',),arms=('s0',))
            with patch.object(O.L,'CRED_FILE',cred),patch.object(O.H.yaml,'safe_load',return_value=providers), \
                    patch.object(O.L,'make_transport',side_effect=mock_transport),patch.object(O.P,'judge',return_value=(1,'pass',['pass'])):
                end=int(time.time())+100
                rv, stats=O.execute(env,cwd/'s',plan,env[5],end)
                rv2, stats2=O.execute(env,cwd/'s',plan,env[5],end)
                self.assertEqual(rv,rv2)
                self.assertEqual(stats['attempts'],stats2['attempts'])
                self.assertEqual(stats2['attempts']['receipt'],2)
                self.assertEqual(sum(calls.values()),2)

    def test_no_signal_abstains_and_wrapper_branch_deterministic(self):
        self.assertEqual(F.choose({'all':{'contrasts':{}}},None)['why'],'insufficient_discriminating_evidence')
        m=O.MODELS[0]
        c={f'legacy-minus-new/{m}/step15-s0':{'n':64,'ci95_pp':[1,20],'pp':10}}
        picked=F.choose({'all':{'contrasts':c}},None)
        self.assertEqual((picked['why'],picked['target']),('wrapper_interaction',m))


if __name__=='__main__':
    unittest.main()

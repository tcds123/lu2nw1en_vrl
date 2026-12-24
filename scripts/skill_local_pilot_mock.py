"""Local-only scripted transport. Reference code is used only to test the evaluator wiring."""
import json


def mock_transport(manifest):
    from skill_local_pilot import frozen
    _,_,_,val,spec,_=frozen()
    ids=manifest['ids']; fn=[q for q in ids['diagnosis'] if q in spec]
    fail_ids=set(fn[:2]); pass_ids=set(fn[2:]); seen=[]
    def send(key,payload):
        seen.append(key)
        if key.startswith('editor/'):
            patch={'edits':[{'op':'append','content':'## Mock-only note\nExercise the '+key.split('/')[-1]+' path.'}]}
            reply={'patch':patch}
            if key.endswith('/merge'):
                reply=patch
            elif key in ('editor/contrast','editor/failure_only'):
                provided=json.loads(payload['body']['messages'][1]['content'])
                # The mock has no reason to inspect reference solutions in editor calls.
                reply.update(diagnosis='gap',existing_rule='',failure_ids=[r['id'] for r in provided['failures']],
                             preserve_ids=[r['id'] for r in provided['successes']][:1])
            text=json.dumps(reply)
        else:
            _,_,stage,rep,q=key.split('/'); system=payload['body']['messages'][0]['content']
            if stage=='diagnosis':
                code=val[q]['raw_solution'] if q in pass_ids else ('pass' if q in fail_ids else 'print("MOCK")')
                # Ordinary outputs use different error families so the same-route function witnesses are exercised.
                if q not in spec:
                    code=('print("MOCK")' if int(q)%2 else 'raise ValueError()')
            else:
                code=val[q]['raw_solution'] if q in spec else 'print("MOCK")'
                if q in spec:
                    ff=[k for k in ids[stage] if k in spec]
                    if q==ff[0] and 'Exercise the contrast path.' not in system:
                        code='pass'
                    if q==ff[1] and '## Mock-only note' not in system:
                        code='pass'
            text='```python\n'+code+'\n```'
        return {'model':manifest['model'],'content':text,'finish_reason':'stop','usage':None,'_latency_s':0}
    send.seen=seen
    return send

#!/usr/bin/env python3
"""Exercise actual native trainer/bridge for two rounds, with no network transport."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import skillopt_native_full_contract as A


def main():
    C=A.C
    E=C.engine()
    raw=json.dumps({'stdin':['1','2'],'stdout':['1','2']})
    def it(q):return C.bind({'id':str(q),'question':'Echo the integer.','test_code':raw},None)
    batches=[[it(1),it(2)],[it(3),it(4)]]; select=[it(5),it(6)]
    calls=[]
    def solver(stage,q,system,user):
        calls.append((stage,q))
        good='## Skill' in system and (q!='3' or 'whole line' in system)
        return {'model':'glm-5.2','content':('```python\nprint(input())\n```' if good else '```python\nprint(0)\n```'),'finish_reason':'stop'}
    def edit(stage,messages,cap):
        calls.append((stage,'optimizer'))
        content='\n\n## Input discipline\nRead the whole line and keep the contract.\n' if 'step_0002' in stage else '\n\n## Contract\nCheck the declared output.\n'
        patch={'reasoning':'synthetic test','edits':[{'op':'append','content':content}]}
        if '/analyst' in stage:return json.dumps({'patch':patch}),{}
        return json.dumps(patch),{}
    with TemporaryDirectory(prefix='skillopt_native_smoke_') as tmp:
        path=Path(tmp);empty=path/'empty.md';empty.touch()
        result,_=A.run(path/'trainer',batches,select,empty,A.ContractRollouts(E,solver),edit)
        root=path/'trainer'; hist=json.loads((root/'history.json').read_text())
        assert len(hist)==2,hist
        assert (root/'steps/step_0001/candidate_skill.md').exists() and (root/'steps/step_0002/candidate_skill.md').exists(),hist
        assert '## Contract' in result,(result,hist)
        assert any('selection_eval' in x for x,y in calls)
        assert any('/analyst' in x for x,y in calls)
        print('Native mock smoke: two real trainer rounds, both candidates, optimizer calls, selection and best skill checked.')

if __name__=='__main__':main()

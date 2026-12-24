#!/usr/bin/env python3
"""Ten rounds of same-model skill evolution, conditional on a promising pilot."""
import argparse
from pathlib import Path

import skill_exec_revision_v1 as M

V,Q,R,S = M.V,M.Q,M.R,M.S
OUT = V.ROOT/'multiround'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    args = p.parse_args()
    M.arm_folder(OUT)
    with R.locked(OUT/'lock'):
        E, groups, _ = V.Resume.bind_protocol()
        g3 = groups[2]
        training = {f'train{k}':g3[f'train{k}'] for k in range(1,5)}
        selection = {'G3Selection':g3['selection'], 'G3Confirm':g3['confirm']}
        check = {'G3H':g3['H']}
        blocks = {**training,**selection,**check}
        if len({Q.norm(x['question']) for v in blocks.values() for x in v}) != sum(map(len,blocks.values())):
            raise R.StopRun('multiround block overlap')
        manifest = {'version':1,'rounds':10,'S0':Q.HASH,'protocol':V.Resume.MANIFEST,
                    'code_sha256':Q.pin(Path(__file__)), 'revision_sha256':Q.pin(Path(M.__file__)),
                    'entry':'E2 vs S0 positive net in both repeat slots, and positive E2 minus E0; for A also positive E2 minus E1',
                    'selection':'paired same current parent; net positive only; no final check scores seen before freeze',
                    'final_repeats':2,'workers':8,'thinking':False,
                    'panels':{k:[Q.identity(x) for x in v] for k,v in blocks.items()}}
        S.freeze(OUT/'manifest.json',manifest)
        if not args.execute or (OUT/'finished.json').exists():
            print(OUT/'manifest.json',flush=True)
            return
        pilot = S.load(M.OUT/'result.json')
        gate_ok = (all(n>0 for n in pilot['vs_s0']['E2']['net_by_rep']) and pilot['E2_minus_E0']['net']>0
                   and (pilot['direction']=='B' or pilot['E2_minus_E1']['net']>0))
        S.freeze(OUT/'entry.json',{'eligible':gate_ok,'pilot_sha256':Q.pin(M.OUT/'result.json')})
        if not gate_ok:
            print('Pilot did not meet multiround entry criteria; Train check panel not used',flush=True)
            return
        gate = V.Slots(8)
        sent = V.live_transport('glm',gate)
        initial = parent = Q.checked_initial()
        accepted = []
        for i in range(1,11):
            work = M.arm_folder(OUT/f'round{i:02d}')
            record = work/'record.json'
            if record.exists():
                data = S.load(record)
                if data['parent']!=parent:
                    raise R.StopRun('evolution parent drift')
            else:
                # For A the draft is produced by an autonomous same-model rewrite;
                # its paired behavior on a different train batch drives revision.
                a = f'train{(i-1)%4+1}'
                b = f'train{i%4+1}'
                learn = M.direct_failures(E,work/'learn',training[a],parent,gate,sent)
                draft = M.revise(work/'draft',gate,sent,{'S0':parent},learn,'B')['E2']
                feedback = None
                if pilot['direction']=='A' and draft.strip()!=parent.strip():
                    contrasts = {b:training[b]}
                    out = M.get_outcome(E,work/'contrast',contrasts,{'S0':parent,'E0':draft},gate,sent)
                    feedback = M.samples(work/'contrast',out,contrasts)
                    candidate = M.revise(work/'repair',gate,sent,{'S0':parent,'E0':draft},feedback,'B')['E2']
                else:
                    candidate = draft
                result = M.get_outcome(E,work/'selection',selection,{'parent':parent,'candidate':candidate},gate,sent)
                paired = result['paired']['candidate']
                data = {'round':i,'parent':parent,'draft':draft,'candidate':candidate,
                        'diff':Q.Q.description(parent,candidate),'selection':paired,'learn':learn,'repair':feedback,
                        'accepted':paired['net']>0 and candidate.strip()!=parent.strip()}
                S.freeze(record,data)
            if data['accepted']:
                parent = data['candidate']; accepted.append(i)
            print({'round':i,'accepted':data['accepted'],'net':data['selection']['net']},flush=True)
        texts = {'S0':initial,'evolved':parent,'SkillOpt':S.load(V.ROOT/'glm/G2/native/finished.json')['text']}
        S.freeze(OUT/'frozen_skills.json',texts)
        final = M.get_outcome(E,OUT/'confirmation',check,texts,gate,sent,2)
        S.freeze(OUT/'finished.json',{'accepted':accepted,'vs_s0':final['paired'],
                                     'vs_SkillOpt':M.compare(final,'SkillOpt','evolved')})


if __name__=='__main__':
    main()

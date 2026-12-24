"""Single-instance experience transfer on the previously reserved Train development panel."""
import argparse
import ast
from collections import Counter
from difflib import unified_diff
import fcntl
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import skill_execution_evidence as X
from analyze_skill_local_night import estimate, transitions

S,O,N,P,R=X.S,X.O,X.N,X.P,X.R
ROOT=N.ROOT
PRIOR=ROOT/'outputs/skill_execution_evidence_20261221'
PROMPT=P.EDITOR+X.EDITOR+('\nKeep an unchanged rule when uncertain. For a diagnosed gap use append only; '
    'for a lapse replace the exact quoted rule; for a conflict replace it, or delete the exact conflicting rule '
    'if removal alone is sufficient. Produce a transferable instruction, not a solution for these inputs. '
    'Do not include any example-specific identifier, code snippet, task ID, constant, or output.')
REPAIR=X.REPAIR+' The second program passed the stored cases; use it to isolate the smallest behavior change, not to copy a full solution.'


def observe(E,J,code,s,w,sp):
    try:
        if sp:
            name=sp['entry_name']; assert name.isidentifier()
            entry=f'_c.Solution().{name}' if sp['entry_kind']=='class_method' else f'_c.{name}'
            args=J.decode(ast.literal_eval(s)); driver=f'import _candidate as _c\nprint(repr({entry}(*{args!r}))[:1200])\n'
            proc=E.jail.run(driver,{'_candidate.py':J.HDR+'\n'+code})
        else: proc=E.jail.run(code,stdin=s,filename='solution.py')
    except subprocess.TimeoutExpired:
        return {'status':'timeout'}
    return {'returncode':proc.returncode,'stdout_excerpt':proc.stdout[:1200],
            'stderr_excerpt':proc.stderr[-600:] if proc.returncode else ''}


def witness(E,J,item,sp,a,b):
    rt=item['runtime']; tests=json.loads(rt)
    for i,(s,w) in enumerate(zip(tests['stdin'],tests['stdout'])):
        if i<len(a['cases']) and a['cases'][i]=='pass':continue
        one=json.dumps({'stdin':[s],'stdout':[w]},ensure_ascii=False)
        h=[P.judge(E,dict(runtime=one),sp,dict(content=r['answer'],finish_reason='stop'))[:2] for r in (a,b)];
        if h[0][0]==0 and h[1][0]==1:
            z={'case_index':i,'stored_input_excerpt':s[:1400],'stored_expected_excerpt':w[:1200],
               'failed_verdict':h[0][1],'passed_verdict':h[1][1],
               'failed_observation':observe(E,J,a['code'],s,w,sp),'passing_observation':observe(E,J,b['code'],s,w,sp)}
            return z
    return None


def delta(a,b):
    return np.array([a[q]['hard'] if a[q]['hard'] is not None else np.nan for q in b])-np.array([v['hard'] if v['hard'] is not None else np.nan for v in b.values()])


def patch(parent,p,applier,q):
    if p and isinstance(p.get('patch'),dict):
        edits=p['patch'].get('edits'); diagnosis=p.get('diagnosis')
        if isinstance(edits,list) and len(edits)==1 and isinstance(edits[0],dict):
            ed=edits[0]; op=ed.get('op'); content=ed.get('content',''); target=ed.get('target','')
            legal={'gap':{'append'},'lapse':{'replace'},'conflict':{'replace','delete'}}
            if op not in legal.get(diagnosis,set()) or (op=='delete' and target!=p.get('existing_rule')):
                return parent,'illegal_action_constraint'
            if not isinstance(content,str) or re.search(r'(?im)```|\b(?:problem|question|task)\s*#?\s*\d+\b|\b(?:def|class)\s+\w+\s*[:(]',content):
                return parent,'specific_code_or_task_id'
            if re.search(rf'(?<!\w){re.escape(q)}(?!\w)',content) and len(q)>=3:return parent,'source_id_in_skill'
    return P.apply_candidate(parent,p,applier,approach='failure_only',failure_ids={q},success_ids=())


def prepare(out,E):
    lm=S.load(PRIOR/'config.json'); state=S.load(PRIOR/'summary.json')
    if state['stage']!='no_matched_mechanisms' or (PRIOR/'dev_scores.json').exists():raise R.StopRun('prior Train development panel not unused')
    fd=(PRIOR/'supervisor.lock').open('rb')
    try:fcntl.flock(fd,fcntl.LOCK_SH|fcntl.LOCK_NB)
    finally:fd.close()
    items={str(r['id']):r for r in S.load(N.TRAIN) if str(r['id']) in set(lm['source']+lm['dev'])}
    pins={k:R.hashed((PRIOR/k).read_bytes()) for k in ('config.json','source.json','repairs.json','parent.json')}
    pins.update(runner=R.hashed(Path(__file__).read_bytes()),train=X.digest(N.TRAIN),queue=X.digest(Path(N.__file__)))
    if lm['hashes']['train']!=pins['train'] or any(X.digest(P.sources()[k])!=lm['hashes'][k] for k in (*S.PINS,'entry','transport','journal')):raise R.StopRun('judge or Train drift')
    src,dev=lm['source'],lm['dev']; assert len(dev)==64 and len(set(dev))==64 and not set(src)&set(dev)
    f=out/'config.json'
    if f.exists():
        m=S.load(f)
        if m['hashes']!=pins:raise R.StopRun('frozen input drift')
    else:
        t=time.time(); m={**lm,'version':'single-experience-1','start':t,'deadline':t+6*3600,'hashes':pins,
            'screen':dev[:32],'hold':dev[32:],'max_attempts':4200,'max_reserved_tokens':120_000_000,
            'editor_prompt':PROMPT,'repair_prompt':REPAIR,'selection':'best positive complete-pair net per method; ties fewer regressions, then numeric source ID; stop if none. Evaluate selected source with all its available arms.'}
        S.freeze(f,m)
    for x in items.values():x['runtime']=E.trunc(x['test_code'])
    return m,items,S.load(PRIOR/'parent.json')['skill']


def stats(rows,baseline,entries):
    n=len(baseline); draws=np.random.default_rng(2026122102).integers(0,n,(10000,n)); out={}; by={}
    for k,meta in entries.items():
        p=S.stats(rows[k],baseline,list(baseline));out[k]={**p,'status':meta['status']}
        by.setdefault(k.split('/')[1],[]).append(delta(rows[k],baseline))
    means={k:estimate(d,draws) for k,d in by.items()}
    matched={}
    for a,b in (('E1','E0'),('E2','E0'),('E2','E1')):
        ids=sorted({k.split('/')[0] for k in entries if k.endswith('/'+a)}&{k.split('/')[0] for k in entries if k.endswith('/'+b)})
        if ids:matched[f'{a}-{b}']=estimate([delta(rows[f'{q}/{a}'],rows[f'{q}/{b}']) for q in ids],draws)
    return {'s0_pass':sum(r['hard']==1 for r in baseline.values()),'n':n,'arms':out,'means':means,'common_source_contrasts':matched}


def run(out):
    J=P.load_module('single_experience_judge',P.R3/'scripts/replay.py'); E=J.Eval(ROOT,J.Jail(P.S.DEFAULT_JAIL)); m,items,parent=prepare(out,E)
    q=N.Queue(out,m,E,items,m['spec']); state={}
    def save(stage,**extra):N.dump(out/'summary.json',{'stage':stage,'usage':q.summary(),**state,**extra})
    try:
        source=S.load(PRIOR/'source.json'); repairs=S.load(PRIOR/'repairs.json'); mix={}; witnesses={}; save('witnesses')
        for k in m['source']:
            rows=[source[f'diagnosis/{i}/{k}'] for i in range(3)]; fails=[x for x in rows if x['hard']==0]; wins=[x for x in rows if x['hard']==1]
            if not fails or not wins:continue
            old=repairs.get(k); a=old['failure'] if old else fails[0]; b=wins[0]; w=witness(E,J,items[k],m['spec'].get(k),a,b)
            mix[k]=(a,b); witnesses[k]={'failure':a,'passing':b,'witness':w,
                'program_diff':''.join(unified_diff(a['code'].splitlines(True),b['code'].splitlines(True),fromfile='failed',tofile='passed'))}
        N.dump(out/'paired_evidence.json',witnesses); state['mixed_pairs']=len(mix);state['concrete_witnesses']=sum(x['witness'] is not None for x in witnesses.values())
        verified={k:r for k,r in repairs.items() if r['trials'][-1]['hard']==1}; state['available_prior_repairs']=len(verified); N.dump(out/'prior_verified_repairs.json',verified)
        # Three matched source groups expose all arms; one more same-task pair does not require repair.
        matched=sorted((k for k in verified if k in mix),key=lambda k:(witnesses[k]['witness'] is None,int(k)))[:3]
        other=next((k for k in mix if k not in verified and witnesses[k]['witness'] is not None),None)
        extra=next((k for k in verified if k not in mix and verified[k]['failure']['signal']!='truncated'),None)
        plan={k:['E0','E1','E2'] for k in matched}
        if other:plan[other]=['E0','E1']
        if extra:plan[extra]=['E2']
        S.freeze(out/'source_plan.json',plan)
        # Auxiliary repair uses the exact same failed program and an actual passing counterpart.
        # Attempts are exploratory and never gate E0/E1.
        newfix={}
        for k in ([other] if other else [])+matched:
            a,b=mix[k]; witness0=witnesses[k]['witness']; payload={'failure':X.evidence_row(a),'passing_program':b['code'][:6000],
                       'execution_difference':witness0,'contract':P.contract_text(m['spec'].get(k))}
            task=f'assisted_repair/{k}'; r=q.batch([(task,'editor',(m['repair_prompt'],R.canonical(payload),parent))])[task]; pr=X.object_reply(r); code=pr.get('code')
            h,s,c=None,'invalid_or_abstain',[]
            if isinstance(code,str) and code.strip() and code.strip()!=a['code'].strip() and len(code)<=16000:
                h,s,c=P.judge(E,items[k],m['spec'].get(k),{'content':'```python\n'+code+'\n```','finish_reason':'stop'})
                if s=='invalid_contract':raise R.StopRun('assisted repair contract invalid')
            newfix[k]={'proposal':pr,'hard':h,'signal':s,'cases':c,'diff':''.join(unified_diff(a['code'].splitlines(True),code.splitlines(True),fromfile='failed',tofile='repair')) if isinstance(code,str) else ''}
        N.dump(out/'assisted_repairs.json',newfix); state['assisted_pass']=sum(x['hard']==1 for x in newfix.values());state['assisted_attempts']=len(newfix)
        # If the additional mixed source was repaired, prefer a fourth common source to the unmatched E2 slot.
        if other and newfix[other]['hard']==1:
            if extra:del plan[extra]
            plan[other].append('E2')
        S.freeze(out/'editor_plan.json',plan); jobs=[]; origins={}
        for k,arms in plan.items():
            a,b=mix[k] if k in mix else (verified[k]['failure'],None); w=witnesses.get(k,{}).get('witness')
            restricted=None if w is None else {i:v for i,v in w.items() if i not in ('passing_observation','passed_verdict')}
            for arm in arms:
                payload={'skill':parent,'failures':[X.evidence_row(a)],'execution_difference':restricted,'successes':[]}
                if arm=='E1':payload.update(passing_program=b['code'][:6000],program_diff=witnesses[k]['program_diff'][:6000])
                if arm=='E2':
                    assisted=newfix.get(k,{}).get('hard')==1
                    f=newfix[k] if assisted else verified[k]['trials'][-1];origins[k]=('same_task_success_assisted' if assisted else 'prior_failure_feedback_only')
                    payload.update(verified_repair_diff=f['diff'][:6000],verified_all_stored_cases_pass=True)
                jobs.append((f'editor/{k}/{arm}','editor',(m['editor_prompt'],R.canonical(payload),parent)))
        save('editors'); replies=q.batch(jobs); apply=P.load_module('single_apply',P.SK).apply_patch_with_report; entries={}
        for key,r in replies.items():
            _,k,arm=key.split('/'); p=X.object_reply(r) or None; text,st=patch(parent,p,apply,k); e=P.edit_record(parent,text,st,p);entries[f'{k}/{arm}']=e
        S.freeze(out/'candidates.json',{'skills':entries,'repair_origin':origins}); state['generation']={arm:dict(Counter(v['status'] for k,v in entries.items() if k.endswith('/'+arm))) for arm in X.METHODS}
        state['distinct_legal_candidates']=len({e['sha256'] for e in entries.values() if e['status']=='edited'})
        if not state['distinct_legal_candidates']:save('no_valid_edits');return
        def evaluate(stage,ids,es):
            # Use content-addressed jobs; separate stage IDs ensure independent repeats.
            arms={'S0':parent,**{k:e['skill'] for k,e in es.items()}}
            return S.evaluate(q,stage,ids,arms,{},out)
        save('screen'); rs=evaluate('screen',m['screen'],entries); initial=stats(rs,rs['S0'],entries)
        intersections={}; valid=[k for k,e in entries.items() if e['status']=='edited']; base={x:r['hard'] for x,r in rs['S0'].items()}
        from itertools import combinations
        for a,b in combinations(valid,2):intersections[f'{a}_vs_{b}']=transitions(base,{x:r['hard'] for x,r in rs[a].items()},{x:r['hard'] for x,r in rs[b].items()})
        N.dump(out/'screen_report.json',{**initial,'overlap':intersections}); picked={}
        for arm in X.METHODS:
            ranked=[(k,v) for k,v in initial['arms'].items() if k.endswith('/'+arm) and entries[k]['status']=='edited' and v['matched']==32 and v['net']>0]
            if ranked:picked[arm]=min(ranked,key=lambda z:(-z[1]['net'],z[1]['regress'],int(z[0].split('/')[0])))[0]
        S.freeze(out/'referral.json',picked);state['referral']=picked
        if not picked:save('completed_no_referral');return
        ids={k.split('/')[0] for k in picked.values()}; es={k:v for k,v in entries.items() if k.split('/')[0] in ids}
        for i in (1,2):
            save(f'hold_repeat_{i}'); rr=evaluate(f'hold{i}',m['hold'],es); N.dump(out/f'hold{i}_report.json',stats(rr,rr['S0'],es))
        rr=[S.load(out/f'hold{i}_scores.json') for i in (1,2)]; draws=np.random.default_rng(2026122102).integers(0,32,(10000,32))
        arrays={k:np.mean([delta(r[k],r['S0']) for r in rr],axis=0) for k in es}
        x={k:estimate([d],draws) for k,d in arrays.items()}
        N.dump(out/'hold_joint_report.json',{'paired_mean_pp':x,'s0_pass_each':[sum(v['hard']==1 for v in r['S0'].values()) for r in rr],
               'note':'Separate repeats, joined by question; selected source groups only.'});save('completed')
    except Exception as e:save('stopped',error=f'{type(e).__name__}: {e}');raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--authorized-internal',action='store_true');a=p.parse_args();o=a.out.absolute()
    if not a.authorized_internal or o.parent!=ROOT/'outputs' or not o.name.startswith('skill_single_experience_') or o.resolve()!=o:p.error('dedicated authorized output required')
    o.mkdir(exist_ok=True)
    with R.locked(o/'supervisor'):
        if (o/'summary.json').exists() and S.load(o/'summary.json')['stage'] in ('completed','completed_no_referral','no_valid_edits'):return
        run(o)

if __name__=='__main__':main()

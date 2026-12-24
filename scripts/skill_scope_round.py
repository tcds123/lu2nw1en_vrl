"""Frozen APPS-Plus patch replication and scope. Train/Val only, one existing GLM queue."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import random
import re
import sqlite3
import time

import numpy as np
import skill_operation_round as O
from analyze_skill_local_night import by_q,estimate,transitions

N,P,R=O.N,O.P,O.R
OLD=O.PRIOR
OPS=N.ROOT/'outputs/skill_operation_round_20261218'
VAL=P.VAL
SRC='sample_io'
E2=('\nFor a nonempty patch, write exactly one main instruction with explicit Trigger:, Action:, and Boundary: '
    'within a single local edit. Trigger must be decidable from the raw statement where possible. '
    'Avoid adding unrelated advice. If uncertain about a generalizable mechanism, abstain. '
    'Add JSON field route: sample_io only if the trigger is exactly an explicit sample Input and Output pair; otherwise route: none.')
PINS=('r3_contract','sandbox','native_extract','truncate','oracle','jail_python','jail_nonet')


def load(p): return json.loads(p.read_text())


def freeze(p,v):
    if p.exists():
        if load(p)!=v: raise R.StopRun(f'frozen artifact drift: {p.name}')
    else: N.dump(p,v)


def prior():
    O.verify_prior()
    for p in [OPS/'supervisor.lock',*OPS.glob('calls-*.sqlite.lock')]:
        with p.open('rb') as f: fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
    if load(OPS/'summary.json')['stage']!='completed': raise R.StopRun('previous GLM round not complete')


def sample_io(q):
    # Explicit pair in common markdown/plain/LaTeX statement forms; no sample contents inspected.
    q=re.sub(r'\\(?:texttt|textbf|section\*?)\{([^{}]+)\}',r'\1',q)
    tagged=r'(?im)^[ \t#*_-]*(?:sample|example)[ \t]+{}\b'
    if all(re.search(tagged.format(k),q) for k in ('input','output')): return True
    headings=re.finditer(r'(?im)^[ \t#*_-]*(?:samples?|examples?)(?:[ \t]+\d+)?[ \t*_]*(?::|$)',q)
    for h in headings:
        tail=q[h.end():]
        if all(re.search(r'(?im)^[ \t#*_-]*'+k+r'\b[ \t*_]*(?::|$)',tail) for k in ('input','output')): return True
    # Plain statements sometimes have two bare input/output blocks, with no Sample heading.
    bare=re.findall(r'(?im)^[ \t#*_-]*(input|output)[ \t*_]*(?::|$)',q)
    return [k.lower() for k in bare]==['input','output','input','output']


def ref(E,item):
    rt=E.trunc(item['test_code']); c=json.loads(rt)
    if not c['stdin'] or len(c['stdin'])!=len(c['stdout']): return None,'bad_pairs'
    r=E.oracle.route(c['stdin'][0],item['question'],''); sp=None
    if r['task_type']!='stdin':
        _,name,params=r['question_sig']
        if not name or not name.isidentifier() or not params:return None,'bad_signature'
        sp={'entry_name':name,'params':params,'entry_kind':'class_method' if r['task_type']=='fncall_cls' else 'top_function'}
    elif set(r['tags'])&{'ambiguous_list_route','class_sig_but_pipe_io','fncall_meta_with_formatted_io'}:
        return None,'ambiguous_route'
    v=E.strict(item['raw_solution'],rt,sp) if sp else N.reference_stdin(E,item['raw_solution'],rt)
    return sp,None if v['hard']==1 else 'reference_not_pass'


def build(out,E):
    raw,pins,v3,_,known,roster=P.frozen(); parent=raw['s0'].decode(); sha0=R.hashed(raw['s0'])
    historical=[load(p/'config.json') for p in (OLD,OPS)]
    for h in historical:
        if h['hashes']['s0']!=sha0 or h['model']!=N.L.MODEL or h['route']!=N.L.BASE_URL or h['thinking']:
            raise R.StopRun('historical parent or generation profile incompatible')
        if any(h['hashes'].get(k)!=pins[k] for k in PINS): raise R.StopRun('historical judge pins incompatible')
    if VAL.resolve()!=VAL or N.TRAIN.resolve()!=N.TRAIN: raise R.StopRun('unsafe split path')
    train={str(x['id']):x for x in load(N.TRAIN)};val={str(x['id']):x for x in load(VAL)}
    if set(train)&set(val):raise R.StopRun('Train/Val overlap')
    pins.update(scope=R.hashed(Path(__file__).read_bytes()),train=R.hashed(N.TRAIN.read_bytes()),
        night_queue=R.hashed(Path(N.__file__).read_bytes()), action=R.hashed(Path(O.__file__).read_bytes()),
        **{f'history{i}':R.hashed((p/'config.json').read_bytes()) for i,p in enumerate((OLD,OPS))})
    if any(h['hashes'].get('val')!=pins['val'] or h['hashes'].get('train')!=pins['train'] for h in historical):
        raise R.StopRun('historical datasets incompatible')
    patches={}
    for name,root,g,arm in [('P1',OLD,2,'failure_only_sufficient'),('P2',OPS,5,'B_action'),('P3',OPS,5,'C_sufficiency'),('P4',OPS,2,'C_sufficiency')]:
        row=load(root/f'group-{g}.json'); e=row['edits'][arm]; text=e['skill']; op=e['proposal']['patch']['edits'][0]
        frozen=load(root/('candidates_frozen.json' if root==OLD else 'frozen_candidates.json'))
        if frozen['s0']!=sha0 or frozen['skills'][sha0]!=parent or frozen['skills'][e['sha256']]!=text or R.hashed(text.encode())!=e['sha256']:
            raise R.StopRun(f'{name} frozen text/hash mismatch')
        prior_scores=load(root/('final_evaluation_per_question.json' if root==OLD else 'final_per_question.json'))
        qids=historical[0 if root==OLD else 1]['evaluation']
        p=P.paired({q:prior_scores[sha0][q]['hard'] for q in qids},
                   {q:prior_scores[e['sha256']][q]['hard'] for q in qids},limit=len(qids))
        expected={'P1':(8,0),'P2':(6,4),'P3':(5,8),'P4':(4,9)}[name]
        if (p['rescue'],p['regress'])!=expected or p['matched']!=len(qids):raise R.StopRun(f'{name} historic score mismatch')
        patches[name]={**e,'failed_ids':row['failed_ids'],'source':str(root),'group':g,'arm':arm,'rule':op,
                       'historical_score':{k:p[k] for k in ('matched','parent_pass','child_pass','rescue','regress','net')}}
    p1=patches['P1']; action=p1['rule']['content']; line=p1['skill'].splitlines()
    hits=[i for i,s in enumerate(line) if action in s]
    if len(hits)!=1: raise R.StopRun('P1 action not uniquely locatable')
    t=p1['skill'].replace(action,'Trigger: the statement contains explicit sample input and output. Action: '+action+
                           ' Boundary: if no explicit pair exists, skip this check; sample agreement is not a proof.',1)
    conditional=P.edit_record(parent,t,'edited',p1['proposal'])
    freeze(out/'historical_patches.json',{'parent':{'skill':parent,'sha256':sha0},'patches':patches,'P1_T':conditional,
        'routing':{'P1':SRC,'P2':None,'P3':None,'P4':None},
        'why_not_routed':'P2–P4 concern algorithm correctness/choice; statement cues do not reliably identify an applicable shared mechanism.'})
    cp=out/'config.json'; items={**train,**val}
    hs=[{**known,**h.get('train_specs',h.get('spec',{}))} for h in historical]
    if cp.exists():
        m=load(cp)
        if m['hashes']!=pins: raise R.StopRun('frozen source drift')
    else:
        used=set(sum(v3.values(),[]))|set(roster)
        for h in historical:
            for k in ('diagnosis','initial','evaluation'): used.update(h[k])
        rng=random.Random(2026121803); choices=sorted(set(val)-used,key=int);rng.shuffle(choices)
        verified=[]; specs={}; dropped=Counter()
        for q in choices:
            sp,e=ref(E,val[q]);
            if e:dropped[e]+=1;continue
            verified.append(q)
            if sp:specs[q]=sp
            if len(verified)==176:break
        if not verified:raise R.StopRun('no available validated Val questions')
        now=time.time(); m={'version':'scope-1','model':N.L.MODEL,'route':N.L.BASE_URL,'thinking':False,
            'solver_decode':{k:v for k,v in P.request_body(N.L.MODEL,'','',False).items() if k!='messages'},
            'seed_control':'no provider seed set; separate request keys, same decoding',
            'start':now,'deadline':now+9*3600,'new':verified[:112],'stage3_val':verified[112:176],
            'new_specs':specs,'dropped':dict(dropped),'excluded_ids':sorted(used),'hashes':pins,
            'historical_panels':[h['evaluation'] for h in historical],
            'P1_trigger':{q:sample_io(val[q]['question']) for q in verified[:112]},
            'max_attempts':6000,'max_reserved_tokens':180_000_000,'framing_reserve':1000,'request_timeout_s':90,
            'shards':N.SHARDS,'no_charge':'authorized internal GLM'}
        N.dump(cp,m)
    specs=dict(m['new_specs'])
    for h,qids in zip(hs,m['historical_panels']):
        for q in qids:
            if q in specs and specs[q]!=h.get(q): raise R.StopRun('historical contract overlap mismatch')
            if h.get(q):specs[q]=h[q]
    used=set(sum(m['historical_panels'],[])+m['new']+m['stage3_val'])
    for q in used:items[q]['runtime']=E.trunc(items[q]['test_code'])
    return m,items,specs,parent,patches,conditional,train


def old_cache(root,qs,names,items,spec,m):
    hashes={R.hashed(t.encode()):k for k,t in names.items()}; out={k:{} for k in names}
    file='final_evaluation_per_question.json' if root==OLD else 'final_per_question.json'; rows=load(root/file)
    for db in root.glob('calls-*.sqlite'):
        with sqlite3.connect(f'file:{db}?mode=ro',uri=True) as con:
            for key,req,res in con.execute("SELECT id,request,response FROM calls WHERE status='receipt' AND id LIKE 'eval/%'"):
                _,sha,q,_=key.split('/')
                if sha not in hashes or q not in qs or q not in rows.get(sha,{}): continue
                k=hashes[sha]; r=json.loads(res); request=json.loads(req)
                s=P.SHELL.format(contract=P.contract_text(spec.get(q)),skill=names[k])
                expected=P.request_body(m['model'],s,items[q]['question'],False)
                if not r.get('infra') and r.get('model')==m['model'] and request['body']==expected and request['route']==m['route']:
                    out[k][q]=rows[sha][q]
    return out


def evaluate(queue,stage,qs,arms,cache,out):
    rows={k:dict(cache.get(k,{})) for k in arms}; keys={}
    for k,text in arms.items():
        # All identical skills share requests except the explicit S0-b replicate.
        keys[k]=R.hashed(text.encode())+('/rep-b' if k=='S0-b' else '')
    for i in range(0,len(qs),8):
        block=qs[i:i+8];jobs={}
        for j,q in enumerate(block,i):
            order=list(arms);offset=j%len(order)
            for k in order[offset:]+order[:offset]:
                if q not in rows[k]:jobs[f'{stage}/{keys[k]}/{q}']=(q,arms[k])
        res=queue.batch([(key,'solver',v) for key,v in jobs.items()])
        for k in arms:
            for q in block:
                if q not in rows[k]:rows[k][q]=res[f'{stage}/{keys[k]}/{q}']
        N.dump(out/f'{stage}_scores.json',rows)
    return rows


def stats(a,b,ids):
    if not ids:return {'n':0}
    left={q:a[q]['hard'] for q in ids};right={q:b[q]['hard'] for q in ids}
    p=P.paired(right,left,limit=len(ids));p.pop('accept');p.pop('regress_cap');p.pop('per_q_delta')
    d=by_q(left,right); draws=np.random.default_rng(2026121803).integers(0,len(ids),size=(10000,len(ids)))
    return {**p,**estimate([list(d.values())],draws),'accuracy':p['child_pass']/p['matched'] if p['matched'] else None,
        'n':len(ids),'rescue_ids':[q for q in ids if d[q]==1],'regress_ids':[q for q in ids if d[q]==-1]}


def new_report(rows,m):
    ids=m['new']; a=rows['S0-a']; b=rows['S0-b']; trig=m['P1_trigger']
    yes=[q for q in ids if trig[q]]; no=[q for q in ids if not trig[q]]
    res={k:{'vs_a':stats(row,a,ids),'vs_b':stats(row,b,ids)} for k,row in rows.items() if k not in ('S0-a','S0-b')}
    for k,r in res.items():r['extra_vs_resampling_reference']=transitions({q:a[q]['hard'] for q in ids},
               {q:rows[k][q]['hard'] for q in ids},{q:b[q]['hard'] for q in ids})
    routed={q:rows['P1'][q] if trig[q] else a[q] for q in ids}
    return {'arms':res,'parent_b_vs_a':stats(b,a,ids),'P1_scope':{'coverage':len(yes)/len(ids),
             'low_information':min(len(yes),len(no))<.1*len(ids),
             'trigger':stats(rows['P1'],a,yes),'non_trigger':stats(rows['P1'],a,no),
             'G':stats(rows['P1'],a,ids),'L':stats(routed,a,ids),'T':stats(rows['P1_T'],a,ids),
             'L_vs_G':stats(routed,rows['P1'],ids),'T_vs_G':stats(rows['P1_T'],rows['P1'],ids),
             'T_vs_L':stats(rows['P1_T'],routed,ids),
             'T_trigger':stats(rows['P1_T'],a,yes),'T_non_trigger':stats(rows['P1_T'],a,no)}}


def explore(out,m,queue,E,train,parent):
    # No broad mismatch buckets: only repeated directly observed runtime failure signatures.
    if len(m['stage3_val'])<48:return {'status':'insufficient disjoint Val','available':len(m['stage3_val'])}
    path=out/'stage3_diagnosis_plan.json'
    if path.exists(): plan=load(path)
    else:
        order=sorted(set(train)-set(m['excluded_ids']),key=int);rng=random.Random(2026121804);rng.shuffle(order)
        ids=[]; specs={}
        for q in order:
            sp,error=ref(E,train[q]);
            if error:continue
            ids.append(q)
            if sp:specs[q]=sp
            if len(ids)==120:break
        plan={'ids':ids,'specs':specs};freeze(path,plan)
    for q in plan['ids']:queue.items[q]['runtime']=E.trunc(train[q]['test_code'])
    queue.specs.update(plan['specs']); ids=plan['ids']
    if len(ids)<96:return {'status':'insufficient new Train diagnostics','available':len(ids)}
    dr=queue.batch([(f'diagnosis/{q}','solver',(q,parent)) for q in ids]); N.dump(out/'stage3_diagnosis.json',dr)
    # Do not conflate a common exception with a common mechanism: require a shared code cue.
    patterns={'runtime:IndexError':('input_token_indexing',r'(?:tokens|parts|data)\s*\['),
              'runtime:ValueError':('line_to_integer',r'int\s*\(\s*(?:input|\w*\.?readline)\s*\('),
              'runtime:ZeroDivisionError':('division_by_data_expression',r'(?<!/)/(?!/)\s*[a-zA-Z_]\w*'),
              'entry_or_symbol':('required_function_entry',r'def\s+\w+')}
    pools=defaultdict(list)
    for q in ids:
        r=dr[f'diagnosis/{q}']; sig=r['signal']
        if r['hard']==0 and sig in patterns and re.search(patterns[sig][1],r['code']):
            pools[r['group'],sig,patterns[sig][0]].append(r)
    tasks=[(k,v[:4]) for k,v in sorted(pools.items()) if len(v)>=2][:6]
    groups={}; applier=P.load_module('scope_patch',P.SK).apply_patch_with_report
    for i,(label,bad) in enumerate(tasks,1):
        p={'skill':parent,'failures':P.evidence(bad),'successes':[]}; jobs=[]
        for k,prompt in [('E1',P.EDITOR+O.ACTION),('E2',P.EDITOR+O.ACTION+E2)]:jobs.append((f'editor/scope/{i}/{k}','editor',(prompt,R.canonical(p),parent)))
        res=queue.batch(jobs); edits={}
        for key,r in res.items():
            k=key.rsplit('/',1)[-1];obj=P.parse_editor(r.get('content')) if r.get('finish_reason')=='stop' else None
            skill,status=O.patch(parent,obj,O.ARMS[1],applier,{r['id'] for r in bad},set())
            if k=='E2' and status=='edited':
                text=obj['patch']['edits'][0]['content']
                if not re.search(r'Trigger:.+Action:.+Boundary:.+',text,re.S):skill,status=parent,'invalid_conditional_structure'
            edits[k]=P.edit_record(parent,skill,status,obj)
        e=edits['E2']; proposed=(e.get('proposal') or {}).get('route'); route=None
        if e['status']=='edited' and proposed==SRC:
            trigger=e['proposal']['patch']['edits'][0]['content'].split('Trigger:',1)[-1].split('Action:',1)[0].strip().lower().rstrip('.; ')
            if trigger in ('the statement contains explicit sample input and output','explicit sample input and output are provided',
                           'the problem provides explicit sample input and output'): route=SRC
        groups[str(i)]={'mechanism_proxy':label,'fail_ids':[r['id'] for r in bad],'edits':edits,'route':route}
    panel=m['stage3_val'];routes={q:sample_io(queue.items[q]['question']) for q in panel}
    freeze(out/'stage3_candidates.json',{'groups':groups,'P1_predicate':routes})
    if not groups:return {'status':'no supported mechanism groups','diagnosis_items':len(ids)}
    arms={'S0':parent,**{f'{i}/{a}':r['skill'] for i,g in groups.items() for a,r in g['edits'].items()}}
    rows=evaluate(queue,'stage3',panel,arms,{},out); base=rows['S0']; detail={}; by_arm=defaultdict(list)
    for i,g in groups.items():
        material={k:rows[f'{i}/{k}'] for k in ('E1','E2')}
        if g['route']:material['E3']={q:material['E2'][q] if routes[q] else base[q] for q in panel}
        detail[i]={k:stats(r,base,panel) for k,r in material.items()}
        for k,r in material.items():by_arm[k].append((g['edits']['E2' if k=='E3' else k]['status'],by_q({q:r[q]['hard'] for q in panel},{q:base[q]['hard'] for q in panel})))
    draws=np.random.default_rng(2026121803).integers(0,len(panel),size=(10000,len(panel)))
    means={k:{'policy':estimate([list(d.values()) for _,d in vs],draws),
              'valid_edits_only':estimate([list(d.values()) for s,d in vs if s=='edited'],draws) if any(s=='edited' for s,_ in vs) else None} for k,vs in by_arm.items()}
    return {'status':'completed','groups':detail,'means':means,'diagnosis_items':len(ids)}


def run(out):
    prior(); replay=P.load_module('scope_replay',P.R3/'scripts/replay.py'); E=replay.Eval(N.ROOT,replay.Jail(P.S.DEFAULT_JAIL))
    m,items,spec,parent,patches,t,train=build(out,E);queue=N.Queue(out,m,E,items,spec); state={}
    def save(stage,**extra):
        N.dump(out/'summary.json',{'stage':stage,'usage':queue.summary(),'deadline':N.clock(m['deadline']),
                                  'panels':{k:len(m[k]) for k in ('new','stage3_val')},**state,**extra})
    try:
        for i,root,names in ((0,OLD,('P2','P3','P4')),(1,OPS,('P1',))):
            qs=m['historical_panels'][i]; arms={'S0':parent,**{k:patches[k]['skill'] for k in names}}
            cache=old_cache(root,set(qs),arms,items,spec,m); rows=evaluate(queue,f'cross{i}',qs,arms,cache,out)
            state[f'cross{i}']={'n':len(qs),'cache':{k:len(v) for k,v in cache.items()},
                'patch_failure_evidence_overlap':{k:sorted(set(qs)&set(patches[k]['failed_ids'])) for k in names},
                'source_diagnosis_overlap':{k:sorted(set(qs)&set(load(Path(patches[k]['source'])/'config.json')['diagnosis'])) for k in names},
                'results':{k:stats(rows[k],rows['S0'],qs) for k in names}}
            save('historical_cross')
        state['cross_panel_overlap']=sorted(set(m['historical_panels'][0])&set(m['historical_panels'][1]));save('new_evaluation')
        rows=evaluate(queue,'new',m['new'],{'S0-a':parent,'S0-b':parent,
                      **{k:v['skill'] for k,v in patches.items()},'P1_T':t['skill']},{},out)
        result=new_report(rows,m);N.dump(out/'replication_report.json',result)
        state['new_report']='replication_report.json';save('stage3')
        exploratory=explore(out,m,queue,E,train,parent);N.dump(out/'stage3_report.json',exploratory)
        state['stage3_status']=exploratory['status'];save('completed')
    except Exception as e:save('stopped',error=f'{type(e).__name__}: {e}');raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--authorized-internal',action='store_true');a=p.parse_args();out=a.out.absolute()
    if not a.authorized_internal or out.parent!=N.ROOT/'outputs' or not out.name.startswith('skill_scope_round_') or out.resolve()!=out:
        p.error('requires authorized internal run and dedicated scope output directory')
    out.mkdir(exist_ok=True)
    with R.locked(out/'supervisor'):
        if (out/'summary.json').exists() and load(out/'summary.json')['stage']=='completed':return
        run(out)

if __name__=='__main__':main()

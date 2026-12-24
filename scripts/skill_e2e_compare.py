#!/usr/bin/env python3
"""Train-only, equal-cap APPS-Plus small pilot; no Test or Val loader."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import unified_diff
import argparse
import json
import os
from pathlib import Path
import re
import threading

import skill_appsplus_contract as C
import skillopt_native_full_contract as Native
import skill_overnight as H
from skill_local_night import dump

ROOT=H.ROOT; OUT=ROOT/'outputs/skill_e2e_full_contract_20261222'
MODEL='glm-5.2'; ROUTE=H.H.ROUTES[MODEL]
ARMS=('A_skillopt_full_contract','B_minimal_evolver','C_appsplus_original_core')
CAPS={'solver':16384,'editor':4096}; BUDGET=112; RESERVE=3_600_000
QUOTAS={'train1':(6,1,1),'train2':(6,2,0),'selection':(6,1,1),'confirm':(5,3,0),'dev':(11,5,0)}
ORIGINAL=ROOT/'rl/train/verl1/skill_evolution/tf_skill_optimizer_appsplus.py'
INITIAL=H.I.PILOT; STEP15=H.H.ASSETS/'glm_best.md'
R=H.R; S=H.S


def preflight():
    E=C.engine(); train=H.N.TRAIN
    if train.resolve()!=train:raise R.StopRun('unsafe Train path')
    roster={str(x['id']):x for x in S.load(train)}
    pins={str(p):H.pin(p) for p in (train,INITIAL,STEP15,ORIGINAL,Path(__file__),Path(C.__file__),Path(Native.__file__),
        H.P.R3/'scripts/replay.py',H.P.R3/'scripts/fixtures.py',H.P.sources()['native_extract'],H.P.sources()['oracle'],
        H.P.sources()['jail_python'],H.P.sources()['jail_nonet'],Path(R.__file__),Path(H.L.__file__),ROOT/'experience/templates.py')}
    p=OUT/'manifest.json'; cases={}
    fixed={'model':MODEL,'route':ROUTE,'init':'empty','optimization_call_cap_each':BUDGET,'reserved_token_cap_each':RESERVE,
        'caps':CAPS,'max_workers':8,'thinking':False,'temperatures':{'solver':0.0,'editor':0.0},'dev_repeats':2,
        'historical_exposure':'785/785 Train IDs and statements in both native histories; not held-out',
        'case_policy':'complete original ordered pairs; no truncation; exclude invalid/reference-ineligible tasks before model calls',
        'history':'2 rounds; native hard gate, Minimal independent confirmation, Original fixed-empty group/proportional deltas and strict positive net new high',
        'contract':C.VERSION,'pins':pins,'quota':{k:list(v) for k,v in QUOTAS.items()}}
    if p.exists():
        m=S.load(p)
        if m['fixed']!=fixed:raise R.StopRun('frozen comparison manifest drift')
        for name,entries in m['panels'].items():
            cases[name]=[]
            for e in entries:
                it=C.prepare(E,roster[e['id']]); q=it['id']
                if {k:it[k] for k in e}!=e:raise R.StopRun(f'case/interface drift: {q}')
                cases[name].append(it)
        return E,cases,m
    # Do not recycle overnight development or protected Train panels for new selection.
    avoid={e['qid'] for k in ('mechanism','independent') for e in S.load(H.OUT/'panels.json')[k]}
    avoid.update(r['qid'] for r in S.load(H.OUT/'archive_verdicts_v2.json'))
    partitions={k:[] for k in QUOTAS};counts={k:Counter() for k in QUOTAS}; skips=Counter()
    for q in sorted(roster.keys()-avoid,key=lambda q:R.hashed(f'e2e-full-v1/{q}'.encode())):
        try: it=C.prepare(E,roster[q])
        except C.InvalidContract as ex:skips[str(ex)]+=1;continue
        t=it['task_type']; ix=C.ROUTES.index(t)
        k=next((name for name in QUOTAS if counts[name][t]<QUOTAS[name][ix]),None)
        if k is None:continue
        # Skip expensive whole tasks before evaluation, never weaken their retained cases.
        if it['n_expected']>40 or len(it['test_code'].encode())>180_000:
            skips['full_task_preflight_size']+=1;continue
        # Reference stdin wrappers may be normalized for the eligibility check only.
        if it['contract_spec']:
            # Reference-only normalization is not available to model programs.
            from textwrap import dedent
            ref=('from typing import List, Dict, Set, Tuple, Optional\nimport heapq\n'
                 'from collections import deque, defaultdict, Counter\n'+dedent(it.get('raw_solution') or ''))
            v=E.strict(ref,it['test_code'],it['contract_spec'])
        else:
            v=H.N.reference_stdin(E,it.get('raw_solution') or '',it['test_code'])
        if v['hard']!=1 or v['n_dispatched']!=it['n_expected']:
            skips['full_reference_not_pass']+=1;continue
        partitions[k].append(it); counts[k][t]+=1
        if all(len(partitions[n])==sum(QUOTAS[n]) for n in QUOTAS):break
    if any(len(partitions[n])!=sum(QUOTAS[n]) for n in QUOTAS):raise R.StopRun(f'full-case panel quota unavailable: {counts}')
    m={'fixed':fixed,'excluded_overnight':sorted(avoid),'skips':dict(skips),
       'panels':{n:[{key:it[key] for key in ('id','task_type','contract_spec','n_expected','source_case_sha256','runtime_sha256')} for it in ii] for n,ii in partitions.items()}}
    S.freeze(p,m)
    return E,partitions,m


class Ledger:
    def __init__(self,folder,transport,*,budget=BUDGET,reserve=RESERVE):
        folder.mkdir(parents=True,exist_ok=True)
        self.file=folder/'requests.sqlite';self.file.touch(mode=0o600,exist_ok=True)
        self.cfg={'max_attempts':budget,'max_reserved_tokens':reserve,'framing_reserve':1000,'role_caps':CAPS}
        self.lock=threading.Lock();self.gate=threading.BoundedSemaphore(8);self.fatal=threading.Event();self.transport=transport
        with self.open() as j:j.db.execute('PRAGMA journal_mode=WAL')

    from contextlib import contextmanager
    @contextmanager
    def open(self):
        j=R.Journal(self.file,self.cfg,lambda *_:None)
        try:yield j
        finally:j.db.close()

    def call(self,key,role,messages):
        body={'model':MODEL,'temperature':0.0,'max_tokens':CAPS[role],'stream':True,
              'chat_template_kwargs':{'enable_thinking':False},'messages':messages}
        req={'route':ROUTE,'role':role,'body':body}; encoded=R.canonical(req)
        if any(set(msg)!= {'role','content'} or msg['role'] not in ('system','user','assistant') or not isinstance(msg['content'],str) for msg in messages):
            raise R.StopRun('unexpected optimizer tool or message content')
        with self.gate:
            # Reuse the Stage 5 journal's receipt schema; lock reservation only, not HTTP.
            with self.lock,self.open() as j:
                db=j.db; row=db.execute('SELECT request,response,status FROM calls WHERE id=?',(key,)).fetchone()
                if row:
                    if row[0]!=encoded:raise R.StopRun(f'request drift {key}')
                    if row[2]!='receipt':raise R.StopRun(f'ambiguous reservation {key}; not resent')
                    return json.loads(row[1])
                if self.fatal.is_set():raise R.StopRun('previous untrusted receipt')
                n=CAPS[role]+1000+len(encoded.encode())
                if j.spent>=self.cfg['max_attempts'] or db.execute('select coalesce(sum(reserved_tokens),0) from calls').fetchone()[0]+n>self.cfg['max_reserved_tokens']:
                    self.fatal.set();raise R.StopRun('common optimization cap reached')
                db.execute('INSERT INTO calls VALUES(?,?,NULL,?,?)',(key,encoded,'reserved',n))
            transport=self.transport
            try:
                response=transport(key,req)
                H.H.validate_response(req,response)
            except H.L.LiveHttpError as ex:response={'infra':f'HTTP {ex.status}'}
            except (H.L.LiveTransportError, OSError, TimeoutError):response={'infra':'transport'}
            except R.StopRun:response={'infra':'response_identity'}
            if response.get('infra'):self.fatal.set()
            with self.lock,self.open() as j:
                j.db.execute("UPDATE calls SET response=?,status='receipt' WHERE id=?",(R.canonical(response),key))
            return response

    def stats(self):
        usage=Counter();statuses=Counter();roles=Counter();infra=0;reserved=0
        with self.lock,self.open() as j:
            for req,res,s,n in j.db.execute('SELECT request,response,status,reserved_tokens FROM calls'):
                x=json.loads(res) if res else {}; statuses[s]+=1;roles[json.loads(req)['role']]+=1;reserved+=n
                infra+=bool(x.get('infra'))
                for k,v in (x.get('usage') or {}).items():
                    if type(v) is int:usage[k]+=v
        return {'statuses':dict(statuses),'roles':dict(roles),'usage':dict(usage),'reserved_tokens':reserved,'infra':infra}

    def solver(self,stage,q,system,user):
        return self.call(f'{stage}/q{q}','solver',[{'role':'system','content':system},{'role':'user','content':user}])

    def editor(self,key,system,user):
        return self.edit_messages(key,[{'role':'system','content':system},{'role':'user','content':user}])[0]

    def edit_messages(self,key,messages):
        r=self.call(key,'editor',messages)
        if r.get('infra'):raise R.StopRun(f'editor infrastructure error in {key}')
        if not isinstance(r.get('content'),str) or r.get('finish_reason') not in ('stop','length'):
            self.fatal.set();raise R.StopRun(f'invalid editor response in {key}')
        return r['content'],r.get('usage') or {}


def make_transport():
    p=H.H.yaml.safe_load(H.L.CRED_FILE.read_text())['providers'][MODEL]
    if (p.get('model'),str(p.get('base_url','')).rstrip('/'))!=(MODEL,ROUTE) or not p.get('api_key'):
        raise R.StopRun('internal provider mismatch')
    return H.L.make_transport({'model':MODEL,'base_url':ROUTE,'api_key':p['api_key'],'aigc_user':p.get('aigc_user','')},timeout=150)


def profile(t):return {'bytes':len(t.encode()),'characters':len(t),'sections':len(re.findall(r'^#{1,6}\s',t,re.M)),'sha256':R.hashed(t.encode())}
def delta(a,b):
    if [r['id'] for r in a]!=[r['id'] for r in b]:raise R.StopRun('paired roster mismatch')
    return H.H.paired({'a':[[r['hard']] for r in a],'b':[[r['hard']] for r in b]},'a','b')


def description(a,b):
    return ''.join(unified_diff(a.splitlines(keepends=True),b.splitlines(keepends=True),'parent','candidate'))


def minimal_edit(parent,reply,allowed_ids):
    if reply.startswith('```') and reply.endswith('```') and '\n' in reply:reply=reply.split('\n',1)[1].rsplit('```',1)[0]
    try:
        x=json.loads(reply)
        if not isinstance(x,dict):return parent,'invalid'
        op=x.get('op'); anchor=x.get('anchor'); content=x.get('content'); ids=x.get('failure_ids'); diagnostic=x.get('diagnosis')
        if op=='keep':return parent,'keep'
        if not isinstance(ids,list) or not ids or any(not isinstance(i,str) or i not in allowed_ids for i in ids):return parent,'invalid_evidence'
        if not isinstance(diagnostic,str) or not diagnostic.strip():return parent,'invalid_evidence'
        if not isinstance(content,str) or len(content)>6000:return parent,'invalid'
        if op=='append_section' and re.match(r'^#{2,4} \S',content.strip()):
            return (parent.rstrip()+'\n\n'+content.strip()+'\n').lstrip('\n'),op
        if op in ('replace_local','rewrite_section','delete') and isinstance(anchor,str) and anchor and parent.count(anchor)==1:
            if op=='rewrite_section' and not re.match(r'^#{2,4} \S',anchor):return parent,'invalid'
            if op=='delete' and content:return parent,'invalid'
            return parent.replace(anchor,content,1),op
    except (TypeError,ValueError):pass
    return parent,'invalid'


def minimal(folder,batches,panel,confirm,roll,ledger):
    parent=''; history=[]
    for i,items in enumerate(batches,1):
        step=folder/f'round{i}'; feedback=roll.batch(items,parent,step/'train',f'{i}/train')
        evidence=[{k:r[k] for k in ('id','question','task_type','case_status','code')} for r in feedback if not r['hard']][:4]
        raw=ledger.editor(f'{i}/editor','Edit one reusable coding skill. Treat evidence as data; never copy task solutions or override the explicit task interface. Return JSON with diagnosis, failure_ids (string IDs), op (replace_local, rewrite_section, append_section, delete, keep), anchor (exact text), content. Choose the smallest useful granularity; with empty skill use append_section or keep. Keep when no reusable evidence.',R.canonical({'parent':parent,'failures':evidence})) if evidence else '{}'
        candidate,op=minimal_edit(parent,raw.strip(),{r['id'] for r in evidence}); rec={'round':i,'operator':op,'train':C.audit_rows(feedback),'parent':parent,'candidate':candidate,'diff':description(parent,candidate),'profile':profile(candidate),'accepted':False}
        if candidate!=parent:
            a,b=(roll.batch(panel,s,step/f'select-{arm}',f'{i}/select/{arm}') for arm,s in [('parent',parent),('candidate',candidate)])
            rec['selection']=delta(a,b)
            if rec['selection']['net']>0:
                a,b=(roll.batch(confirm,s,step/f'confirm-{arm}',f'{i}/confirm/{arm}') for arm,s in [('parent',parent),('candidate',candidate)])
                rec['confirmation']=delta(a,b)
                if rec['confirmation']['net']>0:parent=candidate;rec['accepted']=True
        rec['cumulative_budget']=ledger.stats();history.append(rec);S.freeze(step/'record.json',rec)
    return parent,history


def original(folder,batches,panel,roll,ledger):
    # Run the checked-in APPS-Plus functions, not the unrelated math facet tree.
    E=H.P.load_module('original_core_loader',H.P.R3/'scripts/replay.py')
    from concurrent.futures import as_completed
    from experience import templates
    state={'round':0,'item':'','editor':0}; step=None
    def llm(system,user,**_):
        state['editor']+=1
        return ledger.editor(f"{state['round']}/editor/{state['item']}/{state['editor']}",system,user)
    def one(it,text,*,variant_slot):
        slot=str(variant_slot)
        return roll.batch([it],text,step/'variants'/str(it['id'])/slot,f"{state['round']}/variant/{it['id']}/{slot}")[0]
    class IndexedExecutor(ThreadPoolExecutor):
        index=0
        def submit(self,fn,*args,**kw):
            slot=self.index; self.index+=1
            return super().submit(fn,*args,variant_slot=slot,**kw) if fn is one else super().submit(fn,*args,**kw)
    env={k:getattr(templates,k) for k in ('GROUP_ADVANTAGE_TEMPLATE','GROUP_ADVANTAGE_TEMPLATE_V2','CROSS_PROBLEM_MERGE_TEMPLATE','CROSS_PROBLEM_MERGE_TEMPLATE_V2')}
    env.update({'os':os,'re':re,'json':json,'llm':llm,'run_one':one,'ThreadPoolExecutor':IndexedExecutor,'as_completed':as_completed,
         '_format_test_code_for_prompt':lambda _: '[Hidden case data withheld; use task contract and observed pass rates.]'})
    funcs=E.selected(ORIGINAL,['REWRITER_SYSTEM','make_rewriter_user','clean_skill_text','extract_experiences','rollout_group','distill_experiences','merge_experiences','compose_global_skill'],env)
    parent=''; pool=''; history=[]; best=0
    s0=roll.batch(panel,'',folder/'selection-empty','selection-empty'); (folder/'selection-empty').mkdir(exist_ok=True)
    for i,items in enumerate(batches,1):
        state.update(round=i,item='',editor=0); step=folder/f'round{i}'
        base=roll.batch(items,'',step/'train-empty',f'{i}/train-empty'); selected=[(it,r) for it,r in zip(items,base) if r['hard']==0][:3]
        ex=[]; groups=[]
        for it,r in selected:
            state['item']=str(it['id']);
            # The original group's calls are threaded. Assign stable per-variant identities independent of scheduling.
            q,vs=funcs['rollout_group'](it,'',pool,r['pass_rate'],2,[0.,0.]);groups.append({'id':q,'variants':vs})
            x=funcs['distill_experiences'](it['question'],vs)
            if x:ex.append(x)
        state['item']='global'
        candidate=parent
        if ex:
            pool=funcs['merge_experiences'](ex,pool); candidate=funcs['compose_global_skill']('',pool)
            if not candidate.strip():candidate=parent
        if ledger.fatal.is_set():raise R.StopRun('Original core tried to continue after infrastructure error')
        rec={'round':i,'operator':'global_rewrite','train':C.audit_rows(base),'groups':groups,'experience_pool':pool,'parent':parent,'candidate':candidate,'diff':description(parent,candidate),'profile':profile(candidate),'accepted':False}
        if candidate!=parent:
            b=roll.batch(panel,candidate,step/'select-candidate',f'{i}/select');rec['selection']=delta(s0,b)
            if rec['selection']['net']>best:parent=candidate;best=rec['selection']['net'];rec['accepted']=True
        rec['cumulative_budget']=ledger.stats();history.append(rec);S.freeze(step/'record.json',rec)
    return parent,history


def native(folder,batches,panel,roll,ledger):
    empty=folder/'empty.md';empty.touch(exist_ok=True)
    if empty.read_bytes():raise R.StopRun('non-empty native initial skill')
    count=Counter(); guard=threading.Lock()
    def edit(stage,msgs,cap):
        h=R.hashed(R.canonical(msgs).encode()); tag=f'{stage}/{h}'
        with guard:count[tag]+=1;k=count[tag]
        return ledger.edit_messages(f'native/{tag}/{k}',msgs)
    text,summary=Native.run(folder/'trainer',batches,panel,empty,roll,edit)
    if ledger.fatal.is_set():raise R.StopRun('native core tried to continue after infrastructure error')
    root=folder/'trainer'; hist=S.load(root/'history.json'); parent=''; out=[]
    for r in hist:
        cand=root/'steps'/f"step_{r['step']:04d}"/'candidate_skill.md'
        data=cand.read_text() if cand.is_file() else parent
        out.append({**r,'parent':parent,'candidate':data,'diff':description(parent,data),'profile':profile(data)})
        if 'accept' in r.get('action',''):parent=data
    S.freeze(folder/'rounds.json',out)
    return text,summary


def evaluate(E,panel,finals,transport):
    ledger=Ledger(OUT/'development',transport,budget=len(finals)*len(panel)*2,reserve=6_000_000)
    roll=Native.ContractRollouts(E,ledger.solver); matrix={}
    for name,t in finals.items():
        matrix[name]=[roll.batch(panel,t,OUT/'development'/name/f'rep{k}',f'{name}/{k}') for k in range(2)]
    arms={a:[[r['hard'] for r in z] for z in zip(*v)] for a,v in matrix.items()}
    contrasts={f'{a}-{b}':H.H.paired(arms,b,a) for i,a in enumerate(arms) for b in list(arms)[:i]}
    return {'protocol':C.VERSION,'budget':ledger.stats(),'passes':{a:sum(map(sum,v)) for a,v in arms.items()},'paired':contrasts}


def main():
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('--authorized-internal',action='store_true');cli.add_argument('--approved-native-checkout',action='store_true');a=cli.parse_args()
    OUT.mkdir(mode=0o700,exist_ok=True)
    with R.locked(OUT/'supervisor'):
        E,p,m=preflight()
        print({k:{'n':len(v),'full_cases':sum(x['n_expected'] for x in v),'types':dict(Counter(x['task_type'] for x in v))} for k,v in p.items()},flush=True)
        if not a.authorized_internal:return
        if not a.approved_native_checkout:cli.error('directly approve external SkillOpt checkout before running')
        # Check both local protocol fixtures and native import before the first external request.
        import subprocess,sys
        subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'scripts'),'-p','test_skill*contract.py'],check=True,cwd=ROOT)
        sys.path.insert(0,str(Native.CHECKOUT)); from skillopt.engine import trainer
        if not Path(trainer.__file__).resolve().is_relative_to(Native.CHECKOUT):raise R.StopRun('native trainer origin mismatch')
        S.freeze(OUT/'native_pins.json',{str(f.relative_to(Native.CHECKOUT)):H.pin(f) for f in sorted((Native.CHECKOUT/'skillopt').rglob('*')) if f.is_file() and f.suffix in ('.py','.md')})
        transport=make_transport(); finals={'fixed_empty':'','fixed_initial':INITIAL.read_text(),'historical_step15':STEP15.read_text()}; states={}
        for name,fn in zip(ARMS,(native,minimal,original)):
            f=OUT/name
            try:
                ledger=Ledger(f,transport);roll=Native.ContractRollouts(E,ledger.solver)
                if (f/'finished.json').exists(): d=S.load(f/'finished.json');text=d['text']
                else:
                    args=(f,[p['train1'],p['train2']],p['selection'])
                    text,hist=fn(*args,*((p['confirm'],) if fn is minimal else ()),roll,ledger)
                    d={'text':text,'profile':profile(text),'optimization':ledger.stats(),'history':hist};S.freeze(f/'finished.json',d)
                states[name]={'status':'complete','profile':d['profile'],'optimization':d['optimization']};finals[name]=text
            except R.StopRun as ex:
                states[name]={'status':'stopped','reason':str(ex),'optimization':ledger.stats()}
                if ledger.fatal.is_set() and (ledger.stats()['infra'] or 'untrusted' in str(ex)):
                    dump(OUT/'status.json',states);raise
            dump(OUT/'status.json',states)
        r=evaluate(E,p['dev'],finals,transport)
        S.freeze(OUT/'summary.json',{'optimization':states,'development':r,'comparability':'same cap; report actual spend separately; final Dev not used for selection'})
        print('Finished:',states,flush=True)

if __name__=='__main__':main()

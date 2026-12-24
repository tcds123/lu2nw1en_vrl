#!/usr/bin/env python3
"""Single persistent Train-only APPS-Plus queue. No automatic authorization or retry."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import threading
import time
import unicodedata

import skill_nonempty_arms as A
import skill_nonempty_report as Report
from skill_local_night import dump

Q,R,S,C,N=A.Q,A.R,A.S,A.C,A.N
ROOT=Q.ROOT
OUT=ROOT/'outputs/skill_nonempty_night_20261222_v2'
OLD=Q.OUT
INITIAL=ROOT/'rl/train/verl1/skill_evolution/code/skillopt/envs/appsplus/skills/initial.md'
HASH='40c8886cc6889c009f1dcfb0f163b497659bf1ce50a79debbbc7a917d671f4d2'
T0=datetime.fromisoformat('2026-12-22T15:43:30+08:00').timestamp()
DEADLINE=T0+43200; CUTOFF=DEADLINE-1800
SEED=20261222
ORDERS=('ABC','BCA','CAB')
SIZES={**{f'train{i}':8 for i in range(1,5)},'selection':12,'confirm':8,'D1':12,'D2':12,'H':24}
CAPS={'optimization':(224,7_200_000),'development':(192,6_000_000),'H':(148,4_800_000)}
# Bytes, not an estimate of billed prompt tokens: this is the inherited conservative reserve formula.
MAX_BYTES={'solver':13000,'editor':40000}
BOUNDS={'A':(104,32),'B':(192,4),'C':(116,44),'development':(192,0),'H':(144,4)}
FIELDS=('id','task_type','contract_spec','n_expected','source_case_sha256','runtime_sha256')


def live_import():
    import importlib
    import sys
    sys.path.insert(0,str(N.CHECKOUT))
    result={}
    for name in ('skillopt.engine.trainer','skillopt.envs.base','skillopt.datasets.base','skillopt.model.qwen_backend'):
        path=Path(importlib.import_module(name).__file__).resolve()
        if not path.is_relative_to(N.CHECKOUT):raise R.StopRun(f'native import outside pinned checkout: {name}')
        result[name]=str(path)
    return result


def pin(p):return Q.H.pin(p)
def stamp(t=None):return datetime.fromtimestamp(time.time() if t is None else t).astimezone().isoformat(timespec='seconds')
def norm(t):return ' '.join(unicodedata.normalize('NFKC',t).casefold().split())
def checked_initial():
    raw=INITIAL.read_bytes(); s=raw.decode('utf-8')
    if (len(s),len(raw),R.hashed(raw))!=(1797,1811,HASH):raise R.StopRun('nonempty S0 identity mismatch')
    return s


def native_pins():
    def git(*args):return subprocess.check_output(['git','-C',str(N.CHECKOUT),*args],text=True).strip()
    return {'head':git('rev-parse','HEAD'),'tracked_dirty':git('diff','--stat'),
            'modules':{str(f.relative_to(N.CHECKOUT)):pin(f) for f in sorted((N.CHECKOUT/'skillopt').rglob('*')) if f.is_file() and f.suffix in ('.py','.md')}}


def identity(it):return {**{k:it[k] for k in FIELDS},'statement_sha256':R.hashed(it['question'].encode())}
def profile_group(g):return {k:dict(Counter(x['task_type'] for x in v)) for k,v in g.items()}


def prepare():
    checked_initial(); E=C.engine(); train=Q.H.N.TRAIN
    if train.resolve()!=train:raise R.StopRun('unexpected Train symlink')
    rows={str(r['id']):r for r in S.load(train)}
    files=[train,INITIAL,Q.ORIGINAL,Path(__file__),Path(A.__file__),Path(Q.__file__),Path(N.__file__),Path(C.__file__),
           Path(R.__file__),Path(Q.H.L.__file__),Path(Report.__file__),Path(__file__).with_name('test_skill_nonempty_night.py'),ROOT/'experience/templates.py',Q.H.P.R3/'scripts/replay.py',Q.H.P.R3/'scripts/fixtures.py',
           *[Q.H.P.sources()[k] for k in ('native_extract','oracle','jail_python','jail_nonet')]]
    fixed={'seed':SEED,'order':ORDERS,'T0':T0,'handoff':DEADLINE,'cutoff':CUTOFF,'route':Q.ROUTE,'model':Q.MODEL,
           'S0':HASH,'rounds':4,'temperature':0,'thinking':False,'stream':True,'workers_max':8,'global_max':12,
           'contract':C.VERSION,'role_caps':Q.CAPS,'cap_by_phase':CAPS,'encoded_max_bytes':MAX_BYTES,'bounds':BOUNDS,
           'historical_exposure':'both native histories cover 785/785 Train IDs; not historically unseen',
           'panels_requested':SIZES,'pins':{str(p):pin(p) for p in files},'native':native_pins(),
           'schedule':'G1/G2 independent; G3 slower complete group x1.25 then eligible H; results not used for scheduling',
           'analysis':'24 distinct Train dev items in D1,D2; two slots; paired batch-cluster bootstrap 10000 seed 20261222; complete groups equal weight'}
    fixed=json.loads(R.canonical(fixed))
    for k,(ns,ne) in BOUNDS.items():
        cap,res=CAPS.get(k,CAPS['optimization']); projected=ns*(Q.CAPS['solver']+1000+MAX_BYTES['solver'])+ne*(Q.CAPS['editor']+1000+MAX_BYTES['editor'])
        if ns+ne>cap or projected>res:raise R.StopRun(f'{k} worst reservation {ns+ne}/{projected} exceeds {cap}/{res}')
    mf=OUT/'manifest.json'
    if mf.exists():
        m=S.load(mf)
        if m['fixed']!=fixed:raise R.StopRun('new frozen manifest drift')
        groups=[]; seen=set(); statements=set()
        for g in m['groups']:
            panels={}
            for name,entries in g['panels'].items():
                panels[name]=[]
                for e in entries:
                    q=e['id']; it=C.prepare(E,rows[q]); n=norm(it['question'])
                    if q in seen or n in statements or identity(it)!=e:raise R.StopRun(f'frozen roster identity/overlap {q}')
                    seen.add(q);statements.add(n);panels[name].append(it)
            groups.append(panels)
        return E,groups,m
    old=S.load(OLD/'manifest.json')['panels']; ov=S.load(Q.H.OUT/'panels.json')
    hard={x['id'] for rr in old.values() for x in rr}|{x['qid'] for k in ('independent','mechanism') for x in ov[k]}
    recent=set(ov['config']['excluded']); blocked_text={norm(rows[q]['question']) for q in hard if q in rows}
    ordered=sorted(rows.keys()-hard,key=lambda q:(q in recent,R.hashed(f'{SEED}/{q}'.encode())))
    eligible={k:[] for k in C.ROUTES}; skips=Counter(); seen=set(blocked_text)
    from textwrap import dedent
    for q in ordered:
        item=rows[q]; n=norm(item['question'])
        if not n or n in seen:skips['duplicate_statement']+=1;continue
        try: it=C.prepare(E,item)
        except C.InvalidContract as ex:skips[str(ex)]+=1;continue
        if it['n_expected']>40 or len(it['test_code'].encode())>180000 or len(it['question'].encode())>7000:
            skips['whole_task_size']+=1;continue
        if it['contract_spec']:
            ref='from typing import List, Dict, Set, Tuple, Optional\nimport heapq\nfrom collections import deque, defaultdict, Counter\n'+dedent(it.get('raw_solution') or '')
            v=E.strict(ref,it['test_code'],it['contract_spec'])
        else:v=Q.H.N.reference_stdin(E,it.get('raw_solution') or '',it['test_code'])
        if v['hard']!=1 or v['n_dispatched']!=it['n_expected']:
            skips['reference_full_cases']+=1;continue
        # Keep scanning for scarce function interfaces even after the stdin pool fills.
        eligible[it['task_type']].append(it);seen.add(n)
    n=sum(map(len,eligible.values())); config=next(((g,h) for g,h in [(3,True),(2,True),(2,False),(1,False)] if n>=g*(76+24*h)),None)
    if config is None:raise R.StopRun(f'primary group cannot fit: {n} eligible, need 76')
    ng,h=config;groups=[{} for _ in range(ng)]
    targets=[(i,k) for k in ('D1','D2','selection','confirm','train1','train2','train3','train4','H') if k!='H' or h for i in range(ng)]
    for i,k in targets:groups[i][k]=[]
    for route in ('top_function','class_method'):
        for turn in range(1 if route=='top_function' else 2):
            for i,k in targets:
                if eligible[route]:groups[i][k].append(eligible[route].pop(0))
    priority={q:i for i,q in enumerate(ordered)}
    leftovers=iter(sorted((x for lst in eligible.values() for x in lst),key=lambda x:priority[x['id']]))
    for i,k in targets:
        g=groups[i][k];g.extend(next(leftovers) for _ in range(SIZES[k]-len(g)))
        g.sort(key=lambda x:R.hashed(f'{SEED}/order/{i}/{k}/{x["id"]}'.encode()))
    m={'fixed':fixed,'skips':dict(skips),'excluded_train':sorted(hard),'eligible_total':n,
       'initial_prompt_checks':{f'G{i+1}':{a:R.hashed(R.canonical(C.messages(g[panel][0],checked_initial())).encode())
                             for a,panel in [('A','selection'),('B','train1'),('C','selection')]} for i,g in enumerate(groups)},
       'groups':[{'id':f'G{i+1}','order':ORDERS[i],'routes':profile_group(g),
                  'recent_exposure':sorted(x['id'] for rr in g.values() for x in rr if x['id'] in recent),
                  'panels':{k:[identity(x) for x in rr] for k,rr in g.items()}} for i,g in enumerate(groups)]}
    S.freeze(mf,m);return E,groups,m


def readonly_ledgers(folder):
    out={}
    for p in sorted(folder.glob('*/requests.sqlite')):
        with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True,timeout=2) as db:
            out[p.parent.name]=dict(db.execute('select status,count(*) from calls group by status'))
    return out


def occupancy():
    ps=subprocess.check_output(['ps','-eo','pid=,stat=,args='],text=True)
    names=('scripts/skill_e2e_compare.py','scripts/stage5_test_eval.py','scripts/skill_overnight.py','scripts/skill_local_night.py','scripts/stage5_live_run.py','scripts/stage5_appsplus_prod.py','scripts/skill_nonempty_night.py')
    return [int(p) for l in ps.splitlines() if len(xs:=l.split(None,2))==3
            for p,st,cmd in [xs] if int(p)!=os.getpid() and not st.startswith('Z') and re.match(r'\S*python(?:[\d.]+)?\s',cmd) and any(x in cmd for x in names)]


def old_status():
    lock=OLD/'supervisor.lock'; x=lock.stat(); lock_id=f'{os.major(x.st_dev):02x}:{os.minor(x.st_dev):02x}:{x.st_ino}'
    holders=[ln.split()[4] for ln in Path('/proc/locks').read_text().splitlines() if lock_id in ln.split()]
    # Some shared filesystems do not expose flock in /proc/locks from this namespace.
    owners=[]
    for pid in occupancy():
        for fd in Path(f'/proc/{pid}/fd').glob('*'):
            try:
                if fd.readlink()==lock:owners.append(pid)
            except (FileNotFoundError,PermissionError):pass
    if owners and not holders:holders=[str(p) for p in sorted(set(owners))]
    status={'lock_holders':holders,'finished':[p.parent.name for p in OLD.glob('*/finished.json')],
            'ledger_counts':readonly_ledgers(OLD),'summary_exists':(OLD/'summary.json').is_file(),
            'status': S.load(OLD/'status.json') if (OLD/'status.json').is_file() else {}}
    return status


class Ledger(Q.Ledger):
    def __init__(self,folder,transport,phase,gate):
        super().__init__(folder,transport,budget=CAPS[phase][0],reserve=CAPS[phase][1]);self.gate=gate
        # Never resume online work from a ledger with a previously ambiguous reservation.
        with self.open() as j:
            if j.db.execute("SELECT 1 FROM calls WHERE status='reserved' LIMIT 1").fetchone():
                raise R.StopRun(f'ambiguous reservation in {folder.name}; isolated, not resent')
    def call(self,key,role,messages):
        if self.fatal.is_set():raise R.StopRun('ledger stopped after infrastructure or cap')
        body={'model':Q.MODEL,'temperature':0.0,'max_tokens':Q.CAPS[role],'stream':True,
              'chat_template_kwargs':{'enable_thinking':False},'messages':messages}
        req={'route':Q.ROUTE,'role':role,'body':body}
        if len(R.canonical(req).encode())>MAX_BYTES[role]:
            self.fatal.set();raise R.StopRun(f'{role} payload exceeds frozen encoded size at {key}')
        return super().call(key,role,messages)
    def stats(self,upto=None):
        result={'statuses':Counter(),'roles':Counter(),'usage':Counter(),'reserved_tokens':0,'infra':0,'length':0,'calls':0}
        with self.lock,self.open() as j:
            for key,req,res,st,n in j.db.execute('select id,request,response,status,reserved_tokens from calls'):
                if upto is not None:
                    step=re.search(r'(?:^|/)steps/step_(\d+)/',key)
                    if step and int(step[1])>upto:continue
                    if key.startswith('final_selection_eval/'):continue
                x=json.loads(res) if res else {};result['calls']+=1;result['statuses'][st]+=1
                result['roles'][json.loads(req)['role']]+=1;result['reserved_tokens']+=n
                result['infra']+=bool(x.get('infra'));result['length']+=x.get('finish_reason')=='length'
                for k,v in (x.get('usage') or {}).items():
                    if type(v) is int:result['usage'][k]+=v
        return result
    def round_view(self,i):
        class View:
            def stats(_):return self.stats(i)
        return View()


def run_arm(E,folder,name,g,s0,transport,gate):
    f=folder/name
    if (f/'finished.json').exists():return S.load(f/'finished.json')
    f.mkdir(exist_ok=True); started=f/'started.json'
    if not started.exists():S.freeze(started,{'ts':time.time(),'arm':name,'initial':HASH})
    j=Ledger(f,transport,'optimization',gate);roll=N.ContractRollouts(E,j.solver)
    batches=[g[f'train{i}'] for i in range(1,5)]; panel=g['selection']
    if name=='A': text,hist=A.native(f,batches,panel,INITIAL,roll,j)
    elif name=='B':text,hist=A.minimal(f,batches,panel,g['confirm'],s0,roll,j)
    else:text,hist=A.original(f,batches,panel,s0,roll,j)
    if len(hist)!=4 or hist[0]['parent']!=s0:raise R.StopRun(f'{name} wrong initial text or incomplete rounds')
    d={'text':text,'rounds':hist,'profile':Q.profile(text),'budget':j.stats(),'elapsed_s':time.time()-S.load(started)['ts']}
    S.freeze(f/'finished.json',d);return d


def evaluate(E,folder,panels,texts,transport,gate,phase):
    if (folder/'finished.json').is_file():return S.load(folder/'finished.json')
    j=Ledger(folder,transport,phase,gate); output=[]; start=time.time()
    names=list(texts); counter=0
    def one(job):
        b,it,k,members,payload=job
        key=f'{b}/rep{k}/q{it["id"]}/'+R.hashed(R.canonical(payload).encode())
        sy,u=payload
        try:
            rr=j.solver(key,it['id'],sy,u);v=C.grade(E,it,rr)
            if v['error_type'] in ('infra_jail','infra_contract') or rr.get('infra')=='response_identity':j.fatal.set()
            data={a:v[a] for a in ('hard','case_status','error_type','finish_reason')}
        except R.StopRun as exc:data={'hard':None,'error_type':str(exc)}
        return b,it['id'],it['task_type'],k,members,key,data
    jobs=[]
    for b,items in panels.items():
        for it in items:
            for k in range(2):
                groups={};shift=counter%len(names); seq=names[shift:]+names[:shift]
                if (counter//len(names))%2:seq=seq[::-1]
                counter+=1
                for a in seq:groups.setdefault(C.messages(it,texts[a]),[]).append(a)
                jobs.extend((b,it,k,arms,payload) for payload,arms in groups.items())
    with ThreadPoolExecutor(max_workers=8) as pool:
        for b in panels:
            for b,q,t,k,n,key,row in pool.map(one,[x for x in jobs if x[0]==b]):
                output.append({'batch':b,'id':q,'route':t,'repeat':k,'arms':n,'receipt':key+'/'+f'q{q}',**row})
    d={'rows':output,'budget':j.stats(),'elapsed_s':time.time()-start,'complete':all(x['hard'] is not None for x in output)}
    S.freeze(folder/'finished.json',d);return d


def diagnosis(E,folder,g,s0,finished,transport,gate):
    h=folder/'diagnosis';h.mkdir(exist_ok=True);plan=h/'plan.json'
    if plan.exists(): spec=S.load(plan)
    else:
        c=next((r for r in finished['C']['rounds'] if len({x['id'] for x in r['merge_entries']})>=2),None)
        if c:
            source=min(c['merge_entries'],key=lambda x:R.hashed(x['id'].encode()))
            if not c['experience_pool'].strip() or c['candidate']==c['parent']:
                spec={'status':'not_isolatable','round':c['round']}
            else:spec={'kind':'sources','round':c['round'],'single':source,'all_sources':c['merge_entries'],
                       'previous_pool':c['previous_pool'],'all_candidate':c['candidate']}
        else:
            spec={'status':'no_legal_gate_reject'}
            for i in range(4):
                found=False
                for a in 'ABC':
                    r=finished[a]['rounds'][i]
                    if r['legal'] and not r['accepted'] and ('selection' in r or 'selection_hard' in r):
                        spec={'kind':'rejected','arm':a,'round':i+1,'texts':{'rejected':r['candidate'],
                              'gate_reference':r.get('reference',r['parent']) if r.get('reason')!='confirmation_nonpositive' else r['parent'],
                              'final':finished[a]['text']}};found=True;break
                if found:break
        S.freeze(plan,spec)
    if 'status' in spec:return spec
    if spec['kind']=='sources':
        # Separate folder only for checkpoints; same 148/4.8M shared diagnostic ledger.
        j=Ledger(h,transport,'H',gate); state={'round':'H','item':'single','editor':0}
        fn=A.original_functions(j,state); pool=fn['merge_experiences']([spec['single']['text']],spec['previous_pool']); single=fn['compose_global_skill'](s0,pool)
        if j.fatal.is_set() or not pool.strip():raise R.StopRun('H source-count isolation failed')
        texts={'S0':s0,'all_sources':spec['all_candidate'],'single_source':single}
    else:texts=spec['texts']
    S.freeze(h/'texts.json',{'texts':texts,'hashes':{a:Q.profile(t)['sha256'] for a,t in texts.items()}})
    return evaluate(E,h,{'H':g['H']},texts,transport,gate,'H')


class State:
    def __init__(self,root,old,report):
        self.root=root;self.old=old;self.report=report;self.guard=threading.RLock()
        self.data={'pid':os.getpid(),'next':'G1/A','status':'preparing','T0':stamp(T0),'handoff':stamp(DEADLINE)}
    def beat(self,**fields):
        with self.guard:
            self.data.update(fields,updated=stamp());dump(self.root/'status.json',self.data)
    def event(self,**fields):
        self.beat(**fields); print(stamp(),self.data['status'],self.data.get('next'),self.data.get('reason',''),flush=True)
    def render(self):
        with self.guard:Report.render(self.root,self.old(),self.data.copy(),self.report)


def dispatch(E,groups,manifest,transport,gate,state,root=OUT,*,clock=time.time):
    s0=checked_initial(); scores={}; durations=[]; throughput=[]
    for gi,g in enumerate(groups,1):
        gf=root/f'G{gi}'; done=gf/'completed.json'; started=gf/'started.json'
        if done.is_file():
            marker=S.load(done);durations.append(marker['elapsed_s']);throughput.append(marker['development_s']); continue
        if not started.exists():
            if clock()>=CUTOFF:break
            if gi==3 and (len(durations)<2 or clock()+1.25*max(durations)>DEADLINE):break
            gf.mkdir(exist_ok=True); S.freeze(started,{'ts':clock(),'id':f'nonempty-{STAMP}-G{gi}','order':ORDERS[gi-1]})
        status={}; scores[gi]=status
        for a in ORDERS[gi-1]:
            failed=gf/a/'blocked.json'
            state.event(status='queued',next=f'G{gi}/{a}',reason=''); f=gf/a;f.mkdir(exist_ok=True)
            if failed.exists():status[a]=S.load(failed);continue
            try:status[a]=run_arm(E,gf,a,g,s0,transport,gate)
            except (R.StopRun,RuntimeError) as ex:
                status[a]={'blocked':str(ex)};S.freeze(failed,status[a]);state.event(status='blocked_arm',next=f'G{gi}/{a}',reason=str(ex))
                if any(s in str(ex) for s in ('origin mismatch','identity mismatch','infrastructure or cap','case/interface drift','frozen runtime drift')):raise
                counts=readonly_ledgers(gf).get(a,{})
                if counts.get('receipt'):
                    with sqlite3.connect((f/'requests.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
                        if db.execute("SELECT 1 FROM calls WHERE json_extract(response,'$.infra')='response_identity' LIMIT 1").fetchone():raise
        if {'A','B','C'}=={a for a,d in status.items() if 'text' in d}:
            state.event(status='queued',next=f'G{gi}/D1,D2',reason=''); texts={'S0':s0,**{a:status[a]['text'] for a in 'ABC'}}
            dev=evaluate(E,gf/'development',{'D1':g['D1'],'D2':g['D2']},texts,transport,gate,'development')
            marker={'elapsed_s':clock()-S.load(started)['ts'],'development_s':dev['elapsed_s'],'complete':dev['complete']}
            S.freeze(done,marker)
            if marker['complete']:durations.append(marker['elapsed_s']);throughput.append(marker['development_s'])
        state.render()
    for gi,g in enumerate(groups,1):
        gf=root/f'G{gi}';h=gf/'diagnosis'
        if clock()>=CUTOFF or not throughput or clock()+max(900,throughput[-1]*.75+720)>DEADLINE:break
        if 'H' not in g or (h/'finished.json').exists() or (h/'skipped.json').exists():continue
        if not (gf/'completed.json').exists():continue
        h.mkdir(exist_ok=True);state.event(status='queued',next=f'G{gi}/H',reason='');finished={a:S.load(gf/a/'finished.json') for a in 'ABC'}
        try:
            d=diagnosis(E,gf,g,s0,finished,transport,gate)
            if 'status' in d:S.freeze(h/'skipped.json',d)
        except (R.StopRun,RuntimeError) as exc:
            S.freeze(h/'skipped.json',{'status':'blocked','reason':str(exc)});state.event(status='blocked_H',next=f'G{gi}/H',reason=str(exc))
        state.render()
    state.event(status='queue_exhausted',next='none',reason='frozen eligible tasks exhausted or time window closed')
    state.render()


STAMP='20261222'
CMD='PYTHONPATH=/data/zhuldz/lunwen lunwen/bin/python -u scripts/skill_nonempty_night.py --execute'


def wait_for_capacity(state):
    while True:
        if time.time()>=CUTOFF:return False
        pids=occupancy(); old=old_status(); lock=old['lock_holders']
        if not pids and not lock:
            if any(v.get('reserved',0) for v in old['ledger_counts'].values()):
                # Cloud execution may still be inflight after a locally interrupted stream.
                state.event(status='waiting_resource',next='G1/A',reason='old pilot has unverified reserved slots; do not overlap')
            else:return True
        else:state.event(status='waiting_resource',next='G1/A',reason=f'known local GLM jobs {pids}, old lock {lock}; shared headroom not established')
        state.render();time.sleep(600)


def main():
    parser=argparse.ArgumentParser(description=__doc__); modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare',action='store_true');modes.add_argument('--execute',action='store_true');args=parser.parse_args()
    OUT.mkdir(mode=0o700,exist_ok=True)
    with R.locked(OUT/'supervisor'):
        state=State(OUT,old_status,OUT/'NIGHT_REPORT.md'); state.event(status='preparing',reason='offline freeze/identity checks')
        E,groups,m=prepare();state.beat(manifest=str(OUT/'manifest.json'),command=CMD,groups=len(groups));print([g['routes'] for g in m['groups']],flush=True)
        if args.prepare:
            state.event(status='waiting_permission',reason='offline freeze complete; execute only after required permissions and shared headroom');state.render();return
        accepted=OUT/'offline_acceptance.json'
        acceptance={'manifest_sha256':pin(OUT/'manifest.json'),'suites':['test_skill*contract.py','test_skill_nonempty_night.py']}
        if not accepted.exists():
            import sys
            with (OUT/'offline_acceptance.log').open('w') as log:
                for suite in acceptance['suites']:
                    subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'scripts'),'-p',suite],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            S.freeze(accepted,acceptance)
        elif S.load(accepted)!=acceptance:raise R.StopRun('offline acceptance does not match frozen manifest')
        state.event(status='offline_accepted',reason='both zero-network suites passed')
        if not wait_for_capacity(state):
            state.event(status='handoff',reason='no verified resources before cutoff');state.render();return
        S.freeze(OUT/'native_imports.json',live_import())
        transport=Q.make_transport();gate=threading.BoundedSemaphore(8); stop=threading.Event(); count=0; Lock=threading.Lock()
        def notify(key,request):
            nonlocal count
            with Lock:
                count+=1
                if count==1:state.event(status='dispatched',reason='first HTTP request sending')
            rr=transport(key,request)
            if count<=8 and rr.get('model')==Q.MODEL:state.beat(first_valid_model_receipt=True)
            return rr
        def heartbeat():
            while not stop.wait(60):
                now=time.time(); last=datetime.fromisoformat(state.data['updated']).timestamp()
                if now>=DEADLINE and not (OUT/'handoff.json').exists():
                    state.beat(crosses_handoff=True);S.freeze(OUT/'handoff.json',state.data.copy()); state.render()
                elif now-last>=540:state.beat()
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        try:dispatch(E,groups,m,notify,gate,state)
        except Exception as exc:
            state.event(status='blocked',reason=f'{type(exc).__name__}: {exc}');state.render();raise
        finally:stop.set();thread.join()


if __name__=='__main__':main()

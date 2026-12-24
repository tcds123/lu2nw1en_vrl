#!/usr/bin/env python3
"""Historical APPS-Plus wrapper factorial, with immutable Train-only receipt identities."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
import argparse
import ast
import json
import sqlite3
import threading
import time

import numpy as np
import skill_historical_initialization_control as I

H, P, R, L, S, N, ROOT = I.H, I.P, I.R, I.L, I.S, I.N, I.ROOT
OUT = ROOT/'outputs/skill_overnight_20261221'
LOCK = ROOT/'outputs/skill_overnight_20261221'
ARMS = ('s0', 'initial', 'step15')
MODELS = tuple(H.ROUTES)
WRAPPERS = ('new', 'legacy')
NATIVE_SUFFIX = ('## Instruction\nWrite a complete, self-contained Python program that reads from stdin '
                 'and writes to stdout. Solve the problem for arbitrary inputs that satisfy '
                 'the constraints. Do NOT read from any file. Do NOT use a main guard is '
                 'optional, but the program must run top-to-bottom. Output the solution '
                 'inside a single ```python ... ``` code block.')

def pin(p):
    return R.hashed(p.read_bytes())


def setup():
    m, rows, new, judge = I.setup()
    legacy = (H.ASSETS/'appsplus_historical_template.md').read_text()
    skills = {'s0':'', 'initial':I.PILOT.read_text(), 'step15':(H.ASSETS/'glm_best.md').read_text(),
              'step8':(H.ASSETS/'pro_best.md').read_text()}
    native_source = H.TEMPLATE.parent.parent/'rollout.py'
    tree = ast.parse(native_source.read_text())
    fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_build_user')
    content = fn.body[0].value
    expected = ast.parse('f"## Problem\\n{item[\'question\']}\\n\\n" '+repr(NATIVE_SUFFIX),mode='eval').body
    if ast.dump(content)!=ast.dump(expected):
        raise R.StopRun('native user prompt drift')
    keys=('r3_contract','sandbox','native_extract','truncate','oracle','jail_python','jail_nonet','journal','transport')
    sources=P.sources()
    inputs={k:pin(sources[k]) for k in keys} | {'entry':pin(Path(__file__)), 'native_builder':pin(native_source),
          'train':m['train_sha256'], 'assets':m['assets_sha256'], 'archived_control':pin(I.ORIGINAL/'manifest.json'),
          'archived_initial':pin(I.EXTRA/'manifest.json'), 'followup':pin(Path(__file__).with_name('skill_overnight_followup.py'))}
    return m, rows, new, legacy, judge, skills, inputs


def body(env, model, wrapper, skill, q, spec):
    _, rows, new, legacy, _, _, _ = env
    item = rows[q]
    if wrapper=='new':
        return H.request(model,new,skill,item,spec)
    if wrapper!='legacy': raise ValueError(wrapper)
    if spec:
        # This is NOT the historical request: only adapt incompatible interface clauses.
        legacy = legacy.replace('stdin/stdout problems','function-call problems').replace(
            'You will receive a competitive-programming problem statement (and possibly a starter function scaffold). Your program must read from standard input and write the answer to standard output. It is checked against hidden test cases: each test feeds a stdin string and compares your stdout to the expected output (trailing whitespace ignored).',
            'You will receive a competitive-programming problem statement and a callable interface. Hidden tests call that interface directly and compare the return value.').replace(
            '- Read all input via `input()` / `sys.stdin`. Write all output via `print()`.',
            '- Implement the named callable and return the result. Do not use stdin/stdout.').replace('the full program','the solution')
        suffix='## Instruction\n'+P.contract_text(spec)+' Write a complete, self-contained Python solution, no file access. Output the solution inside a single ```python ... ``` code block.'
    else:
        suffix=NATIVE_SUFFIX
    req=H.request(model,legacy,skill,item,spec)
    req['messages'][1]['content']=f"## Problem\n{item['question']}\n\n{suffix}"
    return req


def payload(env, model, wrapper, skill, q, spec):
    return {'route':H.ROUTES[model],'role':'solver','body':body(env,model,wrapper,skill,q,spec),
            'skill_sha256':R.hashed(skill.encode())}


def read_receipts(folder):
    seen=set()
    for p in sorted(folder.glob('calls-*.sqlite')):
        with sqlite3.connect(f'file:{p}?mode=ro',uri=True) as db:
            for key,req,resp,status in db.execute('select id,request,response,status from calls'):
                if key in seen or status!='receipt' or not resp:
                    raise R.StopRun(f'incomplete or duplicate archive receipt: {key}')
                seen.add(key)
                yield key,json.loads(req),json.loads(resp)


def measures(E, res):
    code=E.native['extract_code'](res['content']) if isinstance(res.get('content'),str) else ''
    try: tree=ast.parse(code) if code else None
    except SyntaxError: tree=None
    calls=set()
    bulk=None
    if tree:
        bulk=False
        for node in ast.walk(tree):
            if not isinstance(node,ast.Call): continue
            calls.add(ast.unparse(node.func))
            if isinstance(node.func,ast.Attribute) and node.func.attr=='split':
                bulk |= any(isinstance(p,ast.Call) and isinstance(p.func,ast.Attribute) and p.func.attr=='read'
                            and ('stdin' in ast.unparse(p.func) or 'open(0)' in ast.unparse(p.func))
                            for p in ast.walk(node.func.value))
    return {'code_chars':len(code),'code_lines':len(code.splitlines()),'parse_ok':tree is not None,
            'bulk_tokens':bulk,
            'line_reader':bool(set(calls)&{'input','sys.stdin.readline','stdin.readline','sys.stdin.read().splitlines','sys.stdin.buffer.read().splitlines','stdin.read().splitlines'}),
            'stdin_reader':any(k=='input' or 'stdin' in k or k.startswith('open(0)') for k in calls),
            'code_read_no_lines':bool(set(calls)&{'sys.stdin.read','sys.stdin.buffer.read','stdin.read','stdin.buffer.read'}),
            'calls':sorted(calls),
            'finish_reason':res.get('finish_reason'),'usage':res.get('usage'),'latency_s':res.get('_latency_s'),
            'response_label':res.get('model'),'reasoning_nonempty':bool((res.get('reasoning_content') or '').strip())}


def archived(env):
    m,rows,_,_,E,skills,_=env
    specs={e['qid']:(route,e) for route,es in m['panel'].items() for e in es}
    out=[]
    I.original_receipts(m,rows,env[2],E)
    for fold in (I.ORIGINAL,I.EXTRA):
        verdicts=S.load(fold/'verdicts.json')
        by_key={f"{v['model']}/{v['arm']}/{v['rep']}/{v['qid']}":v for v in verdicts}
        if len(by_key)!=len(verdicts): raise R.StopRun('duplicate archived verdict')
        for key,req,res in read_receipts(fold):
            model,arm,rep,q=key.split('/')
            arm={'pilot':'initial','s0':'s0','glm':'step15','pro':'step8'}[arm]
            route,e=specs[q]
            if req!=payload(env,model,'new',skills[arm],q,e['spec']): raise R.StopRun(f'archive identity drift: {key}')
            H.validate_response(req,res)
            v=by_key.pop(key)
            if v['route']!=route or v['finish_reason']!=res.get('finish_reason') or v['usage']!=res.get('usage'):
                raise R.StopRun(f'archive verdict metadata drift: {key}')
            out.append({**v,**measures(E,res),'arm':arm,'wrapper':'new','source':'archive',
                        'receipt_key':key,'receipt_sha256':R.hashed(R.canonical(res).encode())})
        if by_key: raise R.StopRun('archive verdict without receipt')
    if len(out)!=640: raise R.StopRun('expected 640 verified archive rows')
    return out


def estimate(delta):
    if not len(delta): return {'n':0}
    x=np.asarray(delta,dtype=float)
    rng=np.random.default_rng(42)
    d=x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1)
    return {'n':len(x),'pp':float(x.mean()*100),'ci95_pp':(np.quantile(d,[.025,.975])*100).tolist()}


def row_summary(rows):
    usage=Counter()
    for r in rows:
        for k in ('prompt_tokens','completion_tokens','total_tokens'):
            n=(r.get('usage') or {}).get(k)
            if type(n) is int: usage[k]+=n
    scored=[r for r in rows if r['hard'] is not None]
    return {'planned':len(rows),'scored':len(scored),'passes':sum(r['hard'] for r in scored),
            'length':sum(r.get('finish_reason')=='length' for r in rows),
            'reasoning_nonempty':sum(r.get('reasoning_nonempty',False) for r in rows),
            'score_signals':dict(Counter(r['signal'] for r in rows)), 'usage':dict(usage),
            'usage_missing':sum(not r.get('usage') for r in rows),
            'median_code_chars':float(np.median([r['code_chars'] for r in scored])) if scored else None,
            'median_code_lines':float(np.median([r['code_lines'] for r in scored])) if scored else None,
            'bulk_tokens':sum(r.get('bulk_tokens') is True for r in scored),
            'line_reader':sum(r.get('line_reader',False) for r in scored),
            'stdin_reader':sum(r.get('stdin_reader',False) for r in scored),
            'parseable':sum(r.get('parse_ok',False) for r in scored)}


def report(rows, *, contrasts=None):
    idx={(r['model'],r['wrapper'],r['arm'],r['qid'],r['rep']):r['hard'] for r in rows}
    if len(idx)!=len(rows): raise R.StopRun('duplicate comparison slot')
    report={}
    for route in ('all', *sorted({r['route'] for r in rows})):
        ss=[r for r in rows if route in ('all',r['route'])]
        qids=sorted({r['qid'] for r in ss}); by={}
        models=sorted({r['model'] for r in ss}); wrappers=sorted({r['wrapper'] for r in ss})
        mats={}
        for m,w in product(models,wrappers):
            sub=[r for r in ss if (m,w)==(r['model'],r['wrapper'])]
            if not sub: continue
            arms=sorted({r['arm'] for r in sub}); paired={}
            for a,b in (contrasts or [(a,b) for i,a in enumerate(arms) for b in arms[i+1:]]):
                if a not in arms or b not in arms: continue
                d={q:[[idx.get((m,w,z,q,k)) for k in range(2)] for z in (a,b)] for q in qids}
                d={q:(x,y) for q,(x,y) in d.items() if None not in x+y}
                if not d: continue
                x,y=map(list,zip(*d.values()))
                paired[f'{b}-{a}']=H.paired({a:x,b:y},a,b)|{'missing_qids':sorted(set(qids)-d.keys())}
                mats[m,w,a,b]={q:float(np.mean(np.subtract(y,x))) for q,(x,y) in d.items()}
            transition={}
            if set(ARMS)<=set(arms):
                triples=Counter(''.join(map(str,vals)) for q,k in product(qids,range(2))
                                if None not in (vals:=[idx.get((m,w,a,q,k)) for a in ARMS]))
                transition={'patterns_empty_initial_step15':dict(sorted(triples.items())),
                            'initial_harm_restored':triples['101'], 'initial_harm_not_restored':triples['100'],
                            'new_beyond_both':triples['001'], 'better_than_empty_any_initial':triples['001']+triples['011'],
                            'lost_both_passed':triples['110']}
            by[f'{m}/{w}']={'arms':{a:row_summary([r for r in sub if r['arm']==a]) for a in arms},'paired':paired,'transitions':transition}
        effects={}
        for (m,w,a,b),x in mats.items():
            if w=='new' and (y:=mats.get((m,'legacy',a,b))):
                effects[f'legacy-minus-new/{m}/{b}-{a}']=estimate([y[q]-x[q] for q in sorted(x.keys()&y.keys())])
            if m==MODELS[0] and (y:=mats.get((MODELS[1],w,a,b))):
                effects[f'pro-minus-glm/{w}/{b}-{a}']=estimate([y[q]-x[q] for q in sorted(x.keys()&y.keys())])
        for m,a in product(models,sorted({r['arm'] for r in ss})):
            ds={q:([idx.get((m,'new',a,q,k)) for k in range(2)],[idx.get((m,'legacy',a,q,k)) for k in range(2)]) for q in qids}
            ds={q:(x,y) for q,(x,y) in ds.items() if None not in x+y}
            if ds:
                x,y=map(list,zip(*ds.values()))
                effects[f'legacy-minus-new/{m}/{a}']=H.paired({'new':x,'legacy':y},'new','legacy')
        report[route]={'cells':by,'contrasts':effects,'n_planned_questions':len(qids)}
    return report


def jobs(panel, models=MODELS, wrappers=WRAPPERS, arms=ARMS):
    return [(m,w,a,e['qid'],k,e['route'],e['spec']) for e,m,w,a,k in product(panel,models,wrappers,arms,range(2))]


def execute(env, folder, plan, skills, deadline):
    folder.mkdir(exist_ok=True)
    prepared={}
    for job in plan:
        m,w,a,q,k,route,sp=job
        key=f'{m}/{w}/{a}/{q}/{k}'
        if key in prepared: raise R.StopRun('duplicate job key')
        prepared[key]=(job,payload(env,m,w,skills[a],q,sp))
    manifest={'inputs':env[-1], 'deadline':deadline, 'max_new':len(plan),
              'retry_429_global_cap':min(24,(len(plan)+7)//8), 'shards':8,
              'requests':{k:R.hashed(R.canonical(x[1]).encode()) for k,x in prepared.items()}}
    S.freeze(folder/'manifest.json',manifest)
    source=H.yaml.safe_load(L.CRED_FILE.read_text())['providers'] if plan else {}
    transports={}
    for m in sorted({x[0] for x in plan}):
        route=H.ROUTES[m]; p=source.get(m,{})
        if (p.get('model'),str(p.get('base_url','')).rstrip('/'))!=(m,route) or not p.get('api_key'):
            raise R.StopRun(f'internal approved provider mismatch: {m}')
        transports[m]=L.make_transport({'model':m,'base_url':route,'api_key':p['api_key'],'aigc_user':p.get('aigc_user','')},timeout=150)
    E=env[4]; rows=env[1]
    # Independent interleaving of arms, replicates and wrappers. Keep order deterministic on resume.
    ordered=sorted(prepared,key=lambda k:sha256(('order-v1/'+k).encode()).digest())
    fatal=threading.Event(); issues=[]; mux=threading.Lock()
    retry_cap=manifest['retry_429_global_cap']//8
    def worker(slot):
        DB=folder/f'calls-{slot}.sqlite'; DB.touch(mode=0o600,exist_ok=True)
        cohort=ordered[slot::8]
        cfg={'role_caps':{'solver':H.CAP},'max_attempts':max(1,len(cohort)+retry_cap),
             'max_reserved_tokens':(H.CAP+48000)*max(1,len(cohort)+retry_cap),'framing_reserve':1000}
        j=R.Journal(DB,cfg,lambda *_:None)
        result=[]
        try:
            retries=j.db.execute("SELECT count(*) FROM calls WHERE id LIKE '%#429'").fetchone()[0]
            for key in cohort:
                (m,w,a,q,k,route,sp),req=prepared[key]
                def send(kk, pp):
                    try: return transports[m](kk,pp)
                    except L.LiveHttpError as exc: return {'infra':f'HTTP {exc.status}','http_status':exc.status}
                    except (L.LiveTransportError, TimeoutError, OSError): return {'infra':'transport'}
                saved=j.db.execute('SELECT status FROM calls WHERE id=?',(key,)).fetchone()
                info=None
                if (not saved and (fatal.is_set() or time.time()>=deadline)) or (saved and saved[0]=='reserved'):
                    info='ambiguous_reserved' if saved else 'not_sent'
                if info:
                    res={'infra':info}
                else:
                    res=j.call(key,req,send)
                    status=res.get('http_status')
                    if status==429:
                        rkey=key+'#429'
                        prior=j.db.execute('SELECT status FROM calls WHERE id=?',(rkey,)).fetchone()
                        if (prior and prior[0]=='receipt') or (not prior and retries<retry_cap and not fatal.is_set() and time.time()+3<deadline):
                            if not prior:
                                retries+=1
                                time.sleep(3)
                            if prior or (not fatal.is_set() and time.time()<deadline):
                                res=j.call(rkey,req,send)
                    if res.get('http_status') in (400,401,403,404):
                        with mux: issues.append(f'{m}: {res["infra"]}')
                        fatal.set()
                    try: H.validate_response(req,res)
                    except R.StopRun:
                        with mux: issues.append(f'{m}: response identity mismatch')
                        fatal.set();res={**res,'infra':'response_identity'}
                rt=E.trunc(rows[q]['test_code'])
                try:
                    hard,signal,cases=P.judge(E,{**rows[q],'runtime':rt},sp,res)
                except Exception as exc:
                    with mux: issues.append(f'{q}: evaluator {type(exc).__name__}')
                    hard,signal,cases=None,'evaluator_exception',[]
                result.append({'model':m,'wrapper':w,'arm':a,'qid':q,'rep':k,'route':route,
                               'hard':hard,'signal':signal,'cases':cases,'infra':res.get('infra'),
                               'receipt_key':key,**measures(E,res)})
        finally:
            j.db.close()
        return result
    started=time.time()
    with ThreadPoolExecutor(8) as pool:
        result=[v for rr in pool.map(worker,range(8)) for v in rr]
    attempts=Counter(); attempt_usage=Counter()
    for p in sorted(folder.glob('calls-*.sqlite')):
        with sqlite3.connect(f'file:{p}?mode=ro',uri=True) as db:
            for key,status,res in db.execute('select id,status,response from calls'):
                attempts[status]+=1
                if key.endswith('#429'): attempts['retry_429']+=1
                for k,v in ((json.loads(res).get('usage') or {}) if res else {}).items():
                    if type(v) is int: attempt_usage[k]+=v
    meta={'attempts':dict(attempts),'usage':dict(attempt_usage),'elapsed_this_process_s':round(time.time()-started,2),
          'missing':dict(Counter(r['infra'] or r['signal'] for r in result if r['hard'] is None)),
          'issues':sorted(set(issues)), 'fatal':fatal.is_set()}
    N.dump(folder/'verdicts.json',result)
    N.dump(folder/'execution.json',meta)
    return result,meta


def run_stage1(env, old, deadline=None):
    panel=[{**e,'route':'stdin'} for e in env[0]['panel']['stdin']]
    baseline=[r for r in old if r['route']=='stdin' and r['arm'] in ARMS]
    plan=jobs(panel,wrappers=('legacy',))
    if len(baseline)!=288 or len(plan)!=288: raise R.StopRun('factorial coverage mismatch')
    if deadline is None: return
    dest=OUT/'stage1'
    if (dest/'summary.json').exists() and not S.load(dest/'summary.json')['execution']['missing']:
        frozen=S.load(dest/'manifest.json')
        if frozen['inputs']!=env[-1] or frozen['deadline']!=deadline:
            raise R.StopRun('completed stage 1 inputs drift')
        return S.load(dest/'summary.json')
    live,meta=execute(env,dest,plan,env[5],deadline)
    summary={'archive_reused':len(baseline),'execution':meta,'report':report(baseline+live)}
    N.dump(dest/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorized-internal',action='store_true')
    parser.add_argument('--through',choices=('archive','stage1','all'),default='archive')
    args=parser.parse_args()
    if args.through!='archive' and not args.authorized_internal:
        parser.error('live stages require internal authorization')
    OUT.mkdir(mode=0o700,exist_ok=True)
    with R.locked(LOCK/'supervisor'):
        env=setup()
        old=archived(env)
        S.freeze(OUT/'archive_verdicts_v2.json',old)
        S.freeze(OUT/'archive_summary_v2.json',report(old))
        if args.through in ('archive','all'):
            import skill_overnight_followup as F
            panels=F.freeze_panels(env)
            F.freeze_rules(env,old)
            print(f"Frozen mutually exclusive development panels: {len(panels['mechanism'])}+{len(panels['independent'])}",flush=True)
        run_stage1(env,old)
        print('Verified 640 archive receipts; 288 exact reused factorial cells; 288 new planned',flush=True)
        if args.through=='archive': return
        window=OUT/'window.json'
        if not window.exists(): S.freeze(window,{'start_epoch':int(time.time()),'wall_seconds':10*3600,'models':list(MODELS),'max_concurrent':8})
        run=S.load(window)
        deadline=run['start_epoch']+run['wall_seconds']
        status=run_stage1(env,old,deadline)
        print('Stage 1:',status['execution'],flush=True)
        if args.through=='all' and not status['execution']['fatal'] and time.time()<deadline:
            import skill_overnight_followup as F
            F.run(env,old,deadline)

if __name__=='__main__':
    main()

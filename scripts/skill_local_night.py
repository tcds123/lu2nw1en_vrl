"""One-night GLM mechanism replication. Only Bolton Train and historical Val.

Uses pilot prompts, patch checks, evidence, jail, metrics and Stage 5 journals.
One supervisor; shard journals permit concurrent HTTP without sharing SQLite connections.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import ast
import fcntl
import threading
import json
import os
from pathlib import Path
import random
import sqlite3
import time

import skill_local_pilot as P

R, L = P.R, P.L
ROOT = P.ROOT
TRAIN = ROOT/'data/appsplus_seed42_boltonsplit/train/items.json'
V3 = ROOT/'outputs/skill_local_pilot_20261217_live_v3'
SEED = 2026121708
SHARDS = 8


def dump(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)


def clock(ts=None):
    return datetime.fromtimestamp(time.time() if ts is None else ts,timezone.utc).astimezone().isoformat(timespec='seconds')


def v3_result():
    result = V3/'result.json'
    if not result.exists():
        return {'decision':'no final result; do not restart v3'}
    return json.loads(result.read_text())


def reference_stdin(E, code, runtime):
    # APPS-Plus stores some reference solutions as a single uncalled no-arg wrapper.
    # Normalize ONLY reference preflight; never repair generated solutions.
    v=E.stdin(code,runtime)
    if v['hard']!=1:
        try:
            tree=ast.parse(code)
        except SyntaxError:
            return v
        defs=[x for x in tree.body if isinstance(x,ast.FunctionDef)]
        if len(defs)==1 and not defs[0].args.args and not defs[0].args.posonlyargs and all(
                isinstance(x,(ast.Import,ast.ImportFrom,ast.FunctionDef)) for x in tree.body):
            v=E.stdin(code+'\n\n'+defs[0].name+'()\n',runtime)
    return v


def prepare(out, E):
    raw,pins,v3_ids,val,known,roster=P.frozen()
    if TRAIN.resolve()!=TRAIN:
        raise R.StopRun('unsafe Train source')
    train_bytes=TRAIN.read_bytes()
    train={str(it['id']):it for it in json.loads(train_bytes)}
    if train.keys() & roster.keys():
        raise R.StopRun('Train/Val ID overlap')
    pins.update(train=R.hashed(train_bytes),night=R.hashed(Path(__file__).read_bytes()),
                pilot_v3_config=R.hashed((V3/'config.json').read_bytes()))
    config=out/'config.json'
    if config.exists():
        m=json.loads(config.read_text())
        if m['hashes']!=pins:
            raise R.StopRun('night frozen inputs changed')
    else:
        rng=random.Random(SEED)
        shuffled=sorted(train,key=int); rng.shuffle(shuffled)
        diag=[]; hold=[]; dropped=Counter(); routes=Counter()
        specs={}
        for q in shuffled:
            it=train[q]
            try:
                rt=E.trunc(it['test_code']); cases=json.loads(rt)
                if not cases['stdin'] or len(cases['stdin'])!=len(cases['stdout']):
                    raise ValueError('empty or unequal cases')
                r=E.oracle.route(cases['stdin'][0],it['question'],'')
                fn=r['task_type']!='stdin'
                if not fn and any(t in r['tags'] for t in ('ambiguous_list_route','class_sig_but_pipe_io','fncall_meta_with_formatted_io')):
                    dropped['ambiguous_route']+=1
                    continue
                cap=18 if fn else 54
                want_diag=routes[fn]<cap
                if not want_diag and len(hold)>=47:
                    if len(diag)==72: break
                    continue
                spec=None
                if fn:
                    _,entry,params=r['question_sig']
                    spec={'entry_name':entry,'entry_kind':'class_method' if r['task_type']=='fncall_cls' else 'top_function',
                          'params':params}
                    if not entry or not entry.isidentifier() or not params:
                        dropped['invalid_signature']+=1
                        continue
                verdict=E.strict(it['raw_solution'],rt,spec) if spec else reference_stdin(E,it['raw_solution'],rt)
                if verdict['hard']!=1:
                    dropped['reference_not_pass']+=1
                    continue
            except (ValueError,TypeError,KeyError) as e:
                dropped[type(e).__name__]+=1
                continue
            if want_diag:
                routes[fn]+=1; diag.append(q)
            else:
                hold.append(q)
            if spec: specs[q]=spec
            if len(diag)==72 and len(hold)==47: break
        held_val=sorted(val.keys()-set(sum(v3_ids.values(),[])),key=int)
        # Never use the pilot or overnight diagnostic questions for holdout scoring.
        rng.shuffle(held_val)
        initial=hold[:14]+held_val[:14]
        final=hold[14:]+held_val[14:]
        if len(diag)<64 or len(initial)<24 or len(final)<64:
            raise R.StopRun(f'insufficient preflight coverage: diagnostic {len(diag)}, initial {len(initial)}, final {len(final)}')
        now=json.loads((out/'window.json').read_text())['start']
        m={'version':'night-candidate-generation-2','model':L.MODEL,'route':L.BASE_URL,'thinking':False,'seed':SEED,
           'start':now,'deadline':now+9*3600,'diagnosis':diag,'initial':initial,'evaluation':final,
           'eval_val':held_val,'eval_train':hold,'train_specs':specs,'reference_preflight_dropped':dict(dropped),
           'max_groups':8,'skillopt_groups':3,'max_final_groups':3,'sufficiency_trigger_min_groups':2,
           'max_attempts':3600,'max_reserved_tokens':100_000_000,
           'framing_reserve':1000,'request_timeout_s':90,'shards':SHARDS,
           'no_charge':'user confirmed internal AIMP','hashes':pins}
        dump(config,m)
    items={**{q:train[q] for q in m['diagnosis']+m['eval_train']},**{q:val[q] for q in m['eval_val']}}
    specs={**{q:known[q] for q in m['eval_val'] if known.get(q)},**m['train_specs']}
    for q,it in items.items():
        it['runtime']=E.trunc(it['test_code'])
        c=json.loads(it['runtime'])
        if not c['stdin'] or len(c['stdin'])!=len(c['stdout']):
            raise R.StopRun(f'invalid frozen case pairs {q}')
    return m,raw,items,specs


def get_groups(rows,parent,limit):
    pools=defaultdict(list)
    for r in rows:
        if r['hard']==0:
            pools[r['group'],r['signal']].append(r)
    good=[r for r in rows if r['hard']==1]
    buckets=[p for k,p in sorted(pools.items(),key=lambda x:(-len(x[1]),x[0]))
             if len(p)>=2 and any(w['group']==k[0] for w in good)]
    # Give each failure type one slot first; remaining slots use disjoint chunks.
    groups=[]
    for batch in range(1+(limit-1)):
        for pool in buckets:
            p=pool[batch*4:batch*4+4]
            if len(p)>=2:
                bad,wins=P.neighborhood(p+good,parent)
                if bad: groups.append((bad,wins))
                if len(groups)==limit: return groups
    return groups


class Queue:
    def __init__(self,out,m,E,items,specs):
        self.out,self.m,self.E,self.items,self.specs=out,m,E,items,specs
        creds=L.load_credentials()
        if (creds['base_url'],creds['model'])!=(m['route'],m['model']):
            raise R.StopRun('credential route/model mismatch')
        self.transport=L.make_transport(creds,timeout=m['request_timeout_s'])
        self.width=SHARDS
        self.service_degraded=threading.Event()

    def summary(self):
        totals=Counter(); usage=Counter(); reasoning=0
        for p in sorted(self.out.glob('calls-*.sqlite')):
            with sqlite3.connect(f'file:{p}?mode=ro',uri=True) as c:
                for st,s in c.execute('SELECT status,response FROM calls'):
                    totals['attempts']+=1
                    if not s:
                        totals['ambiguous']+=1
                        continue
                    r=json.loads(s)
                    totals['infra']+=bool(r.get('infra'))
                    u=r.get('usage') or {}
                    totals['usage_missing']+=any(P.token_count(u,k) is None for k in ('prompt_tokens','completion_tokens'))
                    usage.update({k:P.token_count(u,k) or 0 for k in ('prompt_tokens','completion_tokens','total_tokens')})
                    usage['provider_cached_tokens']+=P.token_count(u.get('prompt_tokens_details'),'cached_tokens') or 0
                    reasoning+=bool((r.get('reasoning_content') or '').strip())
        return {'attempts':totals['attempts'],'infra_attempts':totals['infra'],'ambiguous_attempts':totals['ambiguous'],
                'usage_missing':totals['usage_missing'],'reasoning_content_nonempty':reasoning,'usage':dict(usage),
                'wall_s':round(time.time()-self.m['start'],1),'cost_cny':0,
                'infra_attempt_rate':round((totals['infra']+totals['ambiguous'])/max(1,totals['attempts']),4)}

    def call(self,j,key,system,user,skill,role):
        body=P.request_body(self.m['model'],system,user,role=='editor')
        payload={'route':self.m['route'],'role':role,'body':body,'skill_sha256':R.hashed(skill.encode())}
        def send(call_id,p):
            if time.time()+self.m['request_timeout_s']>=self.m['deadline']:
                raise R.StopRun('night deadline reached')
            try:
                return self.transport(call_id,p)
            except L.LiveHttpError as e:
                if e.status in (401,403): raise R.StopRun(f'HTTP {e.status}: authorization failure') from None
                if e.status==429 or 500<=e.status<=599:
                    self.service_degraded.set()
                    return {'infra':f'HTTP {e.status}','retryable':True}
                raise R.StopRun(f'unexpected HTTP {e.status}') from None
            except (L.LiveTransportError,TimeoutError,OSError):
                return {'infra':'network error','retryable':True}
        for i in range(3):
            call_id=f'{key}/a{i+1}'
            saved=j.db.execute('SELECT status FROM calls WHERE id=?',(call_id,)).fetchone()
            if saved and saved[0]!='receipt':
                # A crash can leave ambiguous attempts. Never automatically replay one.
                return {'infra':'ambiguous cached attempt'}
            if not saved and time.time()+self.m['request_timeout_s']>=self.m['deadline']:
                raise R.StopRun('night deadline reached')
            if i and not saved: time.sleep((12,30)[i-1])
            r=j.call(call_id,payload,send)
            if not r.get('infra') and r.get('model')!=self.m['model']:
                raise R.StopRun('provider model mismatch')
            if not r.get('retryable'): return r
        return r

    def batch(self,jobs):
        # Permanent sharding keeps receipt identity stable even if worker count changes.
        work=[[] for _ in range(SHARDS)]
        for job in jobs:
            work[int(R.hashed(job[0].encode())[:8],16)%SHARDS].append(job)
        def process(slot):
            db=self.out/f'calls-{slot}.sqlite'
            with R.locked(db):
                db.touch(mode=0o600,exist_ok=True)
                j=R.Journal(db,{**self.m,'max_attempts':self.m['max_attempts']//SHARDS,
                               'max_reserved_tokens':self.m['max_reserved_tokens']//SHARDS},lambda *_:None)
                rows={}
                try:
                    for key,role,args in work[slot]:
                        if role=='editor':
                            rows[key]=self.call(j,key,*args,role)
                            continue
                        q,text=args; it=self.items[q]; spec=self.specs.get(q)
                        system=P.SHELL.format(contract=P.contract_text(spec),skill=text)
                        res=self.call(j,key,system,it['question'],text,role)
                        artifact='judge/'+key
                        saved=j.db.execute('SELECT value FROM artifacts WHERE id=?',(artifact,)).fetchone()
                        if saved:
                            h,s,c=json.loads(saved[0])
                        else:
                            h,s,c=P.judge(self.E,it,spec,res)
                            if s=='invalid_contract': raise R.StopRun(f'invalid judge contract: {q}')
                            j.artifact(artifact,(h,s,c))
                        rows[key]={'hard':h,'signal':s,'cases':c,'id':q,'group':'function' if spec else 'other'}
                        if key.startswith('diagnosis/'):
                            ans=res.get('content') or ''
                            rows[key].update(question=it['question'],answer=ans,code=self.E.native['extract_code'](ans),spec=spec)
                    return rows
                finally:
                    j.db.close()
        merged={}
        if jobs:
            self.service_degraded.clear()
            with ThreadPoolExecutor(self.width) as ex:
                for part in ex.map(process,[i for i in range(SHARDS) if work[i]]): merged.update(part)
            if self.service_degraded.is_set() or sum((r.get('hard') is None if 'hard' in r else bool(r.get('infra'))) for r in merged.values())>.10*len(merged):
                self.width=max(1,self.width//2)
        return merged


SUFFICIENCY = ('\nFor an existing rule, separate mention from sufficiency: a broad principle that '
               'names the error may still omit an actionable strategy. If the failures share a specific '
               'mechanism and the rule is insufficient, classify as lapse and REPLACE the quoted rule '
               'with one concise instruction that states a trigger, a concrete action, and when it '
               'does not apply. Preserve the original intent. Do not append a duplicate. If the '
               'existing rule is sufficient or the cases do not support a shared strategy, abstain.')


def edits(queue,group,bad,good,parent,raw,applier,*,native_ref=False,refine=False):
    ids_bad={x['id'] for x in bad}; ids_good={x['id'] for x in good}
    common={'Current Skill':parent,'Budget L':1}
    def job(name,system,payload): return (f'editor/{group}/{name}','editor',(system,R.canonical(payload),parent))
    tasks=[job('error',raw['analyst_error'].decode(),{**common,'trajectories':P.evidence(bad)}),
           job('success',raw['analyst_success'].decode(),{**common,'trajectories':P.evidence(good)})] if native_ref else []
    for arm in ('contrast','failure_only'):
        tasks.append(job(arm+('_sufficient' if refine else ''),P.EDITOR+(SUFFICIENCY if refine else ''),
                         {'skill':parent,'failures':P.evidence(bad),'successes':[
            dict(e,success_match=r['match']) for e,r in zip(P.evidence(good),good)] if arm=='contrast' else []}))
    observed=queue.batch(tasks)
    parsed={k.rsplit('/',1)[-1]:P.parse_editor(v.get('content')) if v.get('finish_reason')=='stop' else None
            for k,v in observed.items()}
    patches=[p['patch'] for k in ('error','success') if (p:=parsed.get(k)) and isinstance(p.get('patch'),dict)
             and isinstance(p['patch'].get('edits'),list) and p['patch']['edits']]
    native=None
    if len(patches)==2:
        task=job('merge',raw['merge_final'].decode(),{**common,'failure_group':patches[0],'success_group':patches[1]})
        r=queue.batch([task])[task[0]]
        merge=P.parse_editor(r.get('content')) if r.get('finish_reason')=='stop' else None
        if merge and isinstance(merge.get('edits'),list): native={'patch':{'edits':merge['edits'][:1]}}
    elif len(patches)==1: native={'patch':{'edits':patches[0]['edits'][:1]}}
    elif parsed.get('error') and parsed.get('success'): native={'patch':{'edits':[]}}
    if native_ref: parsed['skillopt']=native
    result={}
    for a in ('contrast','failure_only')+(('skillopt',) if native_ref else ()):
        key=a+('_sufficient' if refine else '')
        proposal=parsed[key]
        text,st=P.apply_candidate(parent,proposal,applier,approach=a,failure_ids=ids_bad,
                                   success_ids=ids_good if a=='contrast' else set())
        result[key]=P.edit_record(parent,text,st,proposal)
        result[key]['editor_infra']=bool(observed.get(f'editor/{group}/{key}',{}).get('infra'))
    return {'group':group,'failure_signal':bad[0]['signal'],'route':bad[0]['group'],'failed_ids':sorted(ids_bad),
            'success_matches':{x['id']:x['match'] for x in good},'edits':result}


def measures(base,cand,group):
    hard=lambda xs:{k:r['hard'] for k,r in xs.items()}
    m=P.paired(hard(base),hard(cand),limit=len(base)); m.pop('accept'); m.pop('regress_cap')
    m['accuracy']=m['child_pass']/m['matched'] if m['matched'] else None
    m['delta_pp']=100*m['net']/m['matched'] if m['matched'] else None
    selected=[k for k,v in base.items() if v['hard']==0 and (v['group'],v['signal'])==(group['route'],group['failure_signal'])]
    m['target_count']=len(selected)
    m['target_rescued']=sum(cand[k]['hard']==1 for k in selected)
    return m


def covered_abstention(edit):
    return (edit['status']=='abstain' and edit['diagnosis']=='lapse' and
            bool(edit['existing_rule_reported']))


def behavior_summary(groups):
    by_arm=defaultdict(Counter); pairs=defaultdict(Counter)
    for g in groups:
        edits=g['edits']
        for a,r in edits.items():
            c=by_arm[a]; c['groups']+=1
            c['abstain']+=r['status']=='abstain'; c['valid_edit']+=r['status']=='edited'
            c['coverage_abstain_proxy']+=covered_abstention(r); c['infra']+=r['editor_infra']
            c['op_'+r['outcome']]+=1; c['literal_duplicate']+=r['literal_duplicate_requested']
        for suffix in ('','_sufficient'):
            if 'contrast'+suffix not in edits: continue
            a,b=(edits[k+suffix] for k in ('contrast','failure_only'))
            c=pairs[suffix or 'original']; c['groups']+=1
            c['usable']+=a['status'] in ('abstain','edited') and b['status'] in ('abstain','edited')
            c['distinct_skill']+=a['sha256']!=b['sha256']
            c['requested_patch_differs']+=(a['proposal'] or {}).get('patch')!=(b['proposal'] or {}).get('patch')
            c['decision_differs']+=(a['status'],a['diagnosis'],a['requested_op'])!=(b['status'],b['diagnosis'],b['requested_op'])
    return {'arms':{a:dict(c) for a,c in by_arm.items()},'joint_vs_failure_only':{k:dict(c) for k,c in pairs.items()}}


def status(out,m,stage,**data):
    dump(out/'summary.json',{'stage':stage,'config':str(out/'config.json'),'start':clock(m['start']),
         'deadline':clock(m['deadline']),'seconds_remaining':max(0,round(m['deadline']-time.time())),**data})
    txt=f"# Skill-Evolver night\n\n- Stage: {stage}\n- Start: {clock(m['start'])}\n- Deadline: {clock(m['deadline'])}\n"
    if 'usage' in data: txt+=f"- Requests logged: {data['usage']['attempts']} / {m['max_attempts']}\n"
    if 'error' in data: txt+=f"- Stop: {data['error']}\n"
    txt+=f"- Resume: `python -u scripts/skill_local_night.py --out {out} --authorized-internal`\n- Detailed state: `summary.json`\n"
    dest=out/'NIGHT_STATUS.md'; tmp=dest.with_suffix('.tmp'); tmp.write_text(txt); tmp.replace(dest)


def execute(out):
    # Wait on the exact live lock, not on PID reuse; do not send anything while pilot is in flight.
    v3fd=os.open(str(V3/'journal.sqlite.lock'),os.O_RDONLY)
    try: fcntl.flock(v3fd,fcntl.LOCK_SH)
    finally: os.close(v3fd)
    replay=P.load_module('night_contract',P.R3/'scripts/replay.py')
    E=replay.Eval(ROOT,replay.Jail(P.S.DEFAULT_JAIL))
    m,raw,items,specs=prepare(out,E)
    q=Queue(out,m,E,items,specs)
    parent=raw['s0'].decode(); sha0=R.hashed(parent.encode())
    v3=v3_result(); v3_small={k:v3[k] for k in ('decision','reason','journal_attempts','usage','wall_s_this_run','screen_s0','review_s0','screen_promoted','contrast_vs_failure_only') if k in v3}
    phases={'v3':v3_small,'diagnosis_n':len(m['diagnosis']),'eval_n':len(m['evaluation'])}
    status(out,m,'diagnosis',usage=q.summary(),**phases)
    try:
        diag=q.batch([(f'diagnosis/{i}','solver',(i,parent)) for i in m['diagnosis']])
        phases['diagnosis_signals']=dict(Counter(r['signal'] for r in diag.values()))
        applier=P.load_module('night_native_patch',P.SK).apply_patch_with_report
        groups=[]
        tasks=get_groups([diag[f'diagnosis/{i}'] for i in m['diagnosis']],parent,m['max_groups'])
        for i,(bad,good) in enumerate(tasks,1):
            groups.append(edits(q,i,bad,good,parent,raw,applier,native_ref=i<=m['skillopt_groups']))
            dump(out/f'group-{i}.json',groups[-1]); phases.update(editor_groups_completed=len(groups),behavior=behavior_summary(groups))
            status(out,m,'editors',usage=q.summary(),**phases)
        covered=sum(any(covered_abstention(a) for a in g['edits'].values()) for g in groups)
        refine=covered>=m['sufficiency_trigger_min_groups']
        phases['sufficiency']={'triggered':refine,'coverage_abstention_groups':covered}
        if refine:
            for g,(bad,good) in zip(groups,tasks):
                r=edits(q,g['group'],bad,good,parent,raw,applier,refine=True)
                g['edits'].update(r['edits']); dump(out/f"group-{g['group']}.json",g)
                phases['behavior']=behavior_summary(groups)
                status(out,m,'sufficiency_editors',usage=q.summary(),**phases)
        if not groups or all(a['sha256']==sha0 for g in groups for a in g['edits'].values()):
            status(out,m,'no_effective_edits',usage=q.summary(),**phases); return
        skills={sha0:parent}
        for g in groups:
            for a in g['edits'].values(): skills[a['sha256']]=a['skill']
        dump(out/'candidates_frozen.json',{'s0':sha0,'skills':skills,
             'arms':{g['group']:{a:r['sha256'] for a,r in g['edits'].items()} for g in groups}})

        def evaluate(stage,ids,selected):
            active=dict.fromkeys([sha0]+[r['sha256'] for g in selected for r in g['edits'].values()])
            rows={s:{} for s in active}
            for i in range(0,len(ids),8):
                block=ids[i:i+8]
                batch=q.batch([(f'eval/{s}/{qid}','solver',(qid,skills[s])) for qid in block for s in active])
                for s in active: rows[s].update({qid:batch[f'eval/{s}/{qid}'] for qid in block})
                dump(out/f'{stage}_per_question.json',rows)
                results=[]
                for g in selected:
                    live={a:rows[r['sha256']] for a,r in g['edits'].items()}
                    comparisons={}
                    for a,b in (('contrast','failure_only'),('contrast_sufficient','failure_only_sufficient'),
                                ('contrast_sufficient','contrast'),('failure_only_sufficient','failure_only')):
                        if a in live and b in live:
                            comparisons[f'{a}_vs_{b}']=P.direct_comparison(rows[sha0],live[a],live[b],g['route'],g['failure_signal'])
                    results.append({'group':g['group'],'signal':g['failure_signal'],'route':g['route'],
                        'arms':{a:{'status':g['edits'][a]['status'],'sha256':g['edits'][a]['sha256'],
                                   **measures(rows[sha0],v,g)} for a,v in live.items()},'comparisons':comparisons})
                phases[stage]={'completed_items':len(rows[sha0]),'expected_items':len(ids),'results':results,
                               's0':measures(rows[sha0],rows[sha0],{'route':None,'failure_signal':None}),
                               'distinct_skills_including_s0':len(active),'concurrency':q.width}
                status(out,m,stage,usage=q.summary(),**phases)
            return results

        initial=evaluate('initial_screen',m['initial'],groups)
        ranked=[]
        for g,r in zip(groups,initial):
            credible=[a['net'] for a in r['arms'].values() if a['status']=='edited' and a['matched']==a['expected']]
            if credible:
                ranked.append((g,max(credible)))
        ranked.sort(key=lambda pair:(-pair[1],pair[0]['group']))
        final=[]; used=set()
        # First select distinct route/failure signatures, then fill by the same frozen ranking.
        for g,_ in ranked:
            target=g['route'],g['failure_signal']
            if target not in used and len(final)<m['max_final_groups']:
                final.append(g); used.add(target)
        for g,_ in ranked:
            if g not in final and len(final)<m['max_final_groups']: final.append(g)
        selection={'groups':[g['group'] for g in final], 'rule':'max complete-pair screen net; diversify route/signal; keep every arm of chosen groups'}
        freeze=out/'final_selection.json'
        if freeze.exists() and json.loads(freeze.read_text())!=selection:
            raise R.StopRun('frozen final selection drift')
        if not freeze.exists(): dump(freeze,selection)
        phases['final_selection']=selection
        status(out,m,'final_selection_frozen',usage=q.summary(),**phases)
        if final: evaluate('final_evaluation',m['evaluation'],final)
        status(out,m,'completed',usage=q.summary(),**phases)
    except (R.StopRun,RuntimeError) as e:
        status(out,m,'stopped',error=str(e),usage=q.summary(),**phases)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--authorized-internal',action='store_true')
    a=p.parse_args(); out=a.out.absolute()
    if not a.authorized_internal or not out.is_relative_to(ROOT/'outputs') or out==ROOT/'outputs' or out.resolve()!=out:
        p.error('requires direct authorization and a non-symlink outputs subdirectory')
    out.mkdir(parents=True,exist_ok=True)
    with R.locked(out/'supervisor'):
        if (out/'summary.json').exists() and json.loads((out/'summary.json').read_text())['stage'] in ('completed','no_effective_edits'):
            print('Night already complete',flush=True); return
        window=out/'window.json'
        if not window.exists(): dump(window,{'start':time.time()})
        start=json.loads(window.read_text())['start']
        if not (out/'summary.json').exists(): status(out,{'start':start,'deadline':start+9*3600},'waiting_for_v3')
        print('Night queue ready; preserving existing v3 requests',flush=True)
        try:
            execute(out)
        except Exception as e:
            state=json.loads((out/'summary.json').read_text())
            if state['stage']!='stopped':
                reduced={k:v for k,v in state.items() if k not in ('stage','config','start','deadline','seconds_remaining','error')}
                cfg=json.loads((out/'config.json').read_text()) if (out/'config.json').exists() else {}
                status(out,{'start':start,'deadline':start+9*3600,'max_attempts':cfg.get('max_attempts',3600)},
                       'stopped',error=f'{type(e).__name__}: {e}',**reduced)
            raise
        print('Night GLM replication finished',flush=True)


if __name__=='__main__': main()

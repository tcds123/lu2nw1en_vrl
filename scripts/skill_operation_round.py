"""GLM Failure-only action vs sufficiency experiment, using existing jail and queue."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import skill_local_night as N
from analyze_skill_local_night import by_q, estimate, transitions

P,R=N.P,N.R
PRIOR=N.ROOT/'outputs/skill_local_night_20261217'
REPORT=N.ROOT/'outputs/skill_local_night_20261217_analysis/report.json'
ARMS=('A_original','B_action','C_sufficiency','D_joint')
CONTRASTS=((ARMS[1],ARMS[0]),(ARMS[2],ARMS[1]),(ARMS[3],ARMS[2]))
ACTION=('\nKeep the original diagnosis definitions and make the diagnosis before selecting an action. '
        'If no change is warranted, return empty edits (including a sufficient rule or no generalizable failure). '
        'For a nonempty patch: gap with no existing rule => append; lapse or conflict with an '
        'existing rule that warrants modification => replace the quoted rule in place. '
        'Never append for a covered rule. Do not use delete. An illegal action is rejected, not repaired.')
JOINT=('\nUse successful cases only to determine applicability boundaries and potential regressions. '
       'Diagnose and support the edit from failures first. Success evidence must not override clear '
       'failure evidence or veto an otherwise justified legal replacement. A success citation is optional.')
SYSTEMS=dict(zip(ARMS,(P.EDITOR,P.EDITOR+ACTION,P.EDITOR+ACTION+N.SUFFICIENCY,
                      P.EDITOR+ACTION+N.SUFFICIENCY+JOINT)))


def verify_prior():
    # All callers use the same supervisor lock during this check. Do not create/modify prior locks.
    import fcntl
    locks=[PRIOR/'supervisor.lock',N.V3/'journal.sqlite.lock']+sorted(PRIOR.glob('calls-*.sqlite.lock'))
    if len(locks)!=10: raise R.StopRun('prior lock files incomplete')
    for path in locks:
        with path.open('rb') as handle: fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
    s=json.loads((PRIOR/'summary.json').read_text()); r=json.loads(REPORT.read_text())
    if s['stage']!='completed' or s['final_evaluation']['completed_items']!=76 or r['s0_matched']!=76:
        raise R.StopRun('prior evaluation/report not complete')


def prepare(out,E):
    raw,pins,v3,val,known,roster=P.frozen()
    old=json.loads((PRIOR/'config.json').read_text())
    prior_ids=set(old['diagnosis']+old['initial']+old['evaluation']+sum(v3.values(),[]))
    if N.TRAIN.resolve()!=N.TRAIN: raise R.StopRun('unsafe Train source')
    train_raw=N.TRAIN.read_bytes(); train={str(x['id']):x for x in json.loads(train_raw)}
    if set(train)&set(roster): raise R.StopRun('Train/Val ID overlap')
    pins.update(entry_ops=R.hashed(Path(__file__).read_bytes()),train=R.hashed(train_raw),
                night=R.hashed(Path(N.__file__).read_bytes()),prior=R.hashed((PRIOR/'config.json').read_bytes()),
                analysis=R.hashed(Path(__file__).with_name('analyze_skill_local_night.py').read_bytes()))
    cp=out/'config.json'
    if cp.exists():
        m=json.loads(cp.read_text())
        if m['hashes']!=pins: raise R.StopRun('frozen config input drift')
    else:
        rng=random.Random(2026121802); order=sorted(set(train)-prior_ids,key=int); rng.shuffle(order)
        d=[]; hold=[]; spec={}; drops=Counter(); routes=Counter()
        for q in order:
            x=train[q]; rt=E.trunc(x['test_code']); tc=json.loads(rt)
            if not tc['stdin'] or len(tc['stdin'])!=len(tc['stdout']): drops['bad_pairs']+=1;continue
            rt_info=E.oracle.route(tc['stdin'][0],x['question'],''); fn=rt_info['task_type']!='stdin'
            if not fn and set(rt_info['tags'])&{'ambiguous_list_route','class_sig_but_pipe_io','fncall_meta_with_formatted_io'}:
                drops['ambiguous_route']+=1;continue
            want=len(d)<96 and (not fn or routes['function']<24)
            if not want and len(hold)>=106: continue
            sp=None
            if fn:
                _,name,params=rt_info['question_sig']
                if not name or not name.isidentifier() or not params: drops['bad_signature']+=1;continue
                sp={'entry_name':name,'params':params,'entry_kind':'class_method' if rt_info['task_type']=='fncall_cls' else 'top_function'}
            ok=E.strict(x['raw_solution'],rt,sp) if sp else N.reference_stdin(E,x['raw_solution'],rt)
            if ok['hard']!=1: drops['reference_not_pass']+=1;continue
            if sp: spec[q]=sp
            if want: d.append(q);routes['function' if fn else 'stdin']+=1
            else: hold.append(q)
            # Stop scanning once enough reference-verified rows are available; no selection on model scores.
            if len(d)==96 and len(hold)>=106: break
        avail=[q for q in sorted(set(val)-prior_ids,key=int)]; rng.shuffle(avail)
        held=hold+avail; rng.shuffle(held)
        if len(d)<64 or len(held)<94: raise R.StopRun('insufficient verified disjoint Train/evaluation coverage')
        now=time.time(); m={'version':'operation-round-1','model':N.L.MODEL,'route':N.L.BASE_URL,'thinking':False,
            'start':now,'deadline':now+9*3600,'diagnosis':d,'initial':held[:28],'evaluation':held[28:106],
            'spec':spec,'hashes':pins,'preflight_dropped':dict(drops),'diagnosis_routes':dict(routes),
            'systems':SYSTEMS,'max_groups':8,'min_groups':6,'max_final_groups':4,'max_attempts':4800,
            'max_reserved_tokens':160_000_000,'framing_reserve':1000,'request_timeout_s':90,'shards':N.SHARDS,
            'no_charge':'user authorized internal GLM','selection':'best complete matched net per group, diversity by observed signal/route/proxy, then group ID; freeze all its arms'}
        N.dump(cp,m)
    items={}
    for q in m['diagnosis']+m['initial']+m['evaluation']:
        x=dict(train[q] if q in train else val[q]);x['runtime']=E.trunc(x['test_code']);items[q]=x
    panels=[set(m[k]) for k in ('diagnosis','initial','evaluation')]
    if set.union(*panels)&prior_ids or any(a&b for i,a in enumerate(panels) for b in panels[i+1:]):
        raise R.StopRun('overlap with prior or current panels')
    return m,raw,items,{**known,**m['spec']}


def proxy(row):
    # Deterministic observed cues, NOT diagnoses; broad-rule/lapse is recorded from editor outputs.
    s=row['signal']; q=row['question']; code=row.get('code','')
    if s in ('timeout','truncated') or 'MemoryError' in s: return 'complexity_or_budget'
    if 'IndexError' in s or 'ZeroDivisionError' in s: return 'boundary_runtime'
    if 'ValueError' in s or 'EOFError' in s: return 'parse_runtime'
    if s!='mismatch': return s
    if re.search(r'\b(?:YES|NO|precision|decimals?|space-separated)\b',q) and re.search(r'print\s*\(',code): return 'format_sensitive_mismatch'
    if len(row['cases'])>1 and 'pass' in row['cases']: return 'mixed_case_mismatch'
    if re.search(r'\b(?:sample|example)\b',q,re.I): return 'sample_present_mismatch'
    return 'other_mismatch'


def make_groups(rows,parent,limit):
    good=[r for r in rows if r['hard']==1]; bad=[r for r in rows if r['hard']==0]; pools=defaultdict(list)
    for r in bad: pools[r['group'],r['signal'],proxy(r)].append(r)
    buckets=sorted(pools.items(),key=lambda z:(-len(z[1]),z[0])); groups=[]; used=set()
    def add(pool,label):
        pool=[b for b in pool if b['id'] not in used]
        x,y=P.neighborhood(pool[:4]+good,parent)
        if len(x)>=2:
            groups.append((label,x,y));used.update(b['id'] for b in x)
    for label,pool in buckets:
        add(pool,label)
        if len(groups)>=limit: return groups
    # If signatures are sparse, split recurrent same-route signals into independent failure sets.
    coarse=defaultdict(list)
    for r in bad: coarse[r['group'],r['signal'],'recurrent_signal'].append(r)
    for _ in range(limit):
        for label,pool in sorted(coarse.items(),key=lambda z:(-len(z[1]),z[0])):
            add(pool,label)
            if len(groups)>=limit: return groups
    # Never invent six distinct verified failure causes from broad mismatch labels.
    return groups


def patch(parent,proposal,arm,applier,bad_ids,pass_ids):
    edits=(proposal or {}).get('patch'); edits=edits.get('edits') if isinstance(edits,dict) else None
    if arm!=ARMS[0] and isinstance(edits,list) and len(edits)==1 and isinstance(edits[0],dict):
        op=edits[0].get('op'); diagnosis=proposal.get('diagnosis')
        if not ((diagnosis=='gap' and not proposal.get('existing_rule') and op=='append') or
                (diagnosis in ('lapse','conflict') and op=='replace')):
            return parent,'illegal_action_constraint'
    if arm==ARMS[3]:
        refs=(proposal or {}).get('preserve_ids')
        if isinstance(refs,list) and all(isinstance(q,str) and q in pass_ids for q in refs):
            # Same validation as C; check cited success IDs if provided, without requiring a citation to replace.
            checked={**proposal,'preserve_ids':[]}
        else: checked=proposal
    else: checked=proposal
    return P.apply_candidate(parent,checked,applier,approach='failure_only',failure_ids=bad_ids,success_ids=())


def summarize(groups):
    result={}
    for a in ARMS:
        rs=[g['edits'][a] for g in groups]; n=len(rs)
        c=Counter(x['status'] for x in rs)
        illegal=sum(any(x['status']==s for s in ('illegal_action_constraint','inconsistent_coverage','invalid_op','nonlocal_edit')) for x in rs)
        result[a]={'n':n,'status_counts':dict(c),'illegal_op':illegal,
                   'rates':{'abstain':c['abstain']/n,'valid_edit':c['edited']/n,'illegal_op':illegal/n} if n else {},
                   'requested_ops':dict(Counter(x['requested_op'] for x in rs if x['requested_op'] is not None)),
                   'effective_ops':dict(Counter(x['requested_op'] for x in rs if x['status']=='edited'))}
    return result


def execute(out):
    verify_prior()
    old=N.P.load_module('operation_replay',P.R3/'scripts/replay.py'); E=old.Eval(N.ROOT,old.Jail(P.S.DEFAULT_JAIL))
    m,raw,items,spec=prepare(out,E); q=N.Queue(out,m,E,items,spec); parent=raw['s0'].decode(); sha0=R.hashed(parent.encode())
    phases={}; groups=[]
    def save(stage,**kw):
        N.status(out,m,stage,usage=q.summary(),**phases,**kw)
    try:
        save('diagnosis'); d=q.batch([(f'diagnosis/{i}','solver',(i,parent)) for i in m['diagnosis']]);
        dr=[d[f'diagnosis/{i}'] for i in m['diagnosis']]; N.dump(out/'diagnosis.json',dr)
        tasks=make_groups(dr,parent,m['max_groups']); phases['diagnosis_signals']=dict(Counter(r['signal'] for r in dr)); phases['eligible_groups']=len(tasks)
        phases['min_groups_shortfall']=max(0,m['min_groups']-len(tasks)); phases['distinct_proxy_buckets']=len({z[0] for z in tasks})
        applier=P.load_module('operation_applier',P.SK).apply_patch_with_report
        for i,(label,bad,good) in enumerate(tasks,1):
            jobs=[]; bad_ids={x['id'] for x in bad}; pass_ids={x['id'] for x in good}
            for a in ARMS:
                payload={'skill':parent,'failures':P.evidence(bad),'successes':[]}
                if a==ARMS[3]: payload['successes']=[dict(o,success_match=r['match']) for o,r in zip(P.evidence(good),good)]
                jobs.append((f'editor/{i}/{a}','editor',(m['systems'][a],R.canonical(payload),parent)))
            replies=q.batch(jobs); edits={}
            for a in ARMS:
                r=replies[f'editor/{i}/{a}']; obj=P.parse_editor(r.get('content')) if r.get('finish_reason')=='stop' else None
                text,st=patch(parent,obj,a,applier,bad_ids,pass_ids)
                e=P.edit_record(parent,text,st,obj);e['editor_infra']=bool(r.get('infra'));e['usage']=r.get('usage'); edits[a]=e
            group={'group':i,'route':label[0],'signal':label[1],'proxy':label[2],'failed_ids':sorted(bad_ids),
                   'success_matches':{r['id']:r['match'] for r in good},'edits':edits}
            N.dump(out/f'group-{i}.json',group);groups.append(group)
            phases['generation']=summarize(groups);save('generating_candidates')
        skills={sha0:parent,**{e['sha256']:e['skill'] for g in groups for e in g['edits'].values()}}
        freeze={'s0':sha0,'skills':skills,'groups':groups}
        freeze_file=out/'frozen_candidates.json'
        if freeze_file.exists() and json.loads(freeze_file.read_text())!=freeze: raise R.StopRun('frozen candidates changed')
        if not freeze_file.exists(): N.dump(freeze_file,freeze)
        phases['joint_behavior']=[{'group':g['group'],'different_skill':g['edits'][ARMS[3]]['sha256']!=g['edits'][ARMS[2]]['sha256'],
            'different_action_or_status':any(g['edits'][ARMS[3]][k]!=g['edits'][ARMS[2]][k] for k in ('requested_op','status','diagnosis'))} for g in groups]
        if len(skills)==1: save('no_effective_edits');return

        def evaluate(stage,panel,gs):
            active=list(dict.fromkeys([sha0]+[e['sha256'] for g in gs for e in g['edits'].values()])); scores={s:{} for s in active}
            for j in range(0,len(panel),6):
                jobs=[]
                for i,item in enumerate(panel[j:j+6],j):
                    offset=i%len(active)
                    jobs.extend((f'eval/{s}/{item}','solver',(item,skills[s])) for s in active[offset:]+active[:offset])
                data=q.batch(jobs)
                for s in active: scores[s].update({item:data[f'eval/{s}/{item}'] for item in panel[j:j+6]})
                N.dump(out/f'{stage}_per_question.json',scores)
                phases[stage]={'done':len(scores[sha0]),'expected':len(panel),'skills':len(active)};save(stage)
            stats=analyze(scores,gs,sha0,panel)
            N.dump(out/f'{stage}_report.json',stats); phases[stage]['means']=stats['means'];phases[stage]['contrasts']=stats['contrasts'];return stats

        screen=evaluate('screen',m['initial'],groups)
        ranked=[]
        for g in groups:
            valid=[a['net'] for a in screen['groups'][str(g['group'])]['arms'].values() if a['status']=='edited' and a['matched']==len(m['initial'])]
            if valid: ranked.append((g,max(valid)))
        ranked.sort(key=lambda r:(-r[1],r[0]['group'])); selected=[]; labels=set()
        for g,_ in ranked:
            label=(g['route'],g['signal'],g['proxy'])
            if label not in labels and len(selected)<m['max_final_groups']: selected.append(g);labels.add(label)
        for g,_ in ranked:
            if g not in selected and len(selected)<m['max_final_groups']:selected.append(g)
        selection={'groups':[g['group'] for g in selected],'ranked_screen_nets':[[g['group'],x] for g,x in ranked],'rule':m['selection']}
        f=out/'final_selection.json'
        if f.exists() and json.loads(f.read_text())!=selection: raise R.StopRun('selection changed')
        if not f.exists():N.dump(f,selection)
        phases['selection']=selection;save('selection_frozen')
        if selected: evaluate('final',m['evaluation'],selected)
        save('completed')
    except Exception as e:
        save('stopped',error=f'{type(e).__name__}: {e}');raise


def analyze(scores,groups,sha0,panel):
    hard=lambda sha:{i:scores[sha][i]['hard'] for i in panel}
    base=hard(sha0); n=len(panel); draws=np.random.default_rng(2026121802).integers(0,n,size=(10000,n))
    rows={}; avg=defaultdict(list); means={}; contrasts=defaultdict(list)
    for g in groups:
        arms={}; hs={a:hard(e['sha256']) for a,e in g['edits'].items()}
        for a,e in g['edits'].items():
            d=by_q(hs[a],base); vals=list(d.values()); p=P.paired(base,hs[a],limit=n); p.pop('accept');p.pop('regress_cap')
            arms[a]={**p,'status':e['status'],'op':e['requested_op'],'accuracy':p['child_pass']/p['matched'] if p['matched'] else None,
                     'rescue_ids':[i for i in panel if d[i]==1],'regress_ids':[i for i in panel if d[i]==-1],
                     'per_question_delta':d,'estimate':estimate([vals],draws)}
            avg[a].append(arms[a])
        pairs={}
        for a,b in combinations(ARMS,2):
            pairs[f'{a}_vs_{b}']=transitions(base,hs[a],hs[b])
        local={}
        for a,b in CONTRASTS:
            k=f'{a}_vs_{b}'; d=by_q(hs[a],hs[b]); cs=list(d.values()); contrasts[k].append(cs);local[k]={**estimate([cs],draws),'per_question_delta':d}
        rows[str(g['group'])]={'arms':arms,'transitions':pairs,'contrasts':local,'route':g['route'],'signal':g['signal'],'proxy':g['proxy']}
    for a,rs in avg.items():
        means[a]={**estimate([list(r['per_question_delta'].values()) for r in rs],draws),
                  **{k:float(np.mean([r[k] for r in rs])) if all(r[k] is not None for r in rs) else None for k in ('accuracy','rescue','regress','net')}}
    return {'s0_pass':sum(v==1 for v in base.values()),'s0_matched':sum(v is not None for v in base.values()),'n':n,'groups':rows,
            'means':means,'contrasts':{k:estimate(v,draws) for k,v in contrasts.items()},
            'selection_note':'Final groups were screened, not a random sample. Bootstrap shares question IDs across fixed groups. D-C bundles success evidence and its restricted use; no unqualified causal attribution. Invalid/abstain candidates fall back to common S0.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--authorized-internal',action='store_true')
    a=p.parse_args();out=a.out.absolute()
    if not a.authorized_internal or not out.is_relative_to(N.ROOT/'outputs') or out==N.ROOT/'outputs' or out.resolve()!=out: p.error('authorized output subdirectory required')
    if out in (PRIOR,N.V3) or out.is_relative_to(PRIOR) or out.is_relative_to(N.V3): p.error('no writing into previous runs')
    out.mkdir(exist_ok=True)
    with R.locked(out/'supervisor'):
        s=out/'summary.json'
        if s.exists() and json.loads(s.read_text())['stage'] in ('completed','no_effective_edits'):return
        execute(out)


if __name__=='__main__':main()

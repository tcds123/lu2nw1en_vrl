"""Read-only audit and fixed-matrix GLM resampling; never load reserved item IDs."""
import argparse
from collections import Counter,defaultdict
import fcntl
from itertools import combinations
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
import skill_scope_round as S
from analyze_skill_local_night import estimate

N,P,R=S.N,S.P,S.R
ROOT=N.ROOT
PRIOR=ROOT/'outputs/skill_scope_round_20261218'
ARMS=('S0','P1','P2','P3','P4','T')
MODELS={a:6 if a=='S0' else 4 for a in ARMS}
SEED=2026121805
PINS=(*S.PINS,'entry','transport','journal','night_queue')


def receipts(root,prefix):
    for f in sorted(root.glob('calls-*.sqlite')):
        db=sqlite3.connect(f'file:{f}?mode=ro',uri=True)
        try:
            yield from db.execute("SELECT id,request,response FROM calls WHERE status='receipt' AND id LIKE ?",(prefix+'/%',))
        finally: db.close()


def record(r,key,origin):
    body=r.get('raw') or {}; text=r.get('content')
    return {'key':key,'journal_source':str(origin),'model':r.get('model'),'created':body.get('created') or None,
            'finish_reason':r.get('finish_reason'),'response_sha256':R.hashed(R.canonical(r).encode()),
            'content_sha256':R.hashed(text.encode()) if isinstance(text,str) else None,
            'cached_input_tokens':P.token_count((r.get('usage') or {}).get('prompt_tokens_details'),'cached_tokens'),
            'latency_s':r.get('_latency_s'),'infra':r.get('infra')}


def build(out):
    for lk in [PRIOR/'supervisor.lock',*PRIOR.glob('calls-*.sqlite.lock')]:
        with lk.open('rb') as f: fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
    prior=S.load(PRIOR/'summary.json'); old=S.load(PRIOR/'config.json'); frozen=S.load(PRIOR/'historical_patches.json')
    if prior['stage']!='completed':raise R.StopRun('previous scope experiment incomplete')
    ids=old['new']; selected=set(ids)
    if selected&set(old['stage3_val']) or len(ids)!=112 or len(selected)!=112:raise R.StopRun('invalid fixed panel')
    def row_id(item): return str(item['id'])
    # Scan item IDs first; only deserialize records that belong to the 112 approved IDs.
    # The split is a JSON array, pretty-printed with one item per two-space-indented object.
    if P.VAL.resolve()!=P.VAL: raise R.StopRun('unsafe Val source')
    with P.VAL.open() as f:
        chunks=[]; q=None; items={}
        for line in f:
            if line.startswith('  {'): chunks=[];q=None
            elif line.startswith('    "id":'):
                q=str(json.loads(line.strip().removesuffix(',').split(':',1)[1]));
            if q is None or q in selected:chunks.append(line)
            if line.rstrip() in ('  }','  },') and q in selected:
                item=json.loads(''.join(chunks).rstrip().removesuffix(','));items[row_id(item)]=item
    if set(items)!=selected:raise R.StopRun('streaming Val selector could not read exactly the approved 112 records')
    paths=P.sources(); pins={k:R.hashed(paths[k].read_bytes()) for k in PINS if k!='night_queue'}
    pins['night_queue']=R.hashed(Path(N.__file__).read_bytes());
    if any(old['hashes'].get(k)!=v for k,v in pins.items()):raise R.StopRun('solver or judge inputs drifted')
    wanted={k:old['solver_decode'][k] for k in old['solver_decode']}
    body=lambda s,q:P.request_body(old['model'],P.SHELL.format(contract=P.contract_text(spec.get(q)),skill=s),items[q]['question'],False)
    if wanted!={k:v for k,v in P.request_body(N.L.MODEL,'','',False).items() if k!='messages'} or old['route']!=N.L.BASE_URL:raise R.StopRun('decode drift')
    spec={q:v for q,v in old['new_specs'].items() if q in selected}
    edits={a:frozen['patches'][a] for a in ARMS[1:-1]}; edits.update(S0=frozen['parent'],T=frozen['P1_T']); text={a:r['skill'] for a,r in edits.items()}
    sha={a:R.hashed(s.encode()) for a,s in text.items()};
    if any(edits[a]['sha256']!=h for a,h in sha.items()):raise R.StopRun('skill hash mismatch')
    rows=S.load(PRIOR/'new_scores.json'); source={('S0',0):'S0-a',('S0',1):'S0-b',**{(a,0):a for a in ARMS[1:-1]},('T',0):'P1_T'}
    oldkeys={sha[a]+('/rep-b' if a=='S0' and r==1 else ''):(a,r) for a,r in source}
    meta={}; credited={}
    for key,req,res in receipts(PRIOR,'new'):
        parts=key.split('/'); q=parts[-2]; a,i=oldkeys['/'.join(parts[1:-2])]; request=json.loads(req); response=json.loads(res)
        if q not in selected or request['body']!=body(text[a],q) or request['route']!=old['route'] or response.get('model')!=old['model']:
            raise R.StopRun('incompatible old receipt')
        if response.get('infra') or rows[source[a,i]][q]['hard'] not in (0,1):raise R.StopRun('old receipt lacks valid verdict')
        k=f'{a}/{i}/{q}';
        if k in credited:raise R.StopRun('duplicate old receipt')
        credited[k]=rows[source[a,i]][q];meta[k]=record(response,key,PRIOR)
    if len(credited)!=7*len(ids):raise R.StopRun('missing compatible credited receipts')
    rawmat={a:[[credited[f'{a}/{i}/{q}']['hard'] for q in ids] for i in range(2 if a=='S0' else 1)] for a in ARMS}
    strata=regions(np.array(rawmat['S0'][0]),np.array(rawmat['S0'][1])); strat={a:region_counts(np.array(v[0]),strata) for a,v in rawmat.items()}
    strat['S0-a']=strat.pop('S0'); strat['S0-b']=region_counts(np.array(rawmat['S0'][1]),strata)
    if [strat['P1'][k]['pass'] for k in ('11','10','01','00')]!=[66,1,4,4]: raise R.StopRun('P1 region audit disagrees with fixed expected counts')
    matrix={}
    for idx,(root,f) in enumerate(((S.OLD,'final_evaluation_per_question.json'),(S.OPS,'final_per_question.json'))):
        x=S.load(root/f); panel=old['historical_panels'][idx]; cross=S.load(PRIOR/f'cross{idx}_scores.json')
        matrix[str(len(panel))]={a:sum(v['hard']==1 for v in cross['S0' if a=='S0' else a].values()) if a in cross or a=='S0'
            else sum(v['hard']==1 for v in x[sha[a]].values()) if sha[a] in x else None for a in ARMS}
    matrix['112']={a:sum(v[0]) for a,v in rawmat.items()}; matrix['112']['S0-b']=sum(rawmat['S0'][1]);
    S.freeze(out/'offline_audit.json',{'regions':strat,'pass_matrix_null_means_not_run':matrix,'credited_count':len(credited)})
    S.freeze(out/'skills.json',edits)
    S.freeze(out/'credited_responses.json',meta)
    pins.update(runner=R.hashed(Path(__file__).read_bytes()),prior=R.hashed((PRIOR/'config.json').read_bytes()),
                analyze=R.hashed((Path(__file__).parent/'analyze_skill_local_night.py').read_bytes()))
    cp=out/'config.json'
    rubric={'selection':'M1 first repeat; M2 mean; M3 one-sided 95% normal lower bound; M4 mean − .5*positive stable-parent regression − 1*paired SE. Strict positive; ties lexical (P1..P4,T); M0 S0.',
       'A':'same questions; candidate reps 2+2 disjoint; 2+2 disjoint S0 baseline reps and 2 extra S0 strata reps',
       'B':'56 question shared test split, 56 question selection pool; all eval candidate repeats and 4 held-out-of-strata S0 repeats',
       'partitions':500,'seed':SEED,'sizes':[14,28,56],'budget':'independent selection cost 6*n*r; M4 adds 2*n; exact budget <=336 uses floor(336/(6*r+2)) for M4; common eval cost 56*24 on B; shared offline reuse not counted as free for policy'}
    if cp.exists():
        m=S.load(cp)
        if m['hashes']!=pins or m['rubric']!=rubric or m['ids']!=ids:raise R.StopRun('frozen replication config drift')
    else:
        now=time.time();m={'version':'reliability-1','model':old['model'],'route':old['route'],'thinking':False,'decode':wanted,
           'seed_control':'not sent, provider seed control unknown','start':now,'deadline':now+10*3600,'ids':ids,
           'replicates':MODELS,'max_attempts':6500,'max_reserved_tokens':180_000_000,'framing_reserve':1000,
           'request_timeout_s':90,'shards':N.SHARDS,'hashes':pins,'rubric':rubric}
        N.dump(cp,m)
    replay=P.load_module('reliability_judge',P.R3/'scripts/replay.py');E=replay.Eval(ROOT,replay.Jail(P.S.DEFAULT_JAIL))
    for q in ids:items[q]['runtime']=E.trunc(items[q]['test_code'])
    return m,items,spec,credited,text,E


def regions(a,b):return {f'{x}{y}':(a==x)&(b==y) for x,y in ((1,1),(1,0),(0,1),(0,0))}


def region_counts(x,z):return {k:{'n':int(m.sum()),'pass':int((x[m]==1).sum()),'fail':int((x[m]==0).sum())} for k,m in z.items()}


def overlap(mat,meta,ids):
    return {a:{'same_text_identical_response_pairs':sum(meta[f'{a}/{i}/{q}']['content_sha256'] is not None and
                 meta[f'{a}/{i}/{q}']['content_sha256']==meta[f'{a}/{j}/{q}']['content_sha256'] for q in ids for i,j in combinations(range(len(x)),2)),
               'same_text_pairs':len(ids)*len(list(combinations(range(len(x)),2))),
               'same_body_conflicting_verdict':int(sum(meta[f'{a}/{i}/{q}']['content_sha256'] is not None and
                 meta[f'{a}/{i}/{q}']['content_sha256']==meta[f'{a}/{j}/{q}']['content_sha256'] and x[i,k]!=x[j,k]
                 for k,q in enumerate(ids) if np.isfinite(x[:,k]).all() for i,j in combinations(range(len(x)),2))),
               'provider_cache_positive_receipts':sum((meta[f'{a}/{i}/{q}']['cached_input_tokens'] or 0)>0 for i in range(len(x)) for q in ids)} for a,x in mat.items()}


def descriptive(mat,ids):
    n=len(ids); rng=np.random.default_rng(SEED); draws=rng.integers(0,n,size=(10000,n)); base=mat['S0']; by={}; ranks=[]
    strata=regions(base[0],base[1]); placebo=[]
    for i,j in combinations(range(6),2):
        rest=[k for k in range(6) if k not in (i,j)]; z=regions(base[i],base[j]);
        for l in combinations(rest,2):
            r=[k for k in rest if k not in l]; left,right=base[list(l)].mean(0),base[r].mean(0)
            placebo.append({'split':[i,j,list(l),r],'regions':region_report(left,right,z),
                            'estimate':estimate([left-right],draws)})
    for a,x in mat.items():
        mean=x.mean(0); delta=mean-base.mean(0); stable=mean-base[2:].mean(0)
        # Resample generation columns in addition to shared question IDs (separate diagnostic).
        ri=rng.integers(0,len(x),size=(10000,len(x))); rb=rng.integers(0,len(base),size=(10000,len(base)))
        combined=(x[ri].mean(1)-base[rb].mean(1)) if a!='S0' else np.zeros((len(draws),n))
        generation=np.nanmean(combined,1)*100
        two=np.nanmean(np.take_along_axis(combined,draws,axis=1),1)*100
        pair_flips=[float(np.mean(x[i]!=x[j])) for i,j in combinations(range(len(x)),2)]
        wins=(x[:,None,:]>base[None,:,:]).sum((0,1)); losses=(x[:,None,:]<base[None,:,:]).sum((0,1));
        by[a]={'per_repeat_accuracy':x.mean(1).tolist(),'mean_pass_at_1':float(mean.mean()),'flip_rate':float(np.mean(pair_flips)),
               'per_repeat_pair_flip':pair_flips,'delta':estimate([delta],draws),
               'repeat_only_95pp':np.quantile(generation,[.025,.975]).tolist(),
               'question_plus_repeat_95pp':np.quantile(two,[.025,.975]).tolist(),
               'per_q':{q:{'probability':float(mean[i]),'rescue_pairs':int(wins[i]),'regress_pairs':int(losses[i]),
                           'comparison_pairs':len(x)*len(base)} for i,q in enumerate(ids)},
               'persistent_rescues':[q for i,q in enumerate(ids) if mean[i]==1 and base[:,i].mean()==0],
               'persistent_regressions':[q for i,q in enumerate(ids) if mean[i]==0 and base[:,i].mean()==1],
               'stratified':region_report(mean,base[2:].mean(0),strata) if a!='S0' else None,
               'stratified_overall':estimate([stable],draws) if a!='S0' else None}
    for i in range(4):ranks.append({a:float(mat[a][i].mean()) for a in ARMS})
    # Tie-aware Spearman using midranks, no inference over four replicates.
    rank=lambda a:np.array([sum(x<z for x in a)+(sum(x==z for x in a)+1)/2 for z in a])
    rho=[]
    for i,j in combinations(range(4),2):
        x,y=(rank([ranks[k][a] for a in ARMS[1:]]) for k in (i,j));rho.append(float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else None)
    pairwise={f'{a}_vs_{b}':estimate([mat[a].mean(0)-mat[b].mean(0)],draws) for a,b in combinations(ARMS[1:],2)}
    return {'arms':by,'per_repeat_ranking':ranks,'spearman_pairs':rho,'placebo_strata_all_90':placebo,'candidate_pairs':pairwise}


def region_report(x,b,strata):
    return {k:{'n':int(m.sum()),'mean_delta':float((x-b)[m].mean()) if m.any() else None,
               'candidate_pass_probability':float(x[m].mean()) if m.any() else None,
               'parent_pass_probability':float(b[m].mean()) if m.any() else None,
               'extra_stable_regression':float((b-x)[m].mean()) if k=='11' and m.any() else None,
               'extra_stable_rescue':float((x-b)[m].mean()) if k=='00' and m.any() else None,
               'contribution_over_full_panel':float(((x-b)*m).mean())} for k,m in strata.items()}


def replay(mat):
    rng=np.random.default_rng(SEED); base=mat['S0']; ns=base.shape[1]; data=np.stack([mat[a] for a in ARMS[1:]]); log=defaultdict(list)
    def pick(key,x,y,stable,xt,yt,method,cost,evalcost):
        d=x-y; mean=d.mean(-1); se=d.std(-1,ddof=1)/np.sqrt(d.shape[-1]); rd=(np.maximum(0,-(d*stable).mean(-1)) if stable is not None else 0.)
        score=mean if method in ('M1','M2') else mean-1.6448536*se if method=='M3' else mean-.5*rd-se
        ind=int(np.argmax(score)); win=method!='M0' and score[ind]>1e-12
        ev=(xt-yt).mean(-1); val=float(ev[ind]) if win else 0.
        log[key].append((int(win),val,max(0,float(ev.max()))-val,cost,evalcost,ARMS[ind+1] if win else 'S0'))
    for _ in range(500):
        q=rng.permutation(ns); rr=rng.permutation(4); ss=rng.permutation(6); strata=(base[ss[0]]==1)&(base[ss[1]]==1)
        pool,hold=q[:56],q[56:]; held_s=ss[2:]
        # A: Same questions, fully disjoint generation columns within each arm.
        for n in (14,28,56):
            sel=q[:n]; xt=data[:,rr[2:]][:,:,sel].mean(1); yt=base[ss[4:]][:,sel].mean(0)
            for m in ('M0','M1','M2','M3','M4'):
                r=1 if m=='M1' else 2; x=data[:,rr[:r]][:,:,sel].mean(1);y=base[ss[2:2+r]][:,sel].mean(0)
                pick(('A',n,m),x,y,strata[sel],xt,yt,m,0 if m=='M0' else n*(6*r+2*(m=='M4')),n*12)
        # B: Independent question IDs, with one shared held-out set per draw for all strategies.
        xt=data[:,:,hold].mean(1);yt=base[held_s][:,hold].mean(0)
        for n in (14,28,56):
            for m in ('M0','M1','M2','M3','M4'):
                r=1 if m=='M1' else 4; sel=pool[:n];x=data[:,rr[:r]][:,:,sel].mean(1);y=base[held_s[:r]][:,sel].mean(0)
                pick(('B',n,m),x,y,strata[sel],xt,yt,m,0 if m=='M0' else n*(6*r+2*(m=='M4')),56*24)
        for n,r in ((56,1),(28,2),(14,4)):
            for m in ('M2','M3','M4'):
                n0=336//(6*r+2) if m=='M4' else n;sel=pool[:n0]
                pick(('budget',f'{n0}x{r}',m),data[:,rr[:r]][:,:,sel].mean(1),base[held_s[:r]][:,sel].mean(0),
                     strata[sel],xt,yt,m,n0*(6*r+2*(m=='M4')),56*24)
        # Placebo: two baseline and two pseudo-candidate generations, stratified by the other two.
        a,b,c,d=held_s; placebo=np.repeat(base[[c]][:,pool],5,axis=0); pt=np.repeat(base[[d]][:,pool],5,axis=0)
        for m in ('M0','M1','M2','M3','M4'):
            # One unique pseudo-candidate, copied to share the selection function; no artificial five-arm oracle.
            pick(('placebo_A',56,m),placebo,base[a,pool],strata[pool],pt,base[b,pool],m,0 if m=='M0' else (2+2*(m=='M4'))*56,112)
    out={}
    for key,v in log.items():
        wins=[r for r in v if r[0]]; n=len(v);out['/'.join(map(str,key))]={'splits':n,'promote_rate':len(wins)/n,
            'conditional_delta_pp':100*float(np.mean([r[1] for r in wins])) if wins else None,
            'policy_delta_pp':100*float(np.mean([r[1] for r in v])),
            'degraded_fraction_if_promoted':sum(r[1]<0 for r in wins)/len(wins) if wins else None,
            'oracle_gap_pp':100*float(np.mean([r[2] for r in v])),'selection_requests':v[0][3],
            'common_audit_requests':v[0][4],'selected':dict(Counter(r[5] for r in v))}
    return out


def run(out):
    m,items,spec,credited,text,E=build(out); q=N.Queue(out,m,E,items,spec); ids=m['ids']; result=dict(credited)
    def state(stage,**kw):N.dump(out/'summary.json',{'stage':stage,'new_completed':len(result)-len(credited),'expected_new':2128,
                   'start':N.clock(m['start']),'deadline':N.clock(m['deadline']),'usage':q.summary(),**kw})
    try:
        jobs=[]; order=[(a,i) for a in ARMS for i in range(MODELS[a]) if i>=(2 if a=='S0' else 1)]
        for j,item in enumerate(ids):
            offset=(j*7)%len(order)
            jobs.extend((f'{a}/{i}/{item}','solver',(item,text[a])) for a,i in order[offset:]+order[:offset])
        state('request_check')
        for i in range(0,len(jobs),48):
            batch=q.batch(jobs[i:i+48]); result.update(batch);N.dump(out/'matrix.json',result)
            if i==0 and (len(batch)!=48 or any(x['hard'] is None for x in batch.values())):raise R.StopRun('small-batch receipt/judge check failed')
            state('sampling')
        startmeta=S.load(out/'credited_responses.json'); meta=dict(startmeta)
        for a in ARMS:
            for key,req,res in receipts(out,a):
                k=key.rsplit('/',1)[0]; r=json.loads(res)
                if k not in meta or not r.get('infra'):meta[k]=record(r,key,out)
        for job,_,_ in jobs:meta.setdefault(job,{'content_sha256':None,'cached_input_tokens':None,'infra':'ambiguous'})
        N.dump(out/'response_index.json',meta)
        mat={a:np.array([[result[f'{a}/{i}/{t}']['hard'] for t in ids] for i in range(MODELS[a])],dtype=float) for a in ARMS}
        anomalies=overlap(mat,meta,ids); N.dump(out/'receipt_checks.json',anomalies)
        if any(x['same_body_conflicting_verdict'] for x in anomalies.values()):
            raise R.StopRun('identical response text has conflicting verdicts; matrix preserved')
        if not all(np.isfinite(x).all() for x in mat.values()):raise R.StopRun('incomplete scored replication; matrix preserved, no replay')
        N.dump(out/'statistics.json',descriptive(mat,ids)); N.dump(out/'strategies.json',replay(mat));state('completed')
    except Exception as e:state('stopped',error=f'{type(e).__name__}: {e}');raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--authorized-internal',action='store_true');a=p.parse_args();o=a.out.absolute()
    if not a.authorized_internal or o.parent!=ROOT/'outputs' or not o.name.startswith('skill_reliability_round_') or o.resolve()!=o:p.error('authorized dedicated output required')
    o.mkdir(exist_ok=True)
    with R.locked(o/'supervisor'):
        if (o/'summary.json').exists() and S.load(o/'summary.json')['stage']=='completed':return
        run(o)

if __name__=='__main__':main()

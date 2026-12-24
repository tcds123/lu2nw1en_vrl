"""Read-only analysis of frozen Skill-Evolver night results (no model calls)."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

ARMS=('contrast','failure_only','contrast_sufficient','failure_only_sufficient','skillopt')
FACTORS={
    'sufficiency_given_failure_only':('failure_only_sufficient','failure_only'),
    'sufficiency_given_joint':('contrast_sufficient','contrast'),
    'evidence_given_sufficiency':('contrast_sufficient','failure_only_sufficient'),
    'evidence_given_original':('contrast','failure_only'),
}


def read(path):
    return json.loads(path.read_text())


def by_q(a,b):
    return {_id:(a[_id]-b[_id] if a[_id] is not None and b[_id] is not None else None) for _id in b}


def estimate(deltas, draws):
    # All groups use THE SAME resampled question IDs. Group membership is fixed.
    x=np.array(deltas,dtype=float)
    matched=np.isfinite(x)
    values=np.where(matched,x,0)
    n=matched.sum(axis=-1)
    sampled_count=matched[:,draws].sum(axis=-1)
    sampled=np.divide(values[:,draws].sum(axis=-1),sampled_count,
                      out=np.full(sampled_count.shape,np.nan),where=sampled_count!=0)
    valid=np.isfinite(sampled).all(axis=0)
    ci=np.quantile(sampled[:,valid].mean(axis=0)*100,[.025,.975]).tolist() if valid.any() else None
    return {'n_groups':len(x),'n_questions':x.shape[1],'matched_per_group':n.tolist(),
            'delta_pp':float((values.sum(axis=-1)/n).mean()*100) if n.all() else None,
            'bootstrap95_pp':ci,'valid_bootstrap_draws':int(valid.sum())}


def discordances(a,b):
    return {'win':[q for q,d in a.items() if d==1 and b.get(q)==0],
            'loss':[q for q,d in a.items() if d==0 and b.get(q)==1]}


def transitions(parent,a,b):
    sets={k:[] for k in ('both_rescue','only_a_rescue','only_b_rescue','both_regress','only_a_regress','only_b_regress','infra')}
    for q,p in parent.items():
        x,y=a[q],b[q]
        if None in (p,x,y): sets['infra'].append(q); continue
        xa,xb=x!=p,y!=p
        if xa or xb:
            label='both' if xa and xb else 'only_a' if xa else 'only_b'
            sets[label+('_rescue' if p==0 else '_regress')].append(q)
    return sets


def run(root, dest):
    state=read(root/'summary.json'); config=read(root/'config.json'); freeze=read(root/'final_selection.json')
    if state['stage']!='completed' or state.get('final_evaluation',{}).get('completed_items')!=len(config['evaluation']):
        raise ValueError('frozen evaluation not complete; no partial inference')
    skills=read(root/'candidates_frozen.json'); saved=read(root/'final_evaluation_per_question.json')
    qs=config['evaluation']; gids=freeze['groups']; n=len(qs)
    if len(set(qs))!=n: raise ValueError('duplicate evaluation question ids')
    def hard(sha):
        if set(saved[sha])!=set(qs): raise ValueError(f'panel mismatch: {sha}')
        return {q:saved[sha][q]['hard'] for q in qs}
    parent=hard(skills['s0']); draws=np.random.default_rng(20261218).integers(0,n,size=(10000,n))
    groups={}; avg={a:[] for a in ARMS}; factors={a:[] for a in FACTORS}; interaction=[]; ranked=[]
    for gid in gids:
        g=read(root/f'group-{gid}.json'); arows={a:hard(r['sha256']) for a,r in g['edits'].items()}
        arms={}
        for a,row in arows.items():
            record=g['edits'][a]; diff=by_q(row,parent); ds=list(diff.values()); matched=sum(x is not None for x in ds)
            if record['status']!='edited' and record['sha256']!=skills['s0']:
                raise ValueError('invalid fallback')
            pass_count=sum(parent[q] is not None and row[q]==1 for q in qs)
            arm={'status':record['status'],'fallback_s0':record['sha256']==skills['s0'],
                 'accuracy':pass_count/matched if matched else None,'pass':pass_count,'matched':matched,
                 'rescue':[q for q,d in diff.items() if d==1],'regress':[q for q,d in diff.items() if d==-1],
                 'net':sum(x or 0 for x in ds),'uncertainty':estimate([ds],draws),'per_question_delta':diff}
            arms[a]=arm; avg[a].append(arm)
            if matched==n and record['status']=='edited': ranked.append((pass_count,gid,a))
        comp={}; factor_rows={}
        for name,(a,b) in FACTORS.items():
            delta=by_q(arows[a],arows[b]); factor_rows[name]=list(delta.values()); factors[name].append(factor_rows[name]);
            comp[name]={'a':a,'b':b,**estimate([factor_rows[name]],draws),'per_question_delta':delta,
                        **discordances(arows[a],arows[b])}
        left,right=(factor_rows[k] for k in ('evidence_given_sufficiency','evidence_given_original'))
        interaction.append([a-b if a is not None and b is not None else None for a,b in zip(left,right)])
        intersections={f'{a}_vs_{b}':transitions(parent,arows[a],arows[b]) for a,b in combinations(arows,2)}
        groups[gid]={'arms':arms,'mechanisms':comp,'intersections':intersections,'failure_evidence_ids':g['failed_ids'],
                     'success_matches':g['success_matches'],'route':g['route'],'signal':g['failure_signal']}
    means={}
    for a,rows in avg.items():
        if not rows: continue
        means[a]={**estimate([list(r['per_question_delta'].values()) for r in rows],draws),
                  'mean_accuracy':sum(r['accuracy'] for r in rows)/len(rows) if all(r['accuracy'] is not None for r in rows) else None,
                  **{k:sum(len(r[k]) if isinstance(r[k],list) else r[k] for r in rows)/len(rows) for k in ('rescue','regress','net')}}
    rejects=[]
    for file in sorted(root.glob('group-*.json')):
        g=read(file)
        for a in ('contrast','failure_only'):
            e=g['edits'][a]; proposal=e['proposal'] or {}
            if e['status']=='inconsistent_coverage':
                rejects.append({'group':g['group'],'arm':a,'diagnosis':e['diagnosis'],'attempted_op':e['requested_op'],
                                'quoted_rule':e['existing_rule_reported'],'preserve_ids':proposal.get('preserve_ids'),
                                'fallback':'S0','refined_status':g['edits'].get(a+'_sufficient',{}).get('status'),
                                'refined_op':g['edits'].get(a+'_sufficient',{}).get('requested_op')})
    ranked.sort(key=lambda x:(-x[0],x[1],x[2])); best=[]
    for p,gid,a in ranked:
        if p!=ranked[0][0]: break
        g=read(root/f'group-{gid}.json'); e=g['edits'][a]
        best.append({'group':gid,'arm':a,'pass':p,'diff':e['diff'],'skill':e['skill'],'proposal':e['proposal'],
                     'failed_ids':g['failed_ids'],'success_matches':g['success_matches']})
    out={'note':'Conditional on three screened-in groups; identical 76 IDs jointly resampled, groups fixed, 10000 percentile draws; exploratory. SkillOpt means use only groups it ran in.',
         'groups':groups,'means':means,'mechanism_means':{k:estimate(v,draws) for k,v in factors.items()},
         'interaction':estimate(interaction,draws),'rejected_original_patches':rejects,'best_edits':best,
         'behavior':state['behavior'],'usage':state['usage'],'s0_pass':sum(v==1 for v in parent.values()),
         's0_matched':sum(v is not None for v in parent.values()),'selected_groups':gids,
         'candidate_archive':str(root/'candidates_frozen.json')}
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('x') as f: json.dump(out,f,ensure_ascii=False,indent=2);f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('frozen_output',type=Path);p.add_argument('new_report',type=Path)
    a=p.parse_args();run(a.frozen_output,a.new_report)

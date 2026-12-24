"""Prespecified Train-only continuation for skill_overnight.py; no agent or editor calls."""
from collections import Counter
from difflib import unified_diff
from itertools import product
from pathlib import Path
import time

import numpy as np
import skill_overnight as O

H,P,R,S,N,ROOT,OUT=O.H,O.P,O.R,O.S,O.N,O.ROOT,O.OUT
# The strict recent-disjoint pool has only two reference-valid top functions.
QUOTA={'stdin':50,'class_method':13,'top_function':1}
RECENT={
    'skill_local_pilot_20261217_live_v3/config.json':('ids',),
    'skill_local_night_20261217/config.json':('diagnosis','initial','evaluation'),
    'skill_operation_round_20261218/config.json':('diagnosis','initial','evaluation'),
    'skill_scope_round_20261218/config.json':('excluded_ids','new','historical_panels'),
    'skill_reliability_round_20261218/config.json':('ids',),
    'skill_execution_evidence_20261221/repairs.json':('@keys',),
    'skill_single_experience_20261221/config.json':('screen','hold'),
    'skill_single_experience_20261221/editor_plan.json':('@keys',),
    'skill_behavior_audit_20261221/config.json':('held',),
    'skill_behavior_audit_20261221/target_panels.json':('ids','@reference_keys'),
}
HIST={'glm-5.2':'skillopt_appsplus_glm-5.2_20261206_202150',
      'deepseek-v4-pro':'skillopt_appsplus_deepseek-v4-pro_20261203_140259'}


def ids(obj):
    if isinstance(obj, dict): return {q for v in obj.values() for q in ids(v)}
    if isinstance(obj, list): return {q for v in obj for q in ids(v)}
    if type(obj) in (str,int) and str(obj).isdecimal(): return {str(obj)}
    raise R.StopRun('unrecognized recent roster entry')


def freeze_panels(env):
    m,rows,_,_,E,_,pins=env
    seen={e['qid'] for es in m['panel'].values() for e in es}
    pin={'train':pins['train'],'r3_contract':pins['r3_contract'],'truncate':pins['truncate'],
         'oracle':pins['oracle'],'jail_python':pins['jail_python'],'jail_nonet':pins['jail_nonet'],
         'selector':O.pin(Path(__file__)), 'old_panel':pins['archived_control']}
    sources={}
    for rel,keys in RECENT.items():
        p=ROOT/'outputs'/rel
        if p.resolve()!=p: raise R.StopRun('unexpected recent roster path')
        raw=S.load(p)
        def roster(k):
            if k=='@keys': return set(raw)
            if k=='@reference_keys': return {q.rsplit('/',1)[-1] for q in raw['reference_reviews']}
            return ids(raw[k])
        excluded={q for k in keys for q in roster(k)} & rows.keys()
        sources[rel]={'sha256':O.pin(p),'train_ids':len(excluded)}
        seen.update(excluded)
    # Baseline-only source scans and statement-only applicability screens did not score any candidate.
    # Do not pretend the resulting panels are untouched; tag that earlier exposure explicitly.
    baseline_only={}
    for rel,key in (('skill_execution_evidence_20261221/config.json','source'),
                    ('skill_behavior_audit_20261221/config.json','shortlists')):
        p=ROOT/'outputs'/rel
        baseline_only[rel]=(ids(S.load(p)[key]) & rows.keys())-seen
        sources[rel]={'sha256':O.pin(p),'earlier_baseline_or_statement_only':len(baseline_only[rel])}
    f=OUT/'panels.json'
    config={'pins':pin,'sources':sources,'quota':QUOTA,'excluded':sorted(seen),
            'selection':'sha256(overnight-panels-v1/<qid>); first passing reference per route quota; no solver outcomes'}
    if f.exists():
        state=S.load(f)
        if state['config']!=config: raise R.StopRun('frozen roster input drift')
        lists=[state[k] for k in ('mechanism','independent')]
        flat=[e['qid'] for p in lists for e in p]
        if len(set(flat))!=128 or set(flat)&seen or any(dict(Counter(e['route'] for e in p))!=QUOTA for p in lists):
            raise R.StopRun('frozen roster quota/overlap mismatch')
        for es in lists:
            for e in es:
                if R.hashed(E.trunc(rows[e['qid']]['test_code']).encode())!=e['runtime_sha256']:
                    raise R.StopRun('frozen runtime drift')
        return state
    historical={}; coverage={}
    for model,name in HIST.items():
        directory=ROOT/'outputs'/name
        cfg=S.load(directory/'config.json')
        if Path(cfg['split_dir'])!=N.TRAIN.parent.parent or cfg['split_mode']!='split_dir':
            raise R.StopRun('historical split provenance mismatch')
        logs=sorted((directory/'steps').glob('step_*/rollout/results.json'))
        if len(logs)!=20: raise R.StopRun('incomplete historical rollout roster')
        roster={}
        fingerprints={}
        for file in logs:
            fingerprints[str(file.relative_to(ROOT))]=O.pin(file)
            for v in S.load(file):
                q=str(v['id'])
                if q not in rows: raise R.StopRun('historical Train ID not in current Train split')
                roster.setdefault(q,set()).add(R.hashed(v['question'].strip().encode()))
        historical[model]=roster
        coverage[model]={'total_rollout_steps':len(logs),'unique_current_train_ids':len(roster),'actual_id_and_statement':
                         sum(R.hashed(rows[q]['question'].strip().encode()) in fps for q,fps in roster.items()),
                         'files':fingerprints}
    out={k:[] for k in ('mechanism','independent')}; skipped=Counter()
    count={k:Counter() for k in out}
    for q in sorted(set(rows)-seen,key=lambda q:R.hashed(f'overnight-panels-v1/{q}'.encode())):
        sp,err=S.ref(E,rows[q]); route=sp['entry_kind'] if sp else 'stdin'
        if err: skipped[err]+=1;continue
        k=next((k for k in out if count[k][route]<QUOTA[route]),None)
        if k is None: continue
        rt=E.trunc(rows[q]['test_code']); stmt=R.hashed(rows[q]['question'].strip().encode())
        count[k][route]+=1;out[k].append({'qid':q,'spec':sp,'route':route,'runtime_sha256':R.hashed(rt.encode()),
                                         'recent_non_candidate_exposure':[rel for rel,qs in baseline_only.items() if q in qs],
                                         'historical_train':{m:('id+statement' if stmt in h.get(q,()) else 'id_only' if q in h else 'not_observed') for m,h in historical.items()}})
        if all(dict(x)==QUOTA for x in count.values()):break
    if any(dict(x)!=QUOTA for x in count.values()): raise R.StopRun(f'not enough unselected Train by route: {count}')
    state={'config':config,**out,'historical_coverage':coverage,'n_train':len(rows),'preflight_skips':dict(skipped),
           'claim':'Independent of overnight evaluation and disjoint from specified recent rosters; historical Train exposure remains.'}
    S.freeze(f,state)
    return state


INITIAL_BULK='- Parse multi-line / multi-token input robustly:'
STEP_BULK='- **Bulk-read all input at once**'
PLACEBO=("- **Editorial context**: This section is part of a compact reference note. Its heading labels a topic in a "
         "short technical document. The note belongs to a shared set of reference sections. The sections are "
         "organized as a guide, presented in English, with descriptive headings. The title describes the "
         "collection rather than any particular example. This paragraph is commentary and contains no implementation advice.")


def neutral(length):
    # Whitespace stays within the Markdown skill span, not its stripped suffix.
    if length < len(PLACEBO): raise ValueError('placebo needs a longer span')
    return PLACEBO+' '*(length-len(PLACEBO))


def freeze_rules(env, archive):
    old=env[5]
    init=next(x for x in old['initial'].splitlines(keepends=True) if x.startswith(INITIAL_BULK))
    start=old['step15'].index(STEP_BULK); end=old['step15'].index('- **Guard against',start)
    step=old['step15'][start:end]
    if old['initial'].count(init)!=1 or old['step15'].count(step)!=1: raise R.StopRun('non-unique rule anchor')
    place=neutral(len(step.rstrip('\n')))+'\n'
    single='### Input Parsing\n'+step
    fake='### Input Parsing\n'+place
    # H.request strip removes end padding, so make the padding internal with a fixed footer.
    footer='\n<!-- end of reference -->\n'
    single+=footer; fake+=footer
    texts={'initial_delete':old['initial'].replace(init,''),'step15_delete':old['step15'].replace(step,''),
           'step15_mute':old['step15'].replace(step,place),'bulk_add':single,'bulk_placebo':fake}
    parents={'initial_delete':'initial','step15_delete':'step15','step15_mute':'step15','bulk_add':'s0','bulk_placebo':'s0'}
    tokenizer=P.length_tokenizer()
    paired=o_behavior(archive, 'new')
    def change(a,b):
        return ''.join(unified_diff(old[a].splitlines(keepends=True),texts[b].splitlines(keepends=True),a,b))
    def metadata(t):
        return {'chars':len(t.strip()),'bytes':len(t.strip().encode()),'proxy_tokens':len(tokenizer.encode(t.strip()).ids),'sha256':R.hashed(t.encode())}
    artifact={'input_pins':{'selector':O.pin(Path(__file__)),'token_proxy':O.pin(P.TOKEN_PROXY)},
              'mechanism':'Bulk tokenization: observable compliance; faster token parsing might help at scale, but can obscure line boundaries or interact with model deliberation. Starting text and Step15 both encourage it. Statistical association is not mediation.',
              'archive_evidence':paired,'matched_controls':{'bulk_add':'bulk_placebo (same characters and position)',
                   'step15_delete':'step15_mute (also removes directive but restores length); no claim neutral prose is inert',
                   'initial_delete':'unmatched length, exploratory'},
              'texts':{a:{'parent':parents[a],'text':s,'diff':change(parents[a],a),**metadata(s)} for a,s in texts.items()},
              'parents':{a:metadata(t) for a,t in old.items()},
              'threshold_note':'Run intervention only after behavior check; independent review is a deterministic screen/replication, never an automatic claim of significance.'}
    S.freeze(OUT/'rules.json',artifact)
    return artifact


def o_behavior(rows,w):
    out={}
    for m in O.MODELS:
        sub=[x for x in rows if x['model']==m and x['route']=='stdin' and x['wrapper']==w]
        idx={(x['arm'],x['qid'],x['rep']):x for x in sub}
        counts={}
        for arm in sorted({x['arm'] for x in sub}):
            vv=[x for x in sub if x['arm']==arm and x['hard'] is not None]
            counts[arm]={'n':len(vv),'bulk':sum(x['bulk_tokens'] is True for x in vv),'unknown':sum(x['bulk_tokens'] is None for x in vv),
                         'bulk_pass':sum(x['bulk_tokens'] is True and x['hard']==1 for x in vv),
                         'bulk_fail':sum(x['bulk_tokens'] is True and x['hard']==0 for x in vv)}
        pairs=[]
        for x in sub:
            if x['arm']!='initial' or (y:=idx.get(('step15',x['qid'],x['rep']))) is None:continue
            if x['hard'] is None or y['hard'] is None or x['hard']==y['hard']:continue
            pairs.append({'qid':x['qid'],'rep':x['rep'],'initial':[x['hard'],x['bulk_tokens'],x['signal']],
                          'step15':[y['hard'],y['bulk_tokens'],y['signal']]})
        out[m]={'counts':counts,'discordance':pairs}
    return out


EDIT_PAIRS=[('initial','initial_delete'),('step15','step15_delete'),('step15','step15_mute'),('s0','bulk_add'),
            ('s0','bulk_placebo'),('bulk_placebo','bulk_add'),('step15_mute','step15_delete')]


def choose(s2,s3):
    """Single, model-aware edit or wrapper. No automatic skill promotion."""
    proposals=[]
    if s3:
        for m in O.MODELS:
            r=s3['all']['cells'].get(f'{m}/new',{})
            by=r.get('paired',{}); a=r.get('arms',{})
            for edit,parent,controls in [('step15_delete','step15',('step15_mute-step15',)),
                                         ('bulk_add','s0',('bulk_add-bulk_placebo',))]:
                r0=by.get(f'{edit}-{parent}',{})
                rcs=[by.get(c,{}) for c in controls]
                if r0.get('n_qid',0)<56 or any(c.get('n_qid',0)<56 or c.get('delta_pp',0)<=0 for c in rcs):continue
                if min(r0['net_by_rep'])<=0:continue
                b=s3['stdin']['cells'][f'{m}/new']['arms']; bp=b[parent]; bc=b[edit]
                b0=bp['bulk_tokens']/max(1,bp['parseable']); b1=bc['bulk_tokens']/max(1,bc['parseable'])
                if (b1-b0 if edit=='bulk_add' else b0-b1)<.10:continue
                # Only evidence-based candidates. Net/min control lift tie-break is frozen, not stacked gates.
                score=min(r0['delta_pp'], *[x['delta_pp'] for x in rcs])
                proposals.append((score,m,edit,parent,'behavior_measured_edit'))
    if proposals:
        score,m,a,b,why=max(proposals)
        return {'why':why,'target':m,'candidate':a,'parent':b,'score_pp':score}
    interaction=s2['all']['contrasts']
    for m in O.MODELS:
        ix=interaction.get(f'legacy-minus-new/{m}/step15-s0',{})
        if ix.get('n',0)>=56 and (ix['ci95_pp'][0]>0 or ix['ci95_pp'][1]<0):
            return {'why':'wrapper_interaction','target':m,'candidate':'step15','parent':'s0','score_pp':ix['pp']}
    return {'why':'insufficient_discriminating_evidence','next':'preserve baseline; native SkillOpt equal-budget adapter preflight, not another local-edit sweep'}


def run(env,archive,deadline):
    panels=freeze_panels(env); rules=freeze_rules(env,archive)
    s2=OUT/'stage2'; s3=OUT/'stage3'; s4=OUT/'stage4'
    texts=env[5]|{a:o['text'] for a,o in rules['texts'].items()}
    if env[-1].get('followup')!=O.pin(Path(__file__)):raise R.StopRun('follow-up code not pinned')
    def phase(folder,plan,baseline=(),contrasts=None):
        doc=folder/'summary.json'
        if doc.exists() and not S.load(doc)['execution']['missing']:
            return S.load(folder/'verdicts.json'),S.load(doc)
        rr,meta=O.execute(env,folder,plan,texts,deadline)
        summary={'execution':meta,'archive_or_parent_reused':len(baseline),'report':O.report(list(baseline)+rr,contrasts=contrasts)}
        N.dump(doc,summary)
        print(f'{folder.name}: {meta}',flush=True)
        return rr,summary
    panel=panels['mechanism']
    baseline,z2=phase(s2,O.jobs(panel))
    if z2['execution']['fatal'] or time.time()>=deadline:return
    # Known whole-read intervention requires a material parser difference in historical full-skill/empty evidence.
    observed=rules['archive_evidence']
    has_mechanism=any(abs(x['counts']['step15']['bulk']-x['counts']['s0']['bulk'])>=8 for x in observed.values())
    z3=None
    if has_mechanism:
        _,z3=phase(s3,O.jobs(panel,wrappers=('new',),arms=tuple(rules['texts'])),
                   [(r) for r in baseline if r['wrapper']=='new'],contrasts=EDIT_PAIRS)
        if z3['execution']['fatal'] or time.time()>=deadline:return
    selection=choose(z2['report'],z3['report'] if z3 else None)
    # Do not silently exchange candidates after entering the independent panel.
    S.freeze(OUT/'selection.json',selection)
    if selection['why']=='insufficient_discriminating_evidence':return
    target,cand,parent=(selection[k] for k in ('target','candidate','parent'))
    hold=panels['independent']
    if selection['why']=='wrapper_interaction':
        plan=O.jobs(hold,models=(target,),arms=O.ARMS)
    else:
        placebo='step15_mute' if cand=='step15_delete' else 'bulk_placebo'
        target_arms=tuple(dict.fromkeys((cand,parent,placebo,'s0')))
        plan=O.jobs(hold,models=(target,),wrappers=('new',),arms=target_arms)
        neighbor=next(m for m in O.MODELS if m!=target)
        plan+=O.jobs(hold,models=(neighbor,),wrappers=('new',),arms=(cand,parent))
    phase(s4,plan)

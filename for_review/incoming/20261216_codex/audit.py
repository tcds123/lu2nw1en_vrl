"""Run python3 -I incoming/20261216_codex/audit.py from the package root. No writes."""
from pathlib import Path
from collections import Counter
from math import comb
from itertools import combinations
import json, random, hashlib, re

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def exact(w, l):
    return min(1, 2*sum(comb(w+l,i) for i in range(min(w,l)+1))/(1 << (w+l)))

def pp(x):
    return round(100*x, 4)

def summary(d):
    rng = random.Random(42)
    n = len(d)
    b = sorted(sum(rng.choices(d,k=n))/n for _ in range(5000))
    return dict(delta_pp=pp(sum(d)/n),ci95_pp=[pp(b[125]),pp(b[4875])],
                better=sum(x>0 for x in d),worse=sum(x<0 for x in d),n=n)

def hard_pair(x,y):
    ids = x.keys() & y.keys()
    w,l = (sum(x[i]-y[i]==z for i in ids) for z in (1,-1))
    gap = sum(x.values())-sum(y.values())
    return dict(n=len(ids),wins=w,losses=l,delta_pp=pp((w-l)/len(ids)),
                p=exact(w,l), bounds_pp=[pp((gap-(2765-len(y)))/2765),pp((gap+2765-len(x))/2765)])

out = {'sha256':{name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
                 for name in ['README.md','MANIFEST.json','EXPERIMENTS.md','ALGORITHM_MATH.md',
                              'ALGORITHM_APPSPLUS.md','RESEARCH_STATUS.md','SECURITY_NOTES.md']}}
a=Path('results/crossmodel_appsplus')
g=a/'glm-5.2'
p=a/'deepseek-v4-pro/formal_test/_recover_20261214'
arms = {}
raw_caches = {}
for key,base,files in [
    ('GLM',g,dict(routed='routed/arm_skillopt_test_cache.json',skillopt='skillopt_test/arm_skillopt_test_cache.json',
                  soft='soft_test_cache.json',s0='test_s0_cache.json')),
    ('Pro',p,dict(evolved='arm_evolved_test_cache.json',skillopt='arm_skillopt_test_cache.json',s0='test_s0_cache.json'))]:
    z = arms[key] = {}
    for name,file in files.items():
        d=read(base/file)
        assert all(v['agent_ok'] and str(v.get('id',i))==i and v['pass_rate'] is not None for i,v in d.items())
        out.setdefault('no_inner_id',{})[key+'_'+name]=sum('id' not in v for v in d.values())
        raw_caches[key,name]=d
        z[name]={i:int(v['pass_rate']>=1) for i,v in d.items()}
    ids=set.intersection(*(set(v) for v in z.values()))
    out[key]=dict(counts={k:[sum(v.values()),len(v)] for k,v in z.items()},
                  common_n=len(ids),common_pass={k:sum(v[i] for i in ids) for k,v in z.items()},
                  pairs={i+'-'+j:hard_pair(z[i],z[j]) for i,j in combinations(z,2)})
u=set(arms['GLM']['s0'])
assert len(u)==2765 and all(set(x)<=u for d in arms.values() for x in d.values())
joint=set.intersection(*(set(d[k]) for d in arms.values() for k in d if k!='soft'))
out['matched_ids']={'n':len(joint),**{m:{k:sum(x[i] for i in joint) for k,x in d.items() if k!='soft'}
                                     for m,d in arms.items()}}
old=read(a/'glm_soft_vs_routed_paired.json')
out['glm_other_summary']={k:[pp(v['delta']),pp((v['win']-v['loss'])/old['n_common'])]
                          for k,v in old['paired'].items()}
flash=read(a/'flash/flash_baseline/flash_audit.json')['CD_test2765']['sensitivity']
x,y=[flash['arm1_vs_'+k+'|none'] for k in ['s0','skillopt']]
assert x['arm_pass']==y['arm_pass'] and x['n']==y['n']==2765
lo=hi=0
for field,n in [('rescued',x['arm_pass']),('regressed',2765-x['arm_pass'])]:
    c,d=x[field],y[field]
    lo+=abs(c-d)
    hi+=min(c+d,2*n-c-d)
diff=x['base_pass']-y['base_pass']
out['Flash']={'arm1_vs_s0':x,'arm1_vs_skillopt':y,'discordance_bounds':[lo,hi],
              'compatible_p_at_extremes':[exact((b+diff)//2,(b-diff)//2) for b in (lo,hi)]}

m=Path('results/livemath_v32')
s0=read(m/'common_paired/s0_common_k3.json')
common=read(m/'common_paired/SUMMARY.json')['skills']
test=set(s0)
assert len(test)==106
out['shared']={'s0_fractional':sum(0<v<1 for v in s0.values())}
for k in ['k1','k3']:
    z={}
    for name,rec in common.items():
        vals=rec[k]['per_item']
        assert vals.keys()==test
        z[name]={i:round(3*(v+s0[i])) for i,v in vals.items()}
        assert all(abs(3*(v+s0[i])-z[name][i])<.001 for i,v in vals.items())
        assert set(z[name].values()) <= ({0,3} if k=='k1' else {0,1,2,3})
    out['shared'][k]={'successes':{n:sum(vals.values())//(3 if k=='k1' else 1) for n,vals in z.items()},
        'paired':{b+'-'+c:summary([(z[b][i]-z[c][i])/3 for i in sorted(test)])
                  for b,c in [('LEAF2','G1'),('G4','G3'),('LEAF2','G4')]}}
out['L2']={}
paths={s:next(m.glob('midL2_eval_'+s+'/*L2_results.json')) for s in ['G1','G3','LEAF1','LEAF2']}
paths.update(G4=Path('paper_results/livemath_skill_evolution/results/G4_L2_results.json'),
             SkillOpt=m/'skillopt_L2_L3_test_results.json')
hist=Path('archive/20261202/outputs/fullrun_livemath')
paths.update({'Run_'+key.upper():hist/('run_'+key)/'L2_L3_test_results.json' for key in 'abde'})
for name,path in paths.items():
    d=read(path)
    assert d['k']==3 and d['per_item_delta'].keys()==test
    net=sum(round(3*v[0]) for v in d['per_item_delta'].values())
    groups=d['L3']
    parts=[round(groups[k]['mean']*groups[k]['n']*3) for k in ('meta','not_meta')]
    assert net==sum(parts)==round(d['L2']['delta']*318)
    out['L2'][name]=dict(net=net,meta_non=parts,delta_pp=pp(net/318),
                         groups=groups,ci_lower_pp=pp(d['L2']['ci_lower']))
f=Path('results/runF_evolution_tree')
r=f/'formal_run/run_20261209_153855'
t=[v for v in lines(r/'gate_trace.jsonl') if 'cand_hash' in v]
log=read(r/'evolver_log.json')
ids=set(t[0]['per_item_delta'])
assert len(t)==12 and len(ids)==71 and all(v['per_item_delta'].keys()==ids for v in t)
def sections(text):
    chunks=re.split('^## (.+)$',text,flags=re.M)
    return dict(zip(chunks[1::2],map(str.strip,chunks[2::2])))
parent=sections((Path('skills/evolution_tree_blobs')/(log['init_skill_hash']+'.md')).read_text())
archive={x['hash'] for x in read(r/'archive_final.json')}
candidates={}
for v in t:
    child=sections(v['cand_skill_text'])
    assert parent.keys()==child.keys()
    change=[k for k in parent if parent[k]!=child[k]]
    values=[round(3*w[0]) for w in v['per_item_delta'].values()]
    assert abs(sum(values)/213-v['val_delta'])<1e-6
    candidates[v['cand_hash']]=dict(facet=v['facet'],changed=change,archive=v['cand_hash'] in archive,
                                    net=sum(values),positive_ci=v['val_ci']>0,
                                    min_net_drop18=sum(sorted(values)[:53]),max_net_drop18=sum(sorted(values)[-53:]))
sel=read(f/'select_results.json')
out['RunF']=dict(test_overlap=len(ids&test),args_k=log['args']['eval_k'],ops=log['operator_counts'],
                 candidates=candidates,final_active=[x['hash'] for x in read(r/'tree_iter2.json')],
                 select={k:[round(213*v['mean_pass']),round(213*(v['mean_pass']-v['delta_vs_S0']))]
                         for k,v in sel['results'].items()})
cost={}
for k,path in [('B',Path('archive/20261202/outputs/fullrun_livemath/run_b')),
               ('E',Path('archive/20261202/outputs/fullrun_livemath/run_e')),
               ('v3',next(m.glob('runE*/run_data/run_*'))),('F',r)]:
    d=read(path/'budget_ledger.json')
    cost[k]=[d['n_requests'],d['n_budget_exceeded']]
cost['skillopt_eval']=read(paths['SkillOpt'])['budget_final']['n_requests']
out['budget']=cost
rows=lines(next(Path('results/thinking_3arm').glob('v32_s0*/s0_results.jsonl')))
req=read(next(Path('results/thinking_3arm').glob('v32_s0*/requests.jsonl.summary.json')))
out['thinking']={'requests':{k:req[k] for k in ['n_target','n_truncated','ct_total']},
                 'ct_all':sum(v['ct'] for v in rows),'em_all':sum(v['em'] for v in rows),'rows':len(rows),'finish':Counter(v['finish'] for v in rows),
                 'duplicates':[k for k,n in Counter(x['qid'] for x in rows).items() if n>1]}
for label,data in [('last',rows),('first',rows[::-1])]:
    unique={v['qid']:v for v in data}
    out['thinking'][label]=[len(unique),sum(bool(v['em']) for v in unique.values()),Counter(v['finish'] for v in unique.values()),sum(v['ct'] for v in unique.values())]
assert out['thinking']['last'][3]==req['ct_total'] and out['thinking']['last'][0]==req['n_target']
root=Path('archive/20261202/data')
raw=[v for path in sorted((root/'livemath_raw').glob('qa_*_final.json')) for v in read(path)]
byid={str(v['month'])+':'+str(v['no']):v for v in raw}
seq=list(byid)
random.Random(42).shuffle(seq)
assert seq==[v['id'] for split in ['train','val','test'] for v in read(root/'livemath_seed42'/split/'items.json')]
assert len(seq)==len(raw)==177 and set(seq[:71])==ids and set(seq[71:])==test
assert log['args']['train_n']==18 and '1-3-6_seed42' in log['args']['split_dir']
# Largest-remainder split of 177 with 1:3:6, cf. datasets/base.py.
tr,va=set(seq[:18]),set(seq[18:71])
meta=set()
gold={}
ordered={}
marker='one of the remaining options is correct, but a stronger result can be proven'
negatives=0
for i,item in byid.items():
    mc=item['mcq']
    choices=list(mc['choices'])
    correct=mc['correct_choice']
    assert len(choices)==4 and correct['label']=='A' and set(c['label'] for c in choices)==set('BCDE')
    negatives+=sum(marker in c['text'].lower() for c in choices)
    choices=sorted(choices+[correct],key=lambda c:c['label'])
    seed=int(hashlib.sha256(('0:'+i).encode()).hexdigest()[:16],16)
    random.Random(seed).shuffle(choices)
    gold[i]='ABCDE'[choices.index(correct)]
    ordered[i]=dict(id=i,gold=gold[i],choices=[x['text'].strip() for x in choices])
    if any(marker in c['text'].lower() for c in choices):
        meta.add(i)
assert len(meta&test)==46 and len(meta)==85 and negatives==0
out['split']={'train_val_test_meta':[len(meta&k) for k in [tr,va,test]],'negative_marker_count':negatives,
              'papers':len(set(v['paper_link'] for v in raw)), 'test_gold_positions':Counter(gold[i] for i in sorted(test)),
              'test_meta_positions':Counter(gold[i] for i in sorted(test&meta)),
              'thinking_gold_match':sum(gold[i]==x['gold'] for i,x in unique.items()),
              'thinking_train_val':[len(set(unique)&s) for s in (tr,va)]}
def thirds(vals):
    return {i:round(3*b[0]) for i,b in vals.items()}
def subset(d, subset):
    return summary([d[i]/3 for i in sorted(subset)])
def contrast(d):
    x,y=([d[i]/3 for i in sorted(group)] for group in [meta&test,test-meta])
    rng=random.Random(42)
    def sample(z):
        return sum(rng.choices(z,k=len(z)))/len(z)
    b=sorted(sample(x)-sample(y) for _ in range(5000))
    return [pp(sum(x)/len(x)-sum(y)/len(y)),pp(b[125]),pp(b[4875])]
for name,path in paths.items():
    d=thirds(read(path)['per_item_delta'])
    assert [sum(d[i] for i in q) for q in [meta&test,test-meta]]==out['L2'][name]['meta_non']
    out['L2'][name]['non_meta_boot']=subset(d,test-meta)
    out['L2'][name]['contrast_pp_lo_hi']=contrast(d)
base={i:round(3*v) for i,v in s0.items()}
out['shared']['s0_meta_non']=[sum(base[i] for i in q) for q in [meta&test,test-meta]]
for k in ('k1','k3'):
    out['shared'][k]['strata']={}
    for name,z in common.items():
        d={i:round(3*v) for i,v in z[k]['per_item'].items()}
        out['shared'][k]['strata'][name]=[subset(d,q) for q in [meta&test,test-meta]]
for v in t:
    d=thirds(v['per_item_delta'])
    h=candidates[v['cand_hash']]
    h['train_net']=sum(d[i] for i in tr)
    h['val_net']=sum(d[i] for i in va)
    h['val_only']=subset(d,va)
    h['val_meta_non']=[sum(d[i] for i in q) for q in [va&meta,va-meta]]
    assert h['train_net']+h['val_net']==h['net']
out['RunF']['flags']={k:log['args'][k] for k in ['paired_rescore','probe_split','select_exclude_train','crossover','expand','overlay','strengthen']}
v3dir=next(m.glob('runE*/run_data/run_*'))
trace=lines(v3dir/'gate_trace.jsonl')
out['v3']={'traces':Counter(str(x['iter'])+'-'+x['operator']+'-'+x['gate_decision'] for x in trace if 'operator' in x),
           'closed_iters':len(read(v3dir/'evolver_log.json')['iters']),
           'positive_ci':Counter(x['operator'] for x in trace if (x.get('val_ci') or 0)>0)}
s=next(Path('skills').glob('*785ad8170f2a*.md')).read_bytes()
out['skill_hash']={'raw':hashlib.md5(s).hexdigest(),'stripped':hashlib.md5(s.strip()).hexdigest(),
                   'trailing_lf_only':s==s.strip()+b'\n','eval':read(paths['SkillOpt'])['cand_md5']}
assert out['skill_hash']['stripped'].startswith(out['skill_hash']['eval'])
assert out['skill_hash']['trailing_lf_only']
apps=read(root/'appsplus_seed42/test/items.json')
assert {x['id'] for x in apps}==u and len(apps)==2765
groups={}
for item in apps:
    cases=json.loads(item['test_code'])
    s=cases['stdin']
    tag='strings' if all(isinstance(z,str) for z in s) else 'other'
    groups.setdefault(tag,set()).add(item['id'])
    groups.setdefault('one_case' if len(s)==1 else 'multi_case',set()).add(item['id'])
out['apps_groups']={}
for key,subset_ids in groups.items():
    subset_ids=joint&subset_ids
    out['apps_groups'][key]={'n':len(subset_ids)}
    for model,caches in arms.items():
        for method in ['skillopt','routed' if model=='GLM' else 'evolved']:
            s=caches['s0']
            c=caches[method]
            both=sum(s[i] for i in subset_ids)
            w=sum(c[i]>s[i] for i in subset_ids)
            l=sum(c[i]<s[i] for i in subset_ids)
            out['apps_groups'][key][model+'-'+method]=dict(base=both,rescued=w,regressed=l,delta_pp=pp((w-l)/len(subset_ids)))
out['common_rescue']={}
for model,caches in arms.items():
    for method in ['skillopt','routed' if model=='GLM' else 'evolved']:
        s=caches['s0']
        c=caches[method]
        wins=sum(c[i]>s[i] for i in joint)
        losses=sum(c[i]<s[i] for i in joint)
        n=sum(s[i] for i in joint)
        out['common_rescue'][model+'-'+method]=[wins,len(joint)-n,losses,n,pp(wins/(len(joint)-n)),pp(losses/n)]
for value in [0,1]:
    q=sorted(i for i in joint if arms['GLM']['s0'][i]==arms['Pro']['s0'][i]==value)
    out['common_rescue']['same_s0_'+str(value)]={'n':len(q),**{model:sum(z['skillopt'][i]!=value for i in q) for model,z in arms.items()}}
exps=read('MANIFEST.json')['experiments']
out['inventory']={e['exp_id']:{'status':e['status'],'scope':e.get('scope','in'),'files':len(e['result_files'])} for e in exps}
assert len(groups['other'])==291 and all(all(isinstance(z,list) for z in json.loads(item['test_code'])['stdin'])
    for item in apps if item['id'] in groups['other'])
out['apps_split']={}
for part in ['train','val','test']:
    part_items=read(root/'appsplus_seed42'/part/'items.json')
    out['apps_split'][part]=dict(n=len(part_items),list_inputs=sum(isinstance(json.loads(v['test_code'])['stdin'][0],list) for v in part_items),test_id_overlap=len({x['id'] for x in part_items}&u),
                                  test_same_question=len({x['question'] for x in part_items}&{x['question'] for x in apps}))
out['apps_split']['list_self_signature']=sum(bool(re.search(r'def\s+(\w+)\s*\(self\s*,?',item['question']))
        for item in apps if item['id'] in groups['other'])
out['apps_split']['test_input_counts']={k:len(v) for k,v in groups.items()}
out['skillopt_train']={}
for key,model in [('GLM','glm-5.2'),('Pro','pro')]:
    bdir=a/model/'skillopt_train'
    skill=(bdir/'best_skill.md').read_text()
    train=read(bdir/'summary.json')
    out['skillopt_train'][key]=dict(chars=len(skill),utf8_bytes=len(skill.encode()),
         counts=train['token_summary']['_total'],best_step=train['best_step'],total_steps=train['total_steps'],
         accepts=train['total_accepts'],val_base=train['baseline_selection_hard'],val_best=train['best_selection_hard'])
    for name in arms[key]:
        if name=='soft':
            continue
        cached=raw_caches[key,name]
        qids=joint&groups['other']
        lost={i for i in qids if arms[key]['s0'][i] and not arms[key][name][i]}
        name_error={i for i in qids if "NameError: name 'Solution'" in (cached[i].get('fail_reason') or '')}
        out['apps_groups']['other'][key+'-'+name] = dict(out['apps_groups']['other'].get(key+'-'+name,{}),
              solution_name_error=len(name_error),regressions_with_error=len(lost&name_error))
    s=arms[key]['s0']
    c=arms[key]['skillopt']
    qids=set(s)&set(c)
    out[key]['skillopt_by_input']={}
    for group in ('strings','other'):
        q=qids&groups[group]
        wins=sum(c[i]>s[i] for i in q)
        losses=sum(c[i]<s[i] for i in q)
        out[key]['skillopt_by_input'][group]=dict(n=len(q),wins=wins,losses=losses,
                         delta_pp=pp((wins-losses)/len(q)),p=exact(wins,losses))
assert set(unique)==set(seq[:12])|va
gl=lines(Path('running_experiments/glm_nb_s0/s0_results.jsonl'))
fl=lines(Path('results/thinking_3arm/flash_s0_k5_select71.jsonl'))
out['thinking']['glm_nb']=[len(gl),len({v['qid'] for v in gl}),sum(v.get('em') or 0 for v in gl)]
out['thinking']['flash']=[len(fl),len({v['id'] for v in fl}),sum(v['n_pass'] for v in fl),
                          sum(v['n_samples'] for v in fl),sum(bool(v['n_pass']) for v in fl),
                          sum(bool(v['truncated']) for v in fl)]
out['RunF']['final_nn']=sel['best_checkpoint']
assert sel['best_checkpoint']==sel['last_global']==max(sel['results'],key=lambda k:sel['results'][k]['mean_pass'])
assert not sel['test106_used'] and log['operator_counts']['facet_edit']['promoted']==0
assert len(candidates)==12 and sum(v['archive'] for v in candidates.values())==11
assert set(out['RunF']['final_active'])=={log['init_skill_hash']}
out['shared']['marker_plus_s0_successes']=3*len(test&meta)+out['shared']['s0_meta_non'][1]
out['shared']['s0_successes']=sum(base.values())
out['RunF']['budget_limits']={k:read(r/'budget_ledger.json')[k] for k in ['max_calls','wall_seconds','wall_elapsed']}
out['RunF']['net_drop_train_sign_reversal']=[k for k,h in candidates.items() if h['net']*h['val_net']<0]
out['RunF']['failure_types']=[x['branch_failure_types'] for x in log['iters']]
out['RunF']['n_eval_calls_two_passes']=len(candidates)*len(ids)*log['args']['eval_k']*2*2
out['RunF']['new_rule_mentions_rank']=sum(any('rank' in line.lower() and 'provability strength' in line.lower()
    and line not in (Path('skills/evolution_tree_blobs')/(log['init_skill_hash']+'.md')).read_text().splitlines()
    for line in v['cand_skill_text'].splitlines()) for v in t)
out['apps_split']['signature_only_question']=sum(bool(re.search(r'\bdef\s+\w+\s*\(',item['question']))
        for item in apps if item['id'] in groups['other'])
out['apps_split']['train_val_same_question']=len({v['question'] for v in read(root/'appsplus_seed42/train/items.json')}&
                                                  {v['question'] for v in read(root/'appsplus_seed42/val/items.json')})
def json_id(val):
    return hashlib.md5(json.dumps(val,ensure_ascii=False).encode()).hexdigest()[:10]
cm=read(v3dir/'s0_cache.json')['_manifest']
out['split']['hashes']={'split_hash':json_id(sorted(seq[:71])),
                        'choice_arrangement_hash':json_id([ordered[i] for i in seq[:71]])}
assert all(cm[k]==v for k,v in out['split']['hashes'].items())
out['historical']={}
for key in 'abde':
    base_dir=hist/('run_'+key)
    doc=read(base_dir/'L2_L3_test_results.json')
    skill=(base_dir/'best_skill_evolved.md').read_text().strip()
    skill_id=hashlib.md5(skill.encode()).hexdigest()[:10]
    assert skill_id==doc['best_skill_md5'] and doc['s0_md5']=='68571cb2a6'
    row=dict(skill_hash=skill_id,s0=doc['s0_md5'],num_char=len(skill),test_n=doc['test_n'],
             requests=doc['budget_final']['n_requests'],denied=doc['budget_final']['n_budget_exceeded'])
    eval_file=base_dir/('L2_L3_eval.log' if key=='a' else 'L2_eval.log')
    if eval_file.exists():
        start=int(re.search('resume: n_requests=([0-9]+)',eval_file.read_text()).group(1))
        assert skill_id in eval_file.read_text() and row['requests']-start==636
        row['pre_L2']=start
    if key=='e':
        el=read(base_dir/'evolver_log.json')
        promoted=[x['expand'] for x in el['iters'] if x.get('expand') and x['expand'].get('became_best')]
        assert el['args']['facet_tree'] and el['args']['expand'] and len(promoted)==1
        initial=(root/'skills_s0/livemath_s0.md').read_text().strip()
        assert hashlib.md5(initial.encode()).hexdigest()[:10]==doc['s0_md5']
        prefix,extra=skill.split('## '+promoted[0]['section_name'])
        assert prefix.strip()==initial and extra.strip() and '## ' not in extra
        row.update(facet_tree=True,expand_win=promoted[0],prefix_equals_s0=True)
    out['historical'][key]=row
gate6=lines(Path('results/thinking_3arm/v32_thinking_gate_6q.jsonl'))
out['thinking']['gate6']=[len(gate6),sum(v['em'] for v in gate6),Counter(v['finish'] for v in gate6)]
smoke=read('running_experiments/v32_evolver_smoke2_partial/requests_summary.json')
out['thinking']['smoke2']={k:smoke[k] for k in ['n_target','n_optimizer','n_truncated','ct_total']}
out['skillopt_update_modes']={k:read(a/k/'config.json')['skill_update_mode'] for k in
    ['glm-5.2/skillopt_train','pro/skillopt_train','flash/appsplus_skillopt_flash']}
for name,path in paths.items():
    d=read(path)
    fracs=[v/3 for v in thirds(d['per_item_delta']).values()]
    rng=random.Random(42)
    means=sorted(sum(fracs[rng.randrange(len(fracs))] for i in fracs)/len(fracs) for b in range(1000))
    out['L2'][name]['replayed_ci_lower_pp']=pp(means[25])
    out['L2'][name]['input_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    out['L2'][name]['path']=str(path)
entries=[]
for path in sorted(Path('code').rglob('*.py')):
    for i,line in enumerate(path.read_text().splitlines(),1):
        for _ in re.finditer(r"/data/zhuldz/lunwen/[^\s\"')]+",line):
            tag='file_or_default'
            if (path.name=='inject_experiences.py' and i<10) or path.name=='dataloader.py' or line.lstrip().startswith('#'):
                tag='doc_or_comment'
            elif 'sys.path' in line or path.name=='v3_thinking_launch.py':
                tag='module_path'
            entries.append([str(path),i,tag])
assert len(entries)==63
out['SEC3']={'counts':Counter(v[-1] for v in entries),'locations':entries}
print(json.dumps(out,indent=2,ensure_ascii=False))

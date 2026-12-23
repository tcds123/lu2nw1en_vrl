"""Read-only review of 285be1c. Run python3 -I verify_285be1c.py /path/to/for_review.
Only reads JSON/JSONL. Does not run candidate code, access a network or modify files.
"""
from pathlib import Path
from itertools import combinations
from statistics import mean
import json
import re
import sys

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def check(condition, msg):
    if not condition:
        raise ValueError(msg)

def replay(train, excluded, eligible, reference):
    history = read(train/'history.json')
    new_high = [[], []]
    top = [-1, -1]
    results = []
    hits = []
    seen = {}
    for s in range(len(history)+1):
        if s:
            h = history[s-1]
            check(h["step"] == s and h["gate_metric"] == "hard", "step or metric")
            path = train/'steps'/f'step_{s:04d}'/'selection_eval'/'results.json'
            key = h['candidate_hash']
            if not path.exists():
                check(key in seen and h['timing']['evaluate_s'] == 0 and
                      h['selection_hard'] == seen[key] and h['action']=='reject', str(path))
                continue
            seen[key] = h['selection_hard']
        else:
            path = train/'selection_eval_baseline'/'results.json'
        data = read(path)
        questions = {x['id']:x['question'] for x in data}
        if not reference:
            reference.update(questions)
        check(len(data)==len(questions)==99 and reference==questions and
              all(x['agent_ok'] for x in data), str(path))
        special = [z for z in data if z['id'] in excluded]
        cls = [z for z in special if z['question'].lstrip().startswith('class Solution')]
        check(len(special)==21 and len(cls)==15 and len(eligible & questions.keys())==78, "group size")
        declarations = sum(bool(re.search(r'(?m)^\s*class\s+Solution\b', z['code'] or '')) for z in cls)
        passed = sum(z['hard'] for z in data)
        pp = sum(z['hard'] for z in special)
        hits.extend([s,z['id']] for z in special if z['hard'])
        if s:
            check(abs(passed/99-h['selection_hard']) < 1e-5, str(path))
        for j, score in enumerate([passed,passed-pp]):
            if score>top[j]:
                if s:
                    new_high[j].append(s)
                top[j] = score
        results.append([s,passed,pp,declarations])
    actual = [h["step"] for h in history if h['action']=='accept_new_best']
    return dict(actual=actual, full_highs=new_high[0], reduced_highs=new_high[1],
                records=len(results)*21, hits=hits, step_total_special_class=results)

def tests(a):
    g = a/'glm-5.2'
    p = a/'deepseek-v4-pro/formal_test/_recover_20261214'
    files = [g/'test_s0_cache.json',g/'skillopt_test/arm_skillopt_test_cache.json',
             g/'routed/arm_skillopt_test_cache.json',p/'test_s0_cache.json',
             p/'arm_skillopt_test_cache.json',p/'arm_evolved_test_cache.json']
    data = [read(f) for f in files]
    for cache in data:
        check(all(z['agent_ok'] and str(z.get('id',q))==q and z['pass_rate'] is not None
                  for q,z in cache.items()), 'invalid cache')
    qids = set.intersection(*(set(c) for c in data))
    x = {q:[int(c[q]['pass_rate']>=1) for c in data] for q in qids}
    err = {q:["NameError: name 'Solution'" in (c[q].get('fail_reason') or '') for c in data] for q in qids}
    groups={}
    for k in ('11','00','10','01','all'):
        ids = [q for q,v in x.items() if k=='all' or str(v[0])+str(v[3])==k]
        groups[k] = [len(ids),*[sum(x[q][i]-x[q][j] for q in ids)
                                 for i,j in [(1,0),(4,3),(2,1),(5,4)]]]
    sub = [q for q,v in x.items() if not v[0] and v[3]]
    cross = [q for q in sub if x[q][1] and not x[q][4]]
    losses = {}
    for i in (0,3):
        bad = [v for q,v in x.items() if v[i] and not v[i+1] and err[q][i+1]]
        losses['Pro' if i else 'GLM'] = [len(bad),sum(v[i+2] for v in bad)]
    return dict(sizes=list(map(len,data)),groups=groups,intersection=len(cross),
                intersection_with_error=sum(any(err[q]) for q in cross),losses_and_retained=losses)

def run_f(root):
    path = root/'results/runF_evolution_tree/formal_run/run_20261209_153855/gate_trace.jsonl'
    records = [x for x in map(json.loads,path.read_text(encoding="utf-8").splitlines()) if 'cand_hash' in x]
    check(len(records)==12 and len({z['parent_hash'] for z in records})==1, 'Run F parent')
    ids=set(records[0]['per_item_delta'])
    check(len(ids)==71 and all(r['per_item_delta'].keys()==ids for r in records), 'Run F coverage')
    sets=[]
    counts={}
    for r in records:
        diff={q:round(3*d[0]) for q,d in r['per_item_delta'].items()}
        cand=round(r['extra']['base_pass']*213)
        net=sum(diff.values())
        check(abs(net/213-r['val_delta'])<1e-5, 'Run F delta')
        counts[r['cand_hash']]=[cand,cand-net,net]
        sets.append([{q for q,d in diff.items() if d*sign>0} for sign in (1,-1)])
    stats={}
    for sign in [0,1]:
        for same in [True,False]:
            scores=[]
            for i,j in combinations(range(len(records)),2):
                if (records[i]['facet']==records[j]['facet'])==same:
                    a,b=sets[i][sign],sets[j][sign]
                    scores.append(len(a&b)/len(a|b))
            stats[('positive' if not sign else 'negative')+('_same' if same else '_different')]=[len(scores),mean(scores)]
    both=set.union(*(s[0] for s in sets)) & set.union(*(s[1] for s in sets))
    return dict(candidate_parent_net=counts,jaccard=stats,opposite_signs=len(both))

def main(root):
    a=root/'results/crossmodel_appsplus'
    manifest=read(root/'progress/stage5_appsplus_20261216/stage5_appsplus_manifest_20261216.json')
    excluded=set(manifest['historical_val_excluded_ids'])
    eligible=set(manifest['historical_val_gate_eligible']['sorted_ids'])
    check(not excluded & eligible, 'overlapping groups')
    ref={}
    out={model:replay(a/model/'skillopt_train',excluded,eligible,ref) for model in ['glm-5.2','pro']}
    out['test']=tests(a)
    out['RunF']=run_f(root)
    old=read(root/'incoming/20261216_codex/audit.json')['apps_groups']
    def net(row):
        return row['rescued']-row['regressed']
    out['from_audit_only']={g:[net(old[g][m+'-'+arm])-net(old[g][m+'-skillopt'])
        for m,arm in [('GLM','routed'),('Pro','evolved')]] for g in ('strings','other')}
    print(json.dumps(out,indent=2))

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd())

#!/usr/bin/env python3
"""Build Round 3 summaries from the portable per-answer score ledger; no code execution."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path


def dump(p,o):
    p.write_text(json.dumps(o,indent=2,ensure_ascii=False)+'\n')


def pair(A,B,S,U):
    a,b,s=A&U,B&U,S&U
    def j(x,y):
        return {'intersection':len(x&y),'union':len(x|y),'jaccard':len(x&y)/len(x|y) if x|y else None}
    return {'n':len(U),'both_correct':len(a&b),'both_wrong':len(U-(a|b)),
            'a_only':len(a-b),'b_only':len(b-a),'correct_jaccard':j(a,b)['jaccard'],
            'rescue_overlap_vs_s0':j(a-s,b-s),'regress_overlap_vs_s0':j(s-a,s-b),
            'oracle_union':len(a|b),'extra_over_best':min(len(a-b),len(b-a)),
            'a_only_ids':sorted(a-b,key=int),'b_only_ids':sorted(b-a,key=int)}


def grid(rows, f,g):
    c=Counter((f(x),g(x)) for x in rows)
    return {f'{a}{b}':c[a,b] for a in (0,1) for b in (0,1)}


def hard(r,k):
    return r[k] if k=='stored' else r[k]['hard']


def lenient(row):
    attempts=row['d5']['attempts']; n=row['contract']['n_expected']
    return int(n>0 and len(attempts)==n and all(x['last_ok'] is True and not x['status'].startswith(('timeout','runtime:')) for x in attempts))


def main(base):
    p=base/'judging'; a=base/'analysis'
    rows=[json.loads(l) for l in (p/'contract_records.jsonl').read_text().splitlines()]
    assert len(rows)==4059 and len({(r['model'],r['step'],r['id']) for r in rows})==4059
    fn=[r for r in rows if r['group']=='function']; assert len(fn)==861
    assert sum(r['contract']['n_expected'] for r in fn)==1394
    prot=('stored','d5','v2','contract')
    assert all(r['contract']['n_dispatched']==r['contract']['n_expected'] or r['contract']['short_circuit'] for r in rows)
    olddiff=[r for r in fn if [r['round2'][k] for k in ('d5','v2')]==[0,1]]
    oldboth=[r for r in fn if [r['round2'][k] for k in ('d5','v2')]==[0,0]]
    assert (len(olddiff),len(oldboth))==(137,648)
    for r in fn:
        r['d5_last_same_process']=lenient(r)
    def signed(r):
        return f"{r['d5']['hard']}{r['v2']['hard']}{r['contract']['hard']}"
    def xsum(rr):
        return {'n':len(rr),'signature_d5_v2_contract':dict(sorted(Counter(map(signed,rr)).items())),
                'd5_last_same_process_pass':sum(r['d5_last_same_process'] for r in rr)}
    def first_trace(r,k):
        x=r[k]
        if k=='contract':
            return ','.join(x['status']) or x['short_circuit']
        return ','.join(v['status'] for v in x['attempts']) or x['error_type']
    ss=lambda r:r['contract']['status'].count('pass')/r['contract']['n_expected']
    hidden=[{'model':r['model'],'step':r['step'],'id':r['id'],'d5':r['d5']['pass_rate'],'v2':r['v2']['pass_rate'],
             'contract':ss(r),'d5_last_pair_ok':[x['last_ok'] for x in r['d5']['attempts']],
             'contract_trace':r['contract']['status']} for r in oldboth
             if not r['d5']['pass_rate']==r['v2']['pass_rate']==ss(r)]
    out={'old_648_hidden_soft_differences':hidden,
         'old_648_contract_case_statuses':dict(Counter(t for r in oldboth for t in r['contract']['status'])),
         'coverage':{'all_answer_rows':len(rows),'function_answer_rows':len(fn),'function_test_instances':1394,
                     'function_strict_dispatched':sum(r['contract']['n_dispatched'] for r in fn),
                     'strict_short_circuit':dict(Counter(r['contract']['short_circuit'] for r in fn if r['contract']['short_circuit'])),
                     'other_answer_rows':len(rows)-len(fn),'other_expected_runtime_cases':sum(r['contract']['n_expected'] for r in rows if r['group']=='other'),
                     'other_strict_dispatched':sum(r['contract']['n_dispatched'] for r in rows if r['group']=='other')},
         'function_pass':{k:sum(hard(r,k) for r in fn) for k in prot},
         'function_d5_vs_v2':grid(fn,lambda r:hard(r,'d5'),lambda r:hard(r,'v2')),
         'function_d5_vs_contract':grid(fn,lambda r:hard(r,'d5'),lambda r:hard(r,'contract')),
         'function_v2_vs_contract':grid(fn,lambda r:hard(r,'v2'),lambda r:hard(r,'contract')),
         'old_137_d5fail_v2pass':xsum(olddiff),'old_648_common_fail':xsum(oldboth),
         'd5_last_patch_scope':xsum(fn),
         'd5_anomalous_upgrades':[dict(model=r['model'],step=r['step'],id=r['id']) for r in fn if not hard(r,'d5') and r['d5_last_same_process']],
         'old_common_fail_nonzero_verdicts':[dict(model=r['model'],step=r['step'],id=r['id'],signature=signed(r),
                                                 traces={k:first_trace(r,k) for k in prot[1:]}) for r in oldboth if signed(r)!='000'],
         'differing_new_protocols':[dict(model=r['model'],step=r['step'],id=r['id'],signature=signed(r),d5_last=r['d5_last_same_process'],
                                         traces={k:first_trace(r,k) for k in prot[1:]}) for r in fn if len(set(signed(r)))>1],
         'stdin_stored_contract':grid([r for r in rows if r['group']=='other'],lambda r:r['stored'],lambda r:hard(r,'contract'))}
    models={}; sensitivity={}
    for m in ('pro','glm-5.2'):
        by=defaultdict(list)
        for r in rows:
            if r['model']==m:by[r['step']].append(r)
        assert len(by)==(20 if m=='pro' else 21)
        U={r['id'] for r in by[0]}; F={r['id'] for r in by[0] if r['group']=='function'}
        assert len(U)==99 and len(F)==21 and all({r['id'] for r in rr}==U for rr in by.values())
        out.setdefault('candidates',{})[m]=[{ 'step':s,**{k:{'fn':sum(hard(r,k) for r in rr if r['id'] in F),
                'other':sum(hard(r,k) for r in rr if r['id'] not in F),'all':sum(hard(r,k) for r in rr)} for k in prot}}
                for s,rr in sorted(by.items())]
        out.setdefault('winner_sets',{})[m]={k:[r['step'] for r in out['candidates'][m] if r[k]['all']==max(v[k]['all'] for v in out['candidates'][m])] for k in prot}
        H={s:{r['id'] for r in rr if hard(r,'contract')} for s,rr in by.items()}
        def lead(Q):
            scores={s:len(ids&Q) for s,ids in H.items()}; b=max(scores.values());return [s for s in sorted(scores) if scores[s]==b]
        out.setdefault('contract_loo_winner_sets',{})[m]=dict(Counter(','.join(map(str,lead(U-{q}))) for q in sorted(U,key=int)))
        usable=U-{'4870','6775'}
        out.setdefault('contract_sensitivity_excluding_4870_6775',{})[m]={
            'n':len(usable),'winners':lead(usable),'steps':{s:len(ids&usable) for s,ids in H.items()},
            'pairs':{f'{i}/{j}':pair(H[i],H[j],H[0],usable) for i,j in [(3,8),(3,14),(3,18),(8,14),(15,18)]}}
        models[m]={'groups':{'all':99,'function':21,'other':78},'candidate_steps':sorted(by),
                   'reuse_steps':({'11':8} if m=='pro' else {}),'pairs':[]}
        sensitivity[m]={'groups':{'all':len(usable),'function':len(F&usable),'other':len(U-F)},'pairs':[]}
        for i,j in combinations(sorted(H),2):
            groups=[('all',U),('function',F),('other',U-F)]
            models[m]['pairs'].append({'a':i,'b':j,**{k:pair(H[i],H[j],H[0],v) for k,v in groups}})
            sensitivity[m]['pairs'].append({'a':i,'b':j,**{k:pair(H[i],H[j],H[0],v&usable) for k,v in groups}})
    dump(p/'contract_replay_summary.json',out)
    dump(a/'candidate_pairwise.json',models)
    dump(a/'candidate_pairwise_clean97.json',sensitivity)
    md=['# 候选行为互补性（独立契约）','', '每个模型同一 99 题上的固定单次生成；0=S0。Pro Step 11 复用 Step 8，不另算候选。J/R/G 是正确/相对 S0 救回/相对 S0 回退集合 Jaccard；空并集记 `—`。Oracle 上界 A∪B 使用真实判分事后选答案，不是可部署路由器，也不推断跨采样稳定性。','']
    def table(ps,groups):
        md.extend(['| A/B | 子群 | 同对 | 同错 | 仅 A | 仅 B | J | R | G | 并集 | 额外 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for pp in ps:
            for k in groups:
                r=pp[k]; vals=[r['correct_jaccard'],r['rescue_overlap_vs_s0']['jaccard'],r['regress_overlap_vs_s0']['jaccard']]
                md.append(f"| {pp['a']}/{pp['b']} | {k} | {r['both_correct']} | {r['both_wrong']} | {r['a_only']} | {r['b_only']} | "+' | '.join('—' if v is None else f'{v:.3f}' for v in vals)+f" | {r['oracle_union']} | {r['extra_over_best']} |")
        md.append('')
    for m,M in models.items():
        md.extend([f'## {m}',f"共 {len(M['pairs'])} 对。", ''])
        focus={(3,8),(3,14),(3,18),(8,14),(15,18)}
        table([x for x in M['pairs'] if (x['a'],x['b']) in focus],('all','function','other'))
        md.extend(['### 全部候选配对',''])
        table(M['pairs'],('all','function','other'))
    md.extend(['## 排除 4870 / 6775 后（97 题，含 19 道函数题）', '',
               '下列为重点配对；全量见 `candidate_pairwise_clean97.json`。'])
    for m,M in sensitivity.items():
        md.extend([f'### {m}', ''])
        table([x for x in M['pairs'] if (x['a'],x['b']) in focus],('all','function','other'))
    (a/'candidate_pairwise.md').write_text('\n'.join(md)+'\n')
    print(json.dumps({k:out[k] for k in ('coverage','function_pass','function_d5_vs_v2','old_137_d5fail_v2pass','old_648_common_fail','winner_sets','contract_loo_winner_sets','stdin_stored_contract')}, indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[1]);main(ap.parse_args().base)

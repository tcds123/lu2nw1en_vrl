"""Rebuild optimization lineage and usage from the archived run."""
from audit import *
def vals(results):return {r['id']:r for r in J(results/'results.json')}
def haspre(r):
    m=extract(r['response'])
    return int(bool(m and r['response'][:m.start()].strip()))
def sums(rs):
    return sum(r['hard'] for r in rs.values())
def costs(arm,paths):
    counts=defaultdict(Counter);temps=defaultdict(set)
    for path in paths:
        for i,q,s in calls(path):
            h=counts[q['role']];h['calls']+=1;u=s.get('usage')
            temps[q['role']].add(q['body']['temperature'])
            if not u:h['missing']+=1;continue
            for key in ('prompt_tokens','completion_tokens'):h[key]+=u[key]
    return [dict(arm=arm,role=r,temperature='/'.join(map(str,sorted(temps[r]))),calls=c['calls'],missing=c['missing'],prompt=c['prompt_tokens'],completion=c['completion_tokens'],total=c['prompt_tokens']+c['completion_tokens']) for r,c in counts.items()]
def optim():
    hist=J(K/'history.json');seen=set();last=vals(K/'selection_eval_baseline');sel=set(last);active=set();upto=set()
    assert len(sel)==99 and sel==set(list(V)[:99])
    print('base',sums(last),sum(map(haspre,last.values())),'gate overlap',len(sel&set(scores(W/'gate'))))
    h=Counter();rows=[];edits=Counter();types=Counter()
    for r in hist:
        n=r['step'];d=K/f'steps/step_{n:04d}'
        tr,valid=vals(d/'rollout'),vals(d/'selection_eval')
        assert set(tr)<=set(T) and seen.isdisjoint(tr) and set(valid)==sel
        assert all(T[k]['question']==v['question'] for k,v in tr.items()) and all(V[k]['question']==v['question'] for k,v in valid.items())
        seen.update(tr)
        cand=(d/'candidate_skill.md').read_text()
        prev=(K/f'skills/skill_v{n-1:04d}.md').read_text()
        curr=(K/f'skills/skill_v{n:04d}.md').read_text()
        for folder,items,skill in [('rollout',tr,prev),('selection_eval',valid,cand)]:
            for k,z in items.items():
                f=d/folder/'predictions'/k
                sys_text=(f/'target_system_prompt.txt').read_text()
                assert skill.strip() in sys_text
                if not skill.strip():assert '## Skill' not in sys_text
                assert J(f/'conversation.json')[0]['content']==z['response']
        assert sha(cand)[:16]==r['candidate_hash'] and sums(valid)==round(99*r['selection_hard'])
        accept=r['action']=='accept_new_best'
        assert accept==(sums(valid)>sums(last))
        if n!=20:assert curr==(cand if accept else prev)
        else:assert 'inject_placeholder' in (K/'slow_update/epoch_01/slow_result.json').read_text()
        tr_pass=sums(tr)
        h.update(dict(tr_pass=tr_pass,tr_fail=len(tr)-tr_pass))
        if accept:active.update(tr)
        if n<=15:upto.update(tr)
        appl=J(d/'edit_apply_report.json')
        counts=Counter(e['status'] for e in appl)
        edits.update(counts)
        pats=sorted((d/'patches').glob('*.json'))
        for pat in pats:
            label='fail' if '_fail_' in pat.name else 'succ'
            types[label]+=1;types[label+'_examples']+=J(pat)['batch_size']
        w=sum(z['hard']>last[k]['hard'] for k,z in valid.items());l=w-sums(valid)+sums(last)
        row=dict(step=n,rollout=len(tr),passed=tr_pass,selection=sums(valid),prev=sums(last),gain=w,loss=l,action=r['action'],preface=sum(map(haspre,valid.values())),fail_patch=r['n_failure_patches'],success_patch=r['n_success_patches'],merged=r['n_edits_merged'],ranked=r['n_edits_ranked'],applied=sum(v for k,v in counts.items() if k.startswith('applied')),sha=sha(cand)[:8],bytes=len(cand.encode()),applied_edits=' // '.join(z['content_preview'].replace('\n',' ') for z in appl if z['status'].startswith('applied')))
        assert len(pats)==row['fail_patch']+row['success_patch']
        print(*list(row.values())[:15])
        rows.append(row)
        if accept:last=valid
    assert seen==set(T)
    assert len({(K/z).read_bytes() for z in ['best_skill.md','steps/step_0015/candidate_skill.md','skills/skill_v0015.md','skills/skill_v0019.md']})==1
    print('accepted',len(active),'up to best',len(upto),'rollout',h,types,'edits',edits)
    save('steps.csv',rows)
def evolution():
    usage=[]
    main=set();gate=J(P/'A0fix/rounds.json')[0]['gate']
    assert set(gate)==set(scores(W/'gate'))<=set(V)
    cfg=json.loads(db(P/'A0fix').execute('select v from meta').fetchone()[0])
    fail=set(cfg['fail_pool']);assert len(fail)==326 and fail<=set(T)
    for name,f in [('A0fix',P/'A0fix'),('A2',P/'A2'),('Ext',X/'A0fix'),('A0',F/'A0'),('A1',F/'A1')]:
        rr=J(f/'rounds.json')
        train={z['qid'] for r in rr for z in r['items']}
        assert len(train)==140 and train<=fail
        if not main:main=train
        elif name=='Ext':assert not main&train
        else:assert main==train
        print(name,'class',sum('class Solution' in T[k]['question'] for k in train))
        usage.extend(costs(name,[f]))
        for r in rr:
            print(name,r['round'],r.get('rescues'),r.get('true_regressions'),sum(r['gate'].values()),'gate vs P',Counter((g,gate[k]) for k,g in r['gate'].items()) if r['gate'] else '-', 'a1',len(r.get('selection_eliminated',[])),len(r.get('applied_patch',[])))
    print('AR1 gate vs P',Counter((v['hard'],gate[k]) for k,v in scores(W/'gate').items()))
    for i,ps in [('AR1_edit',[W/'diagnosis',W/'diagnosis/revise_journal.sqlite']),('AR1_gate',[W/'gate'])]+list(paths.items()):
        usage.extend(costs(i,ps))
    for i,z in J(K/'summary.json')['token_summary'].items():
        if i=='_total': continue
        usage.append(dict(arm='SkillOpt optimization',role=i,temperature='config only',calls=z['calls'],missing='',prompt=z['prompt_tokens'],completion=z['completion_tokens'],total=z['total_tokens']))
    save('costs.csv',usage)
    print('role',[(r['role'],r['temperature'],r['calls'],r['missing'],r['total']) for r in usage if r['arm']=='A0fix'])
    print('costs',[(n,sum(z['calls'] for z in rows),sum(z['total'] for z in rows),sum(z['missing'] or 0 for z in rows)) for n,rows in split_usage(usage).items()])
    journal=P/'A0fix'; c=db(journal)
    rawrecs={i:(q,s) for i,q,s in calls(journal)}
    artifacts={k:json.loads(v) for k,v in c.execute("select id,value from artifacts where id like '%/distill/%'")}
    rows=[]
    for r in J(journal/'rounds.json'):
        n=r['round'];stats=Counter()
        for z in r['items']:
            k=z['qid'];art=artifacts[f'{n}/distill/{k}'];pp=z['parent_hard'];vs=art['variants']
            assert pp==art['parent_hard'] and all(v['delta']==v['pass'] for v in vs)
            wins=sum(v['hard'] for v in vs)
            assert [v['slot'] for v in vs if v['hard']]==z['candidate_rescues']
            stats['parent']+=pp;stats['any']+=int(wins>0);stats['variant_pass']+=wins
            stats['mixed']+=int(0<wins<4);stats['allfail']+=int(not wins and not pp)
            stats['real_rescue']+=int(wins>0 and not pp);stats['lost_all']+=int(wins==0 and pp)
            stats['ops_fail_all']+=int(not wins and not pp and bool(art['ops']))
            dist=rawrecs[f'A0fix/{n}/distill/{k}/-'][0]['body']['messages'][-1]['content']
            assert 'PROMPT WRITING TECHNIQUE' in dist
            snippets=re.findall('<program>\n(.*?)\n</program>',dist,re.S)
            assert len(snippets)==4
            for v in vs:
                text=rawrecs[f"A0fix/{n}/train/{k}/{v['slot']}"][1]['content']
                assert text[:1200] in snippets
                pref=extract(text)
                stats['long']+=int(len(text)>1200)
                stats['passed_long']+=int(len(text)>1200 and v['hard'])
                stats['passed_before_block']+=int(v['hard'] and pref is not None and pref.start()>=1200)
                stats['passed_complete_block']+=int(v['hard'] and pref is not None and pref.end()<=1200)
            rows.append(dict(round=n,qid=k,parent=pp,**{'v'+str(v['slot']):v['hard'] for v in vs},wins=wins,rescue=int(not pp and wins>0),distill_headings=' | '.join(re.findall(r'^\[G.*',rawrecs[f'A0fix/{n}/distill/{k}/-'][1]['content'],re.M))))
        print(n,stats)
    save('training.csv',rows)
    cases=[]
    for item in C(W/'evidence/evidence_manifest.csv'):
        k=item['qid'];ev=J(W/f'evidence/case_{k}.json');src=ev['source'];pr=ev['parent'];q,s=rawrecs[src['parent_call']];v=artifacts[f'2/distill/{k}']
        assert k in T and q['qid']==k and q['round']==2 and q['prompt_skill_sha256'].startswith('dd3cbf09')
        assert pr['finish']==s['finish_reason'] and pr['hard']==v['parent_hard'] and pr['code'][:3000]==s['content'][:3000]
        assert ev['all_variants']==[{h:r[h] for h in ('slot','hard','pass')} for r in v['variants']]
        for vv in ev['variants']:
            assert vv['code'][:1500]==rawrecs[f"A0fix/2/train/{k}/{vv['slot']}"][1]['content'][:1500]
        dist=rawrecs[f'A0fix/2/distill/{k}/-'][0]['body']['messages'][-1]['content']
        reason=dist.split('Parent (current system prompt)')[1].split('reason=')[1].splitlines()[0]
        cases.append(dict(qid=k,kind=ev['category'],parent=pr['hard'],finish=pr['finish'],parent_chars=len(s['content']),excerpt_shortened=int(len(s['content'])>3000),reason=reason,variants=' '.join(str(vv['slot']) for vv in ev['variants']),pass_slots=' '.join(str(u['slot']) for u in v['variants'] if u['hard'])))
    print('evidence',Counter(z['kind'] for z in cases),Counter(z['finish'] for z in cases),sum(z['excerpt_shortened'] for z in cases),sum(len(z['variants'].split()) for z in cases))
    save('evidence.csv',cases)
def split_usage(usage):
    d=defaultdict(list)
    for z in usage:d[z['arm']].append(z)
    return d
if __name__=='__main__':
    optim()
    evolution()

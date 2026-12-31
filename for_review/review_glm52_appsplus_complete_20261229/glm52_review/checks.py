"""Additional falsification checks. Descriptive statistics on existing samples."""
from behavior import *
from lineage import vals,haspre
def norm(s):return ' '.join(re.sub(r'def \w+\(\):','',s).split())
def multi(k):
    return bool(re.search(r'(?:any (?:one|order|valid|suitable|correct|answer|solution)|(?:several|multiple|many) (?:possible |valid |correct )?(?:answers|solutions)|(?:print|output|return) (?:any|one of)|absolute or relative|relative or absolute|absolute error|relative error|error (?:does not|should not|not|must not) exceed)',D[k]['question'],re.I))
def hint(r):
    return bool(re.search(r'\b(?:example|sample|trace|verification|verify|check|testcase)s?\b|✓',r['content'][:max(0,r['pre'])],re.I))
def run():
    import random
    hist=json.loads(db(P/'A0fix').execute("select v from meta where k='manifest'").fetchone()[0])
    order=sorted(hist['fail_pool'],key=int)
    random.Random(42).shuffle(order)
    assert order[:280]==[z['qid'] for path in (P/'A0fix',X/'A0fix') for r in J(path/'rounds.json') for z in r['items']]
    ref=J(O/'harness_v2/reference_validation.json')
    assert len(ref)==291 and {z['qid'] for z in ref if not z['ref_hard']}==bad and len(bad)==13
    orig=[J(f) for f in (O/'harness_audit').glob('*.json') if f.stem.isdigit()]
    assert len(orig)==291 and not any(r['ref_official']['hard'] for r in orig)
    for n in (1,2):
        ops=[json.loads(v) for _,v in db(P/'A2').execute('select id,value from artifacts where id like ?',(f'{n}/distill/%',))]
        print('A2 no passing demonstration',n,sum(len(z['ops']) for z in ops if not z['parent_hard'] and not any(v['hard'] for v in z['variants'])),sum(len(z['ops']) for z in ops))
    print('normalized matches')
    for Z in [T,V]:
        seen={norm(z['question']) for z in Z.values()}
        assert not any(norm(z['question']) in seen for z in D.values())
    print('checking kind')
    assert {k for k,v in D.items() if isinstance(json.loads(v['test_code'])['stdin'][0],str)}==G['stdin']
    assert {k for k,v in V.items() if isinstance(json.loads(v['test_code'])['stdin'][0],str)}==set(scores(W/'gate'))
    print('reasoning nonempty',[(i,sum(bool(s.get('reasoning_content')) for f in paths[i] for _,q,s in calls(f))) for i in [a,b]])
    x,y=read(a),read(b)
    std=sorted(both(x,y,G['stdin']),key=int)
    group(std,x,y,multi)
    print('strict',pairs(x,y,[k for k in std if k in G['1965'] and not multi(k) and not visible(k) and x[k]['finish']==y[k]['finish']=='stop']))
    print('remove missing finish',pairs(x,y,[k for k in D if y[k]['finish']]))
    print('example word',sum(hint(x[k]) for k in std),sum(hint(y[k]) for k in std));group(std,x,y,lambda k:(hint(x[k]),hint(y[k])))
    save('sensitivity.csv',[dict(qid=k,visible=int(visible(k)),ambiguous_wording=int(multi(k)),skillopt_check=int(hint(x[k])),ar1_check=int(hint(y[k])),strict=int(k in G['1965'] and not multi(k) and not visible(k) and x[k]['finish']==y[k]['finish']=='stop')) for k in std])
    print('case labels',[(k,visible(k),multi(k)) for k in '1221 2625 3727 4245 2346 3920 2270 4751'.split()])
    print('Selection preface comparisons')
    z=vals(K/'steps/step_0009/selection_eval');w=vals(K/'steps/step_0015/selection_eval')
    print(Counter((haspre(z[k]),haspre(w[k]),w[k]['hard']-z[k]['hard']) for k in z))
    prev=set(scores(W/'gate'))
    for n in [0,1,3,4,8,9,11,15,16,18]:
        u=vals(K/(f'steps/step_{n:04d}/selection_eval' if n else 'selection_eval_baseline'))
        print(n,sum(v['hard'] for k,v in u.items() if k in prev),sum(haspre(v) for k,v in u.items() if k in prev))
    print('selection vs gate (different wrappers)',pairs(w,scores(W/'gate'),prev))
    print('AR1 contrasts')
    variants=[];records=[json.loads(line) for line in (W/'evidence/evidence_input.jsonl').read_text().splitlines()]
    for d in [W/'diagnosis',W/'diagnosis/revise_journal.sqlite']:
        q=next(calls(d))[1];text=q['body']['messages'][-1]['content']
        print(text.count('excerpt clipped at 1500'),text.count('excerpt clipped at 3000'))
        for row in records:
            block=text.split("### Case "+str(row['qid'])+"  (category:")[1].split('### Case')[0]
            assert 'finish='+row['parent']['finish'] in block
            for v in row['variants']:
                assert f"Variant slot {v['slot']}: hard={v['hard']}, pass_rate={v['pass']:.3f}, delta_vs_parent={v['delta']:+.3f}" in block
                if d==W/'diagnosis':
                    true=v['pass']-row['parent']['soft'];p=v['delta']
                    assert p==v['pass']
                    variants.append(dict(qid=row['qid'],slot=v['slot'],parent=row['parent']['soft'],variant=v['pass'],displayed=round(p,3),correct=round(true,3),different=int(abs(p-true)>1e-6),opposite=int(p>0 and true<0)))
    print('delta mismatch',len(variants),sum(r['different'] for r in variants),sum(r['opposite'] for r in variants))
    save('contrasts.csv',variants)
    print('A0fix evidence visibility')
    journal=P/'A0fix';c=db(journal)
    artifacts={k:json.loads(v) for k,v in c.execute("select id,value from artifacts where id like '%/distill/%'")}
    rc={i:s['content'] for i,q,s in calls(journal) if q['role']=='train'}
    stats=Counter();audit=[]
    for i,v in sorted(artifacts.items()):
        n,_,k=i.split('/')
        good=[r['slot'] for r in v['variants'] if r['hard']]
        res=int(not v['parent_hard'] and bool(good))
        complete=[];before=[]
        for slot in good:
            text=rc[f"A0fix/{n}/train/{k}/{slot}"];m=extract(text)
            if m and m.end()<=1200:complete.append(slot)
            if m and m.start()>=1200:before.append(slot)
        stats[n,res,bool(complete)]+=1
        audit.append(dict(round=n,qid=k,rescue=res,passes=len(good),complete_in_1200=len(complete),first_block_beyond_1200=len(before)))
    print(stats);save('excerpts.csv',audit)
    for item in (P/'A0fix',P/'A2',X/'A0fix'):
        for rnd in J(item/'rounds.json'):
            n=rnd['round'];g=rnd['gate'];z={q['qid']:s['content'] for i,q,s in calls(item) if q['round']==n and q['role']=='gate'}
            print(item.name,n,'gate no input calls',sum(not re.search(r'\b(?:input|stdin|readline|open\(0)',s) for s in z.values()),'class',sum('class Solution' in s for s in z.values()))
    for index in [1,2]:
        rows=J(P/'A0fix/rounds.json')[index-1]['items']
        non=[r for r in rows if isinstance(json.loads(T[r['qid']]['test_code'])['stdin'][0],list)]
        print('non-stdin',index,len(non),sum(not t['parent_hard'] and not t['candidate_rescues'] for t in non))
    print('test 559 vs AR1 dev + formal')
    dev=read('dev')
    print(Counter((x[k]['hard'],dev[k]['hard'],y[k]['hard']) for k in G['559']))
    print('s0 cache size',len(J(next((raw/'glm_aux').glob('**/train_s0_cache.json')))))
if __name__=='__main__':run()

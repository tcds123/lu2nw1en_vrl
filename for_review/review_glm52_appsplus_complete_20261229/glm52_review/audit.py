"""Offline audit. Python >=3.9, stdlib only. No network or execution of model code."""
import csv, hashlib, json, math, re, sqlite3, statistics as st, difflib
from collections import Counter,defaultdict
from pathlib import Path
out=Path(__file__).resolve().parent
pkg=out.parent/'review_glm52_appsplus_complete_20261229'
raw=pkg/'raw'
W=next((raw/'ar1').glob('weekend_*'))
O=next((raw/'offline').glob('offline*'))
E=raw/'evolver'
F=E/'stage5_formal_20261219'
P=E/'stage5_a2_main_v1'
X=E/'stage5_a2_ext_v1'
K=next((raw/'skillopt').glob('run_*'))
S=pkg/'core/skills'
def J(f): return json.loads(f.read_text())
def C(f):
    with f.open() as h: return list(csv.DictReader(h))
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def db(path):
    return sqlite3.connect((path/'journal.sqlite' if path.is_dir() else path).as_uri()+'?mode=ro&immutable=1',uri=True)
def scores(path):
    with db(path) as c: return json.loads(c.execute('select value from rounds where round=1').fetchone()[0])['scores']
def calls(path):
    with db(path) as c:
        for i,q,s in c.execute('select id,request,response from calls'):
            yield i,json.loads(q),json.loads(s)
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def data(split): return {r['id']:r for r in J(raw/'data/appsplus_seed42_boltonsplit'/split/'items.json')}
T,V,D=map(data,('train','val','test'))
assert len(set(T)|set(V)|set(D))==3944
meta={r['qid']:r for r in C(next((pkg/'core/data').glob('*.csv')))}
a,b='skillopt','ar1'
arms=['s0','a0','a1','p',b,a]
paths={i:[F/f'TEST_EVAL/journal_{i}.sqlite'] for i in ['s0','a0','a1',a]}
paths.update(p=[W/'verify241_parent/P',W/'parent_control_1965/P',W/'parent_control_559rt/Pr'],
             ar1=[W/'mini241/AR1',W/'test1965/AR1',W/'test559rt/AR1r'],
             dev=[W/'mini559/AR1'],hist=[P/'mini_eval/A0fix_dev'],a2=[P/'mini_eval/A2_dev'],ext=[X/'mini_eval/A0fix_ext_dev'])
files=dict(s0=S/'S0.md',a0=next(S.glob('A0_*')),a1=next(S.glob('A1_*')),skillopt=K/'best_skill.md',p=S/'A0fix_final.md',ar1=S/'candidate_AR1.md',ext=S/'A0fix_ext_final.md',a2=S/'A2_final.md')
files.update(dev=files[b],hist=files['p'])
hv={(r['arm'],r['qid']):int(r['hard']) for f in O.glob('harness_v2_glm_rescore*.csv') for r in C(f)}
bad=set(J(O/'results_ref_audit.json')['items'])
def extract(s):
    p='\x60'*3
    return re.search(p+r'python\s*(.*?)\s*'+p,s,re.I|re.S) or re.search(p+r'\s*(.*?)\s*'+p,s,re.S)
def failure(r):
    s=r['why']
    if r['hard']<0:return 'infra'
    if r['hard']:return 'pass'
    if r['finish']=='length':return 'length'
    if r['finish'] is None:return 'no_finish'
    if s.startswith('nonzero'):return 'runtime'
    if 'timeout' in s.lower():return 'timeout'
    if s.startswith('stdout mismatch'):
        parts=s.split('--- got ---\n')[-1].split('\n--- want ---\n')
        if len(parts)==2:
            g,w=parts
            if not g.strip():return 'empty_stdout'
            if g.split()==w.split() or g.lower()==w.lower(): return 'case_or_space'
            try:
                if list(map(float,g.split()))==list(map(float,w.split())):return 'numeric_repr'
            except ValueError:pass
        return 'stdout_other'
    return 'other'
def read(arm,verbose=False):
    rec={};info=Counter();skill=files[arm].read_text()
    for path in paths[arm]:
        sc=scores(path)
        for _,q,s in calls(path):
            k=str(q['qid']);body=q['body'];m=body['messages'];sy,us=[z['content'] for z in m]
            if arm in arms:
                assert q['parent_sha256']==sha(skill) and sha(sy)==q['prompt_skill_sha256'] and skill.strip() in sy
                assert body['model']==s['model']=='glm-5.2' and body['temperature']==0 and body['max_tokens']==16384
                assert body['chat_template_kwargs']['enable_thinking'] is False
            assert k not in rec and k in sc and D[k]['question'].strip() in us
            info[sha(sy)[:8],q['parent_sha256'][:8],q['prompt_skill_sha256'][:8],skill.strip() in sy,sha(sy)==q['prompt_skill_sha256']]+=1
            r=sc[k];u=s['usage'] or Counter();val=-9 if r['infra'] else int(r['hard'])
            txt=s['content'] or '';match=extract(txt);code=match.group(1).strip() if match else txt.strip()
            z=dict(hard=val,c0=hv.get((arm,k),val),why=r['reason'],soft=r['soft'],finish=s['finish_reason'],
                   content=txt,code=code,pre=len(txt[:match.start()].strip()) if match else -1,
                   blocks=len(re.findall('\x60\x60\x60python',txt,re.I)),prompt=u['prompt_tokens'],completion=u['completion_tokens'],has_usage=int(bool(s['usage'])),
                   user=sha(us),wrapper=sha(sy.replace(skill.strip(),'--')),config=(q['route'],s['model'],json.dumps({f:v for f,v in body.items() if f!='messages'},sort_keys=True)),attempt=q.get('attempt'))
            z['err']=failure(z);rec[k]=z
            if arm in arms:
                assert val==int(meta[k]['orig_'+arm]) and z['c0']==int(meta[k]['c0_'+arm])
                assert (meta[k]['kind']!='stdin')==((arm,k) in hv)
        assert set(sc)<=set(rec)
    if verbose:print(arm,sha(skill)[:8],info,Counter(z['attempt'] for z in rec.values()))
    return rec
def pairs(x,y,ks,proto='hard'):
    v=Counter((x[k][proto],y[k][proto]) for k in set(x)&set(y)&set(ks) if min(x[k][proto],y[k][proto])>=0)
    w,l=v[1,0],v[0,1];n=sum(v.values());d=w-l;m=w+l
    p=min(1,2*sum(math.comb(m,i) for i in range(min(w,l)+1))/2**m)
    half=1.96*math.sqrt((m-d*d/n)/(n*(n-1)))*100 if n>1 else 0
    return dict(n=n,x=v[1,1]+w,y=v[1,1]+l,both=v[1,1],win=w,lose=l,neither=v[0,0],net=d,pp=round(100*d/n,3),lo=round(100*d/n-half,3),hi=round(100*d/n+half,3),p=round(p,5) if p>0.001 else '%.3g'%p)
def panel():
    mini=set(scores(paths[b][2]));verify=set(scores(paths[b][0]));test=set(scores(paths[b][1]))
    assert set(D)==mini|verify|test and [len(d) for d in (mini,verify,test)]==[559,241,1965]
    return {'full':set(D),'2206':test|verify,'1965':test,'241':verify,'559':mini,'no13':set(D)-bad,**{k:{q for q,r in meta.items() if r['kind']==k} for k in sorted(set(z['kind'] for z in meta.values()))}}
G=panel()
def split_by(ks,f):
    z=defaultdict(set)
    for k in ks:z[f(k)].add(k)
    return dict(sorted(z.items(),key=lambda t:str(t[0])))
def group(ks,x,y,f):
    h=split_by(ks,f)
    for o,v in h.items():
        t=pairs(x,y,v);print(o,*[t[k] for k in ['n','x','y','win','lose','net','pp']])
def losers(x,y,ks):
    counts=defaultdict(lambda:[0,0])
    for k in ks:
        if x[k]['hard']+y[k]['hard']!=1: continue
        i=y[k]['hard'];r=x[k] if i else y[k]
        counts[r['err']][i]+=1
    return dict(counts)
def audit():
    R={i:read(i,True) for i in paths}
    x,y=R[a],R[b];std=G['stdin']
    assert all(set(R[i])==set(D) for i in arms)
    print('configs',len({v['config'] for i in arms for v in R[i].values()}),'user discrepancies',sum(len({R[i][k]['user'] for i in arms})>1 for k in D),'wrappers',Counter(v['wrapper'][:8] for i in arms for v in R[i].values()))
    print('missing',[(k,{i:R[i][k]['hard'] for i in arms},r['why'],r['finish']) for k,r in x.items() if r['hard']<0])
    rows=[]
    for i,r in R.items():
        ls=list(r.values())
        print(i,len(r),sum(v['hard']==1 for v in ls),sum(v['c0']==1 for v in ls),sum(v['prompt'] for v in ls),sum(v['completion'] for v in ls),Counter(v['finish'] for v in ls),Counter(v['err'] for v in ls), 'pre0/pre>0/pre med',sum(v['pre']==0 for v in ls),sum(v['pre']>0 for v in ls),st.median(v['pre'] for v in ls),'multi',sum(v['blocks']>1 for v in ls))
    for i,j in [(a,b),(a,'s0'),(b,'s0'),(b,'p'),(a,'p'),('a0','s0'),('p','s0'),('a1','s0'),('dev','hist'),('dev',b),('hist','p'),(a,'a2'),('a2','hist'),('ext','hist'),(a,'dev'),('p','a0')]:
        for g,ks in G.items():
            if i not in arms or j not in arms:
                if g!='559':continue
            for proto in ['hard','c0'] if i in arms and j in arms else ['hard']:
                row=dict(left=i,right=j,group=g,protocol=proto,**pairs(R[i],R[j],ks,proto));rows.append(row)
                if (i==a and j==b) or g in ('full','559'):print(*row.values())
    save('pairs.csv',rows)
    print('failures',losers(x,y,D),losers(x,y,std),losers(y,R['p'],std))
    print('difficulty',Counter(r['difficulty'] for r in D.values()))
    for f in [lambda k:D[k]['difficulty'],lambda k:meta[k]['n_cases'],lambda k:sum(R[i][k]['hard'] for i in ['s0','a0','a1','p']),lambda k:(x[k]['pre']>0,y[k]['pre']>0),lambda k:(x[k]['finish'],y[k]['finish'])]:
        group(std,x,y,f);print()
    for proto in ['hard','c0']:
        for i in [a,b]:
            print(proto,i,'unique',sum(r[k][proto]==1 and all(R[j][k][proto]==0 for j in arms if i!=j) for r in [R[i]] for k in D))
    rows=[]
    for k in sorted(D,key=int):
        d=dict(qid=k,kind=meta[k]['kind'],subset=next(g for g in ['559','241','1965'] if k in G[g]),difficulty=D[k]['difficulty'],n_cases=meta[k]['n_cases'],bad_ref=int(k in bad))
        for i in paths:
            if k in R[i]:
                for h in (['hard','c0','err','finish','pre','blocks','completion','has_usage','soft'] if i in arms else ['hard']):d[i+'_'+h]=R[i][k][h] if h!='completion' or R[i][k]['has_usage'] else ''
            else: d[i+'_hard']=''
        d['orig_delta']=x[k]['hard']-y[k]['hard'] if x[k]['hard']>=0 else ''
        d['c0_delta']=x[k]['c0']-y[k]['c0'] if x[k]['c0']>=0 else ''
        d['loser']=y[k]['err'] if d['orig_delta']==1 else x[k]['err'] if d['orig_delta']==-1 else ''
        rows.append(d)
    save('items.csv',rows)
    save('disagreements.csv',[d for d in rows if d['loser']])
if __name__=='__main__': audit()

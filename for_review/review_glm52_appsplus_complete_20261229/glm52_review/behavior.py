"""Descriptive proxies. No program execution. Allows reviewing one item with python3 behavior.py QID."""
from audit import *
import sys,functools
patterns={
'DSU':r'\bclass\s+(?:DSU|UnionFind)|\bdef (?:find|root)\w*\(.*\n(?:.*\n){0,8}.*(?:parent\[|par\[|\bp\[|\bunion\b)',
'bitmask':r'\bmask\b.*<<|<<.*\bmask\b|\bfor mask in range',
'binary_search':r'\bbisect(?:_left|_right)?\b|\bwhile +\w+ *[<>]=? *\w+\s*:\s*\n\s*(?:m|mi|md|mid|middle)\s*=.*(?:// *2|>> *1)',
'DP':r'\bdp\w*\[|\bdef dp\w*\(|lru_cache',
'graph_queue':r'\b(?:dfs|bfs|deque|heappush|heappop)\b',
'mod':r'\bmod\b|10\s*\*\*\s*9\s*\+\s*[79]|1000000007|998244353',
'sort_count':r'\b(?:Counter|defaultdict|sort|sorted)\b',
}
@functools.lru_cache(maxsize=None)
def tags(s):return [name for name,p in patterns.items() if re.search(p,s,re.I)]
def visible(k):
    t=json.loads(D[k]['test_code'])
    q=' '+' '.join(D[k]['question'].split())+' '
    return all((' '+' '.join(str(z).split())+' ') in q for z in t['stdin']+t['stdout'])
def tag(k):return (tags(D[k]['raw_solution']) or ['other'])[0]
def both(x,y,keys):
    for k in keys:
        if x[k]['hard']>=0 and y[k]['hard']>=0:yield k
def pref(r):return int(r['pre']>0)
def trans(x,y,ks):
    m=Counter()
    for k in both(x,y,ks):
        u,v=x[k],y[k]
        if u['pre']<0 or v['pre']<0 or u['finish']!='stop' or v['finish']!='stop':continue
        if pref(u)==pref(v):continue
        if not pref(u):u,v=v,u
        m[u['hard'],v['hard']]+=1
    print('paired preface first / direct second',sum(m.values()),m)
def analysis():
    R={i:read(i) for i in [a,b,'dev','hist','p','a2','ext','s0','a0','a1']}
    x,y=R[a],R[b]
    std=set(both(x,y,G['stdin']));mn=G['559']&std
    print('std',len(std),'mini',len(mn))
    for i,r in R.items():
        t=[r[k] for k in std&set(r)]
        print(i,len(t),sum(z['hard'] for z in t),'pref',sum(map(pref,t)),sum(z['pre']==0 for z in t),'{}+ blocks'.format(sum(z['blocks']>=2 for z in t)), 'median',st.median(z['completion'] for z in t),st.median(z['pre'] for z in t),'sum pre chars',sum(max(z['pre'],0) for z in t),'class Solution',sum('class Solution' in r[k]['code'] for k in G['class_solution']&set(r)))
    print('Visibility');group(std,x,y,visible)
    group(std,x,y,tag)
    narrow=['DSU','binary_search','bitmask']
    print('narrow',pairs(x,y,[k for k in std if any(j in narrow for j in tags(x[k]['code'])+tags(y[k]['code']))]))
    for nm in patterns:
        print(nm,'code present',*[sum(nm in tags(r[k]['code']) for k in std) for r in [x,y]], 'qids where winner alone has pattern',*[sorted([k for k in std if r[k]['hard']>s[k]['hard'] and nm in tags(r[k]['code']) and nm not in tags(s[k]['code'])],key=int)[:9] for r,s in [(x,y),(y,x)]])
    print('same prompt/style');trans(y,R['dev'],mn);trans(R['p'],R['hist'],mn)
    print('no finish',[(k,y[k]['hard'],x[k]['hard']) for k in std if y[k]['finish'] is None])
    for i,j in [(a,b),(b,'p'),(a,'a2'),('a2','hist')]:
        r,s=R[i],R[j];ks=std&set(s);print('style',i,j)
        group(ks,r,s,lambda k:('no match' if min(r[k]['pre'],s[k]['pre'])<0 else str((pref(r[k]),pref(s[k])))))
        print('all failed',losers(r,s,ks))
        print('both one stop',pairs(r,s,[k for k in ks if r[k]['blocks']==s[k]['blocks']==1 and r[k]['finish']==s[k]['finish']=='stop']))
    for i in [a,b]:
        print(i,'reveal',[(k,R[i][k]['hard'],R[i][k]['c0']) for k in list(sorted(G['class_solution'],key=int)) if R[i][k]['c0']!=R[i][k]['hard']][:10])
    print('repeated 559',Counter((x[k]['hard'],y[k]['hard']+R['dev'][k]['hard']) for k in G['559']))
    print('S0 split');group(std,x,y,lambda k:R['s0'][k]['hard'])
    for proto in ['hard','c0']:
        for i in [a,b]:
            print(i,proto,'class vs fn',[(g,sum(R[i][k][proto] for k in G[g])) for g in ['class_solution','fn_style']])
    rows=[]
    for k in sorted(std,key=int):
        row=dict(qid=k,primary=tag(k),visible=int(visible(k)),other_passes=sum(R[i][k]['hard'] for i in ['s0','a0','a1','p']),ref_tags=','.join(tags(D[k]['raw_solution'])),skillopt_tags=','.join(tags(x[k]['code'])),ar1_tags=','.join(tags(y[k]['code'])),skillopt_pre=x[k]['pre'],ar1_pre=y[k]['pre'],skillopt=x[k]['hard'],ar1=y[k]['hard'])
        rows.append(row)
    save('behavior.csv',rows)
def show(k,methods):
    print(k,D[k]['question'][:1250],D[k]['test_code'][:360])
    for i in methods:
        for path in paths[i]:
            if k not in scores(path):continue
            t,q,s=next((t,q,s) for t,q,s in calls(path) if q['qid']==k)
            z=scores(path)[k];print(i,t,z['hard'],z['reason'][:155])
            print(s['content'][:4100])
if __name__=='__main__':
    if len(sys.argv)>1:show(sys.argv[1],sys.argv[2:] or [a,b])
    else:analysis()

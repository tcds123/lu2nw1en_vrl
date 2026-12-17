#!/usr/bin/env python3
"""Round 3: Val-only offline replay. No generation/training; all candidate code only in Stage 5 jail."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

BASE = Path(__file__).resolve().parents[1]
APPS = Path('for_review/code/appsplus')
NATIVE = Path('for_review/code/skillopt_core/envs/appsplus/evaluator.py')
TRUNC = Path('data/OpenCodeInstruct/json2parquet_skillopt.py')
VAL = Path('data/appsplus_seed42_boltonsplit/val/items.json')
ARMS = Path('for_review/results/crossmodel_appsplus')
NONET = '/usr/lib/stage5/libstage5_nonet.so'
MODELS = ('glm-5.2', 'pro')
LIMITS = "import resource\nresource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))\nresource.setrlimit(resource.RLIMIT_FSIZE,(2**25,2**25))\nresource.setrlimit(resource.RLIMIT_NPROC,(512,512))\n"


def read(p):
    return json.loads(p.read_text())


def put(p, value):
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


@lru_cache(maxsize=None)
def compiled_selection(path, names):
    tree = ast.parse(path.read_text())
    body = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name in names:
            body.append(stmt)
        elif isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in stmt.targets):
            body.append(stmt)
    return compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec')


def selected(path, names, context=()):
    """Load named evaluator definitions only, avoiding model/API imports and hardcoded paths."""
    ns = dict(context)
    exec(compiled_selection(path, tuple(names)), ns)
    assert set(names) <= ns.keys(), (path, set(names) - ns.keys())
    return ns


def module(path):
    m = ModuleType(path.stem)
    m.__file__ = str(path)
    exec(compile(path.read_text(), str(path), 'exec'), m.__dict__)
    return m


class Jail:
    def __init__(self, root):
        self.root = root.resolve(strict=True)
        self.env = {'PATH':'/usr/bin:/bin', 'HOME':'/tmp', 'TMPDIR':'/tmp',
                    'LD_PRELOAD':NONET, 'STAGE5_NONET':'1'}
        self.cmd = ['/usr/sbin/chroot','--userspec=65534:65534',str(self.root),'/usr/bin/python3','-B']
        p = subprocess.run(self.cmd + ['-c', 'import os,socket\nassert os.getuid()==65534 and os.getgid()==65534\nassert not os.path.exists("/data") and not os.path.exists("/proc")\ntry: socket.socket()\nexcept PermissionError: print("stage5 uid=65534 network=blocked /data=absent /proc=absent")\nelse: raise RuntimeError("network available")'], cwd='/', env=self.env, capture_output=True, text=True, timeout=10)
        if p.returncode != 0 or not p.stdout.startswith('stage5 uid=65534 network=blocked'):
            raise RuntimeError(f'Jail unavailable: {p.stderr!r} {p.stdout!r}')
        self.probe = p.stdout.strip()

    def run(self, script, assets=None, stdin='', timeout=6, filename='driver.py'):
        # Fresh file-backed interpreter; assets is an explicit allowlist, never a glob.
        with tempfile.TemporaryDirectory(prefix='round3_', dir=self.root/'tmp') as td:
            host = Path(td)
            host.chmod(0o755)
            inner = '/tmp/' + host.name
            for name, data in (assets or {}).items():
                assert Path(name).name == name
                (host/name).write_text(data)
            (host/filename).write_text(script)
            launcher = LIMITS + f'import os, sys, runpy\nos.chdir({inner!r})\nsys.path.insert(0, {inner!r})\nrunpy.run_path({(inner+"/"+filename)!r}, run_name="__main__")\n'
            p = subprocess.run(self.cmd + ['-c', launcher], cwd='/', env=self.env,
                               input=stdin, text=True, errors='replace', capture_output=True, timeout=timeout)
            if p.returncode == 99 and 'stage5' in p.stderr.lower():
                raise RuntimeError('Stage 5 shim failure')
            return p


def validators(root):
    native = selected(root/NATIVE, ['extract_code','parse_test_pairs','_normalize_stdout','TIMEOUT_SECONDS'], {'re':re,'json':json})
    trunc = selected(root/TRUNC, ['truncate_test_code'], {'json':json})['truncate_test_code']
    common = dict(ast=ast, json=json, os=os, sys=sys, re=re, tempfile=tempfile)
    oracle = module(root/APPS/'appsplus_contract_oracle.py')
    return native, trunc, oracle, common


def runtime_status(p, prefix):
    if p.returncode:
        err = (p.stderr or '').strip().splitlines()
        kind = re.match(r'[a-zA-Z]+(?:Error|Exception)\b', err[-1]) if err else None
        return 'runtime:' + (kind.group() if kind else str(p.returncode))
    if prefix:
        return f'{prefix}'
    return 'ok'


def parse_legacy(stdout):
    try:
        return bool(json.loads(stdout.strip()).get('ok'))
    except Exception:
        return None


def parse_last(stdout):
    for line in reversed(stdout.splitlines()):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and 'ok' in row:
            return bool(row['ok'])
    return None


def finish(statuses, n, short=None):
    return {'hard': int(n>0 and len(statuses)==n and all(s=='pass' for s in statuses)),
            'n_expected': n, 'n_dispatched':len(statuses), 'status':statuses, 'short_circuit':short}


def decode(x):
    if isinstance(x,list):
        return [decode(v) for v in x]
    if isinstance(x,str):
        try:
            return json.loads(x)
        except ValueError:
            if x.startswith("'") and x.endswith("'"):
                return x[1:-1]
            if x == 'None':
                return None
            return x
    return x


# Independent: ordered recursive comparison, bool is not a number, numerics equal by value.
EQ = '''def _equal(a,b):
    if isinstance(a,bool) or isinstance(b,bool): return type(a) is type(b) and a == b
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        return len(a) == len(b) and all(_equal(x,y) for x,y in zip(a,b))
    if isinstance(a,dict) and isinstance(b,dict):
        return len(a) == len(b) and all(any(_equal(k,l) and _equal(v,w) for l,w in b.items()) for k,v in a.items())
    return a == b
'''
HDR = 'from typing import List, Dict, Set, Tuple, Optional\nimport heapq\nfrom collections import deque, defaultdict, Counter\n'
FRAME = 'ROUND3_DRIVER_RESULT '


def strict_record(out, idx):
    frames = [s for s in out.splitlines() if s.startswith(FRAME)]
    try:
        if len(frames)!=1:
            return 'missing_result' if not frames else 'duplicate_result'
        rec = json.loads(frames[0][len(FRAME):])
        if set(rec)!= {'case','ok'} or type(rec['case']) is not int or rec['case'] != idx or type(rec['ok']) is not bool:
            return 'invalid_result'
        return 'pass' if rec['ok'] else 'mismatch'
    except (ValueError, TypeError):
        return 'invalid_result'


class Eval:
    def __init__(self, root, jail):
        self.root, self.jail = root,jail
        self.native,self.trunc,self.oracle,self.common = validators(root)

    def stdin(self, pred, tc):
        code = self.native['extract_code'](pred)
        pairs = self.native['parse_test_pairs'](tc)
        n = len(pairs)
        if not code or not n:
            return finish([],n,'empty_code' if not code else 'no_tests')
        statuses=[]
        for s,want in pairs:
            try:
                p = self.jail.run(code, stdin=s, filename='solution.py')
            except subprocess.TimeoutExpired:
                statuses.append('timeout');continue
            norm = self.native['_normalize_stdout']
            statuses.append(runtime_status(p, None) if p.returncode else ('pass' if norm(p.stdout)==norm(want) else 'mismatch'))
        return finish(statuses,n)

    def legacy(self, which, pred, tc, q, starter='', stdin=None):
        attempts=[]
        is_d5 = which=='d5'
        def proxy(argv, **kw):
            p = Path(argv[-1]); name = '_d5_solution.py' if is_d5 else '_v2_solution.py'
            script = p.read_text()
            idx = int(p.stem.rsplit('_',1)[-1])
            try:
                r = self.jail.run(script, {name:(p.parent/name).read_text()}, timeout=kw['timeout'], filename=p.name)
            except subprocess.TimeoutExpired:
                attempts.append({'case':idx,'status':'timeout','last_ok':None,'whole_ok':None});raise
            last,whole = parse_last(r.stdout),parse_legacy(r.stdout)
            selected_ok = whole if is_d5 else last
            # One per-driver frame expected; retain only counts and booleans, not proprietary output.
            lines = r.stdout.strip().splitlines()
            status = runtime_status(r, None) if r.returncode else ('unparseable' if selected_ok is None else 'pass' if selected_ok else 'mismatch')
            attempts.append({'case':idx,'status':status,'last_ok':last,'whole_ok':whole,'stdout_lines':len(lines)})
            return r
        ext=self.native['extract_code']
        ctx = dict(self.common, subprocess=SimpleNamespace(run=proxy,TimeoutExpired=subprocess.TimeoutExpired,DEVNULL=subprocess.DEVNULL),
                   _skillopt_extract_code=ext, extract_code=ext, _oracle=self.oracle)
        def stdin_adapter(*_):
            result = stdin if stdin is not None else self.stdin(pred,tc)
            n=result['n_expected']; statuses=result['status']; pr=statuses.count('pass')/n if n else 0
            return dict(result,pass_rate=pr,code=ext(pred),soft=pr,fail_reason='',error_type='')
        if is_d5:
            ctx['appsplus_evaluate'] = stdin_adapter
            names = ['_D5_FN_HARNESS_PRE','_D5_TIMEOUT_PER_PAIR','_d5_extract_sig','_d5_coerce_arg','_d5_build_call','_evaluate_fn_call','_evaluate_d5']
            out=selected(self.root/APPS/'tf_skill_optimizer_appsplus.py',names,ctx)['_evaluate_d5'](pred,tc,q)
        else:
            ctx['_EV'] = SimpleNamespace(evaluate=stdin_adapter)
            names = ['FNCALL_TIMEOUT_PER_PAIR','_FN_PRELUDE','_sig_from_source','resolve_entry','_to_runtime_elem','_parse_expected','_raw_out','_run_pair','_unwrap_expected_v2','_call_shapes','evaluate_fncall','_mk','route_runtime','evaluate_v2']
            out=selected(self.root/APPS/'appsplus_eval_v2.py',names,ctx)['evaluate_v2'](pred,tc,q,starter,truncate=False)
        return {k:out.get(k) for k in ('hard','pass_rate','error_type','route')} | {'attempts':attempts}

    def strict(self, code, tc, spec, *, numeric_bool=False):
        try:
            obj = json.loads(tc); xs,ys=obj['stdin'],obj['stdout']
            n=max(len(xs),len(ys))
            if not n or len(xs)!=len(ys):
                return finish([],n,'missing_expected_pair')
            pairs=[]
            for s,t in zip(xs,ys):
                args, exp = ast.literal_eval(s),ast.literal_eval(t)
                if not isinstance(args,list):
                    return finish([],n,'invalid_arguments')
                pairs.append((decode(args),decode(exp[0] if isinstance(exp,list) and len(exp)==1 else exp)))
        except (ValueError,TypeError,SyntaxError,KeyError):
            return finish([],0,'invalid_case_data')
        if not code:
            return finish([],n,'empty_code')
        name = spec['entry_name']
        assert name.isidentifier()
        call = f'_c.Solution().{name}' if spec['entry_kind']=='class_method' else f'_c.{name}'
        statuses=[]
        for i,(args,exp) in enumerate(pairs):
            driver = f'''import json as _json
import sys as _sys
{EQ}
import _candidate as _c
_got = {call}(*{args!r})
_result = ((_got == {exp!r}) if {numeric_bool!r} and type(_got) in (int, bool) else _equal(_got, {exp!r}))
_sys.stdout.write('\\n' + {FRAME!r} + _json.dumps({{'case': {i}, 'ok': bool(_result)}}) + '\\n')
'''
            try:
                p=self.jail.run(driver, {'_candidate.py':HDR+'\n'+code})
            except subprocess.TimeoutExpired:
                statuses.append('timeout');continue
            statuses.append(runtime_status(p,None) if p.returncode else strict_record(p.stdout,i))
        return finish(statuses,n)


def inputs(root, round2, E):
    b=read(round2/'results/b1_contracts.json')
    specs={r['id']:r['contract'] for r in b['rows']}
    round2rows=[json.loads(l) for l in (round2/'results/b3_records.jsonl').read_text().splitlines()]
    old={(r['model'],r['step'],str(r['id'])):r for r in round2rows}
    v={str(x['id']):x for x in read(root/VAL)}
    assert len(old)==len(round2rows)==4059 and set(k[2] for k in old)<=v.keys() and len(specs)==21
    rt={q:E.trunc(v[q]['test_code']) for q in set(k[2] for k in old)}
    for q,tc in rt.items():
        a,b=map(json.loads,(v[q]['test_code'],tc))
        assert len(a['stdin'])==len(a['stdout']) and len(b['stdin'])==len(b['stdout'])>0
        if q in specs:
            assert Counter(zip(map(str,a['stdin']),map(str,a['stdout'])))==Counter(zip(b['stdin'],b['stdout']))
    return specs,old,v,rt


def replay(root, round2, E, out, workers):
    specs,old,v,rt=inputs(root,round2,E)
    paths=set(); jobs=[]
    refs=[{'id':q,**E.strict(v[q]['raw_solution'],rt[q],s)} for q,s in sorted(specs.items())]
    put(out/'reference_checks.json',refs)
    valid={r['id'] for r in refs if r['hard']}
    if specs.keys()-valid != {'4870','6775'}:
        raise SystemExit(f'Unexpected unvalidated reference contracts: {sorted(specs.keys()-valid)}')
    compat=E.strict(v['4870']['raw_solution'],rt['4870'],specs['4870'],numeric_bool=True)
    assert compat['hard']==1
    put(out/'reference_checks.json',{'strict':refs,'4870_python_bool_int_compat':compat,
        '6775_excluded_sensitivity':'stored expected 0 contradicts prompt and reference (decoded grid has one island)'})
    for m in MODELS:
        for step in sorted({k[1] for k in old if k[0]==m}):
            where='selection_eval_baseline' if step==0 else f'steps/step_{step:04d}/selection_eval'
            p=root/ARMS/m/'skillopt_train'/where/'results.json'
            paths.add(p)
            rr=read(p)
            assert len(rr)==99 and len({str(r['id']) for r in rr})==99
            for x in rr:
                q=str(x['id']); r=old[m,step,q]
                assert x['question']==v[q]['question'] and sha(x['response'])[:16]==r['resp_sha'] and sha(x['code'] or '')[:16]==r['code_sha']
                jobs.append((m,step,q,x,r))
    assert len(jobs)==4059
    def run(job):
        m,s,q,x,oldrow=job; p=x['response']; t=rt[q]; question=x['question']
        result=dict(model=m,step=s,id=q,group='function' if q in specs else 'other',
                    code_sha=oldrow['code_sha'], stored=int(x['hard']),
                    round2={k:oldrow['evals'][k]['hard'] for k in ('d5','v2')})
        if q in specs:
            code=E.native['extract_code'](p)
            assert code==x['code'], (m,s,q)
            result['d5']=E.legacy('d5',p,t,question)
            result['v2']=E.legacy('v2',p,t,question)
            result['contract']=E.strict(code,t,specs[q])
        else:
            result['contract']=E.stdin(p,t)
            # Validate routes without running identical stdin programs again.
            result['d5']=E.legacy('d5',p,t,question,stdin=result['contract'])
            result['v2']=E.legacy('v2',p,t,question,stdin=result['contract'])
        return result
    put(out/'replay_inputs.json', {'jail_probe':E.jail.probe, 'workers':workers, 'input_hashes':{
        str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths|{root/VAL,root/NATIVE,root/TRUNC,root/APPS/'appsplus_eval_v2.py',root/APPS/'appsplus_contract_oracle.py',root/APPS/'tf_skill_optimizer_appsplus.py'})},
        'round2_hashes':{p:hashlib.sha256((round2/'results'/p).read_bytes()).hexdigest() for p in ('b1_contracts.json','b3_records.jsonl')}})
    target=out/'contract_records.jsonl'
    with target.with_suffix('.jsonl.partial').open('w') as f, ThreadPoolExecutor(max_workers=workers) as ex:
        for i,r in enumerate(ex.map(run,jobs),1):
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
            if i%100==0:
                print(i,flush=True); f.flush()
    target.with_suffix('.jsonl.partial').replace(target)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--round2',type=Path);ap.add_argument('--jail',type=Path);ap.add_argument('--out',type=Path,default=BASE/'judging');ap.add_argument('--workers',type=int,default=8);ap.add_argument('--fixtures',action='store_true');a=ap.parse_args()
    root=a.repo.resolve(strict=True);jail=a.jail or root/'outputs/stage5_appsplus_jail_20261216';a.out.mkdir(parents=True,exist_ok=True)
    E=Eval(root,Jail(jail))
    if a.fixtures:
        from fixtures import run_fixtures
        put(a.out/'fixture_results.json', run_fixtures(E))
    else:
        if a.round2 is None: ap.error('--round2 required for selection replay')
        replay(root,a.round2,E,a.out,a.workers)

if __name__=='__main__': main()

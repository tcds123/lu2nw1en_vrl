#!/usr/bin/env python3
"""Independent fourth arm; require the completed, unchanged historical control."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import json

import numpy as np

import skill_historical_positive_control as H

R, P, L, S, N = H.R, H.P, H.L, H.S, H.N
ROOT = H.ROOT
ORIGINAL = ROOT/'outputs/skill_historical_positive_live_20261221'
EXTRA = ROOT/'outputs/skill_historical_initialization_20261221'
PILOT = ROOT/'outputs/skill_local_pilot_20261217_live_v3/s0_skill.md'
PILOT_HASH = '40c8886cc6889c009f1dcfb0f163b497659bf1ce50a79debbbc7a917d671f4d2'
ARMS = (*H.ARMS, 'pilot')


def setup():
    if not (ORIGINAL/'summary.json').is_file():
        raise R.StopRun('original 480-request experiment is not completed')
    m = S.load(ORIGINAL/'manifest.json')
    summary = S.load(ORIGINAL/'summary.json')
    if summary['stage'] != 'completed' or summary['n_attempts'] != 480:
        raise R.StopRun('original 480-request experiment is not completed')
    for rel, digest in m['code_sha256'].items():
        actual=R.hashed((ROOT/rel).read_bytes())
        if actual != digest:
            recovery=ORIGINAL/'alias_recovery.json'
            if (rel != 'scripts/skill_historical_positive_control.py' or not recovery.is_file()
                    or S.load(recovery)['runner_sha256'] != actual):
                raise R.StopRun(f'original code drift: {rel}')
    if R.hashed(N.TRAIN.read_bytes()) != m['train_sha256'] or R.hashed((H.ASSETS/'manifest.json').read_bytes()) != m['assets_sha256']:
        raise R.StopRun('original dataset or assets drift')
    H.freeze_assets()  # checks every frozen byte copy, never rewrites a different file
    if R.hashed(PILOT.read_bytes()) != PILOT_HASH:
        raise R.StopRun('pilot skill hash mismatch')
    raw = (H.ASSETS/'appsplus_historical_s0_system.md').read_text()
    middle = raw.partition('## Task Format\n')[0]
    template = middle.replace('solving stdin/stdout problems','solving problems') + '{skill_section}Output one complete Python code block and follow the explicitly stated task interface.'
    rows = {str(it['id']):it for it in S.load(N.TRAIN)}
    E = P.load_module('initialization_jail', P.R3/'scripts/replay.py')
    return m,rows,template,E.Eval(ROOT,E.Jail(P.S.DEFAULT_JAIL))


def cross(model_data, candidate, target):
    other = next(m for m in H.ROUTES if m != target)
    ids = sorted(set(model_data[target]) & set(model_data[other]))
    def d(m,q):
        x = model_data[m][q]
        return float(np.mean(np.subtract(x[candidate],x['pilot'])))
    values = np.array([d(other,q)-d(target,q) for q in ids])
    if not len(values):
        return {'n_qid':0}
    rng = np.random.default_rng(42)
    samp = values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
    return {'n_qid':len(ids),'other_minus_source_effect_pp':float(100*values.mean()),
            'ci95_pp':(100*np.quantile(samp,[.025,.975])).tolist()}


def analyze(verdicts, manifest):
    idx = {(x['model'],x['arm'],x['qid'],x['rep']):x['hard'] for x in verdicts}
    report, complete = {},{}
    for route in ('all',*H.QUOTA):
        ids = [e['qid'] for r, seq in manifest['panel'].items() if route in ('all',r) for e in seq]
        report[route], complete[route] = {},{}
        for model in H.ROUTES:
            data = {q:{a:[idx[model,a,q,i] for i in range(H.N_REP)] for a in ARMS} for q in ids}
            data = {q:v for q,v in data.items() if all(None not in points for points in v.values())}
            complete[route][model] = data
            mat = {a:[d[a] for d in data.values()] for a in ARMS}
            pairs = [('s0','pilot'),('pilot','glm'),('pilot','pro'),('pro','glm')]
            report[route][model] = {'n_planned':len(ids),'n_complete':len(data),'excluded':sorted(set(ids)-set(data)),
                                     'arms':{a:{'passes':sum(map(sum,p)),'slots':2*len(p), 'flips':sum(x!=y for x,y in p)} for a,p in mat.items()},
                                     'paired':{f'{b}-{a}':H.paired(mat,a,b) for a,b in pairs} if data else {}}
        report[route]['transfer'] = {a:cross(complete[route],a,m) for a,m in zip(('glm','pro'),H.ROUTES)}
    return report


def original_receipts(m, rows, template, E):
    expected = S.load(ORIGINAL/'verdicts.json')
    paths = sorted(ORIGINAL.glob('calls-*.sqlite'))
    saved = {}
    for path in paths:
        with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
            for key, req in db.execute("select id, request from calls where status='receipt'"):
                if key in saved:
                    raise R.StopRun('duplicate original receipt key')
                saved[key] = json.loads(req)
    specs = {e['qid']:e for group in m['panel'].values() for e in group}
    keys = {f'{model}/{arm}/{rep}/{q}' for model in H.ROUTES for arm in H.ARMS for rep in range(H.N_REP) for q in specs}
    if len(expected)!=480 or {f"{r['model']}/{r['arm']}/{r['rep']}/{r['qid']}" for r in expected} != keys or set(saved)!=keys:
        raise R.StopRun('original verdict or receipt coverage mismatch')
    for q,e in specs.items():
        if R.hashed(E.trunc(rows[q]['test_code']).encode()) != e['runtime_sha256']:
            raise R.StopRun('case bytes drift')
    skills = {'s0':'',**{a:(H.ASSETS/f'{a}_best.md').read_text() for a in H.ARMS[1:]}}
    for key in keys:
        model,arm,_,q = key.split('/')
        text = skills[arm]
        if saved[key] != {'route':m['routes'][model],'role':'solver','body':H.request(model,template,text,rows[q],specs[q]['spec']), 'skill_sha256':R.hashed(text.encode())}:
            raise R.StopRun(f'original receipt request drift: {key}')
    return expected


def live(m, rows, template, E):
    old = original_receipts(m,rows,template,E)
    source = H.yaml.safe_load(L.CRED_FILE.read_text())['providers']
    transports = {}
    for model,route in m['routes'].items():
        p = source.get(model,{})
        if (p.get('model'),str(p.get('base_url','')).rstrip('/')) != (model,route) or not p.get('api_key'):
            raise R.StopRun(f'internal route not configured: {model}')
        transports[model] = L.make_transport({'model':model,'base_url':route,'api_key':p['api_key'],'aigc_user':p.get('aigc_user','')},timeout=150)
    S.freeze(EXTRA/'manifest.json',{'original_manifest_sha256':R.hashed((ORIGINAL/'manifest.json').read_bytes()),
                                   'runner_sha256':R.hashed(Path(__file__).read_bytes()),'pilot_sha256':PILOT_HASH,'max_new':160})
    text = PILOT.read_text()
    jobs = [[] for _ in range(8)]
    for route,seq in m['panel'].items():
        for i,e in enumerate(seq):
            jobs[i%8].extend((model, rep, route, e) for model in H.ROUTES for rep in range(H.N_REP))
    def worker(slot):
        values = []
        f = EXTRA/f'calls-{slot}.sqlite'
        f.touch(mode=0o600,exist_ok=True)
        cap = m['max_tokens']
        j = R.Journal(f,{'role_caps':{'solver':cap},'max_attempts':len(jobs[slot]),'max_reserved_tokens':(cap+48000)*len(jobs[slot]),'framing_reserve':1000},lambda *_:None)
        try:
            for model,rep,route,e in jobs[slot]:
                q = e['qid']; spec = e['spec']; it = rows[q]
                payload = {'route':m['routes'][model],'role':'solver','body':H.request(model,template,text,it,spec),'skill_sha256':PILOT_HASH}
                def send(k,p):
                    try:
                        return transports[model](k,p)
                    except L.LiveHttpError as exc:
                        if exc.status in (400,401,403,404):
                            raise R.StopRun(f'{model}: HTTP {exc.status}, check authorized route and decoding schema') from None
                        return {'infra':f'HTTP {exc.status}'}
                    except (L.LiveTransportError, TimeoutError, OSError):
                        return {'infra':'transport'}
                response = j.call(f'{model}/pilot/{rep}/{q}',payload,send)
                H.validate_response(payload,response)
                hard,signal,_ = P.judge(E,{**it,'runtime':E.trunc(it['test_code'])},spec,response)
                values.append({'model':model,'arm':'pilot','rep':rep,'route':route,'qid':q,'hard':hard,'signal':signal,
                               'finish_reason':response.get('finish_reason'),'response_label':response.get('model'),'reasoning_nonempty':bool((response.get('reasoning_content') or '').strip()),'usage':response.get('usage')})
        finally:
            j.db.close()
        return values
    with ThreadPoolExecutor(8) as pool:
        new = [x for part in pool.map(worker,range(8)) for x in part]
    N.dump(EXTRA/'verdicts.json',new)
    N.dump(EXTRA/'summary.json',{'stage':'completed','reused_original_slots':len(old),'pilot_slots':len(new),'report':analyze(old+new,m)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--authorized-internal',action='store_true')
    a = p.parse_args()
    values = setup()
    if not a.authorized_internal:
        print('Original experiment completed; fourth arm not started without authorization flag')
        return
    run_authorized(values)


def run_authorized(values=None):
    if values is None:
        values=setup()
    EXTRA.mkdir(exist_ok=True)
    with R.locked(EXTRA/'supervisor'):
        if (EXTRA/'summary.json').exists():
            raise R.StopRun('existing fourth-arm result; do not overwrite')
        live(*values)


if __name__=='__main__':
    main()

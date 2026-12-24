#!/usr/bin/env python3
"""Freeze historical skills and compare them on reference-verified Bolton Train only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
import sqlite3
from pathlib import Path
import time

import numpy as np
import yaml

import skill_scope_round as S
import skill_local_night as N

P, R, L, ROOT = N.P, N.R, N.L, N.ROOT
REVIEW = ROOT / 'for_review'
ASSETS = ROOT / 'docs/historical_skill_assets_20261221'
TEMPLATE = ROOT / 'rl/train/verl1/skill_evolution/code/skillopt/envs/appsplus/prompts/rollout_system.md'
MATH = REVIEW / 'archive/20261202'
ROUTES = {'glm-5.2': L.BASE_URL, 'deepseek-v4-pro': 'https://aimpapi.midea.com/t-aigc/llm-openai-api'}
CAP, N_REP = 16384, 2
QUOTA = {'stdin': 24, 'class_method': 10, 'top_function': 6}
ARMS = ('s0', 'glm', 'pro')


def freeze_assets():
    ASSETS.mkdir(exist_ok=True)
    assets = {}

    def save(name, data, source):
        path = ASSETS / name
        if path.exists() and path.read_bytes() != data:
            raise R.StopRun(f'frozen bytes differ: {path.name}')
        if not path.exists():
            path.write_bytes(data)
        assets[name] = {'sha256': R.hashed(data), 'bytes': len(data), 'source': source}
        return data

    def copy(name, path):
        return save(name, path.read_bytes(), str(path.relative_to(ROOT)))

    def diff(a, b, old, new):
        return ''.join(difflib.unified_diff(a.decode().splitlines(keepends=True),
                                            b.decode().splitlines(keepends=True), old, new)).encode()

    template = copy('appsplus_historical_template.md', TEMPLATE)
    baseline = template.decode().format(skill_section='').encode()
    archived = P.R3 / 'skills/pro_s0.md'
    if baseline != archived.read_bytes():
        raise R.StopRun('historical native wrapper mismatch')
    save('appsplus_historical_s0_system.md', baseline, 'native template formatted with empty skill_section; equals Round 3 pro_s0.md')
    trajectories = {}
    for key, model in zip(ARMS[1:], ('glm-5.2', 'pro')):
        folder = REVIEW / 'results/crossmodel_appsplus' / model / 'skillopt_train'
        zero = copy(f'{key}_s0_component.txt', folder / 'skills/skill_v0000.md')
        if zero:
            raise R.StopRun('expected empty archived baseline')
        best = copy(f'{key}_best.md', folder / 'best_skill.md')
        summ = S.load(folder / 'summary.json')
        origin = summ['best_origin']
        if (folder / 'steps' / origin / 'candidate_skill.md').read_bytes() != best:
            raise R.StopRun(f'{key}: winner and candidate differ')
        cfg = S.load(folder / 'config.json')
        rows = []
        old = zero
        parent = 's0'
        diffs = []
        for row in S.load(folder / 'history.json'):
            step = f"step_{row['step']:04d}"
            candidate = folder / 'steps' / step / 'candidate_skill.md'
            raw = candidate.read_bytes() if candidate.is_file() else None
            if raw is not None:
                diffs.append(f"\n# {step} from {parent}: {row['action']}\n".encode())
                diffs.append(diff(old, raw, parent, step))
            rows.append({k:row[k] for k in ('step','action','rollout_hard','selection_hard','best_score','current_origin','candidate_hash')} |
                        {'parent':parent,'candidate_file_sha256':R.hashed(raw) if raw is not None else None})
            if row['current_origin'] == step:
                if raw is None:
                    raise R.StopRun(f'missing accepted candidate {step}')
                old, parent = raw, step
            elif row['current_origin'] != parent:
                # End-of-epoch slow update is accounted separately, not a candidate edge.
                if not row['current_origin'].startswith('slow_update'):
                    raise R.StopRun(f'unrecognized parent {row["current_origin"]}')
                if row['step'] != summ['total_steps']:
                    raise R.StopRun('mid-trajectory slow update requires a parent asset')
        save(f'{key}_steps.diff', b''.join(diffs), str((folder/'history.json').relative_to(ROOT)))
        save(f'{key}_s0_to_best.diff', diff(zero, best, 's0', origin), 'archived component diff')
        trajectories[key] = {'winner':origin, 'selection_s0':summ['baseline_selection_hard'],
                             'selection_best':summ['best_selection_hard'], 'steps':rows,
                             'config':{k:cfg[k] for k in ('target_model','optimizer_model','skill_update_mode','train_size','sel_env_num','seed','qwen_chat_temperature','qwen_chat_max_tokens','max_completion_tokens','eval_test')}}
    s0 = copy('run_e_s0.md', MATH/'data/skills_s0/livemath_s0.md')
    folder = MATH/'outputs/fullrun_livemath/run_e'
    best = copy('run_e_best.md', folder/'best_skill_evolved.md')
    prefix, sep, tail = best.partition(b'## Meta-Option Literal-Text Matching')
    if prefix.strip() != s0.strip() or not sep or hashlib.md5(best.strip()).hexdigest()[:10] != '20d0197815':
        raise R.StopRun('Run E skill binding failed')
    save('run_e_added_section.md', sep+tail, 'exact final suffix; no normalization')
    save('run_e_s0_to_best.diff', diff(s0, best, 's0', 'run_e_best'), 'archived texts diff')
    S.freeze(ASSETS/'manifest.json', {'assets':assets,'skillopt':trajectories})


def build(out, E, offline_manifest=None):
    if N.TRAIN.resolve() != N.TRAIN:
        raise R.StopRun('unsafe Train source')
    rows = {str(x['id']): x for x in S.load(N.TRAIN)}
    train_hash = R.hashed(N.TRAIN.read_bytes())
    assets_hash = R.hashed((ASSETS/'manifest.json').read_bytes())
    panel = {k: [] for k in QUOTA}
    skips = Counter()
    if offline_manifest:
        old = S.load(offline_manifest)
        if (old['train_sha256'],old['assets_sha256']) != (train_hash,assets_hash):
            raise R.StopRun('preflight assets changed')
        panel, skips = old['panel'], old['skips_in_scan']
        for seq in panel.values():
            for e in seq:
                if R.hashed(E.trunc(rows[e['qid']]['test_code']).encode()) != e['runtime_sha256']:
                    raise R.StopRun('preflight case bytes changed')
    else:
        for q in sorted(rows, key=lambda q:R.hashed(f'historical-positive-v1/{q}'.encode())):
            sp, err = S.ref(E, rows[q])
            if err:
                skips[err] += 1
                continue
            route = sp['entry_kind'] if sp else 'stdin'
            if len(panel[route]) < QUOTA[route]:
                panel[route].append({'qid':q, 'spec':sp,'runtime_sha256':R.hashed(E.trunc(rows[q]['test_code']).encode())})
            if all(len(panel[k]) == n for k,n in QUOTA.items()):
                break
    if any(len(panel[k]) != n for k,n in QUOTA.items()):
        raise R.StopRun(f'insufficient Train route coverage: { {k:len(v) for k,v in panel.items()} }')
    manifest = {'panel':panel, 'skips_in_scan':dict(skips), 'train_sha256':R.hashed(N.TRAIN.read_bytes()),
                'assets_sha256':R.hashed((ASSETS/'manifest.json').read_bytes()),
                'code_sha256':{str(p.relative_to(ROOT)):R.hashed(p.read_bytes()) for p in
                               (Path(__file__).resolve(),Path(S.__file__),Path(N.__file__),Path(P.__file__),
                                Path(R.__file__),Path(L.__file__),P.R3/'scripts/replay.py')},
                'routes':ROUTES,'n_rep':N_REP,'max_tokens':CAP,'temperature':0.0,
                'points_total':len(ROUTES)*len(ARMS)*sum(QUOTA.values())*N_REP}
    if out is not None:
        S.freeze(out/'manifest.json',manifest)
    return manifest, rows


def request(model, template, skill, item, spec):
    # Keep original skill section serialization; replace legacy stdin-only envelope for all arms equally.
    system = template.format(skill_section=f'## Skill\n{skill.strip()}\n\n' if skill.strip() else '')
    # Both December formal Pro launch headers and the GLM patched path use this field.
    return {'model':model,'temperature':0.0,'max_tokens':CAP,'stream':True,
            'chat_template_kwargs':{'enable_thinking':False},
            'messages':[{'role':'system','content':system},
                        {'role':'user','content':item['question']+'\n\n'+P.contract_text(spec)}]}


def paired(matrix, base='s0', cand='glm'):
    # matrix[arm] is [qid, replicate] over the same eligible slots.
    a,b = np.array(matrix[base],dtype=float),np.array(matrix[cand],dtype=float)
    delta = (b-a).mean(axis=1)
    rng = np.random.default_rng(42)
    ci = np.quantile(delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1),[0.025,0.975])
    return {'n_qid':len(a), 'n_slots':int(a.size),'base_pass':int(a.sum()),'candidate_pass':int(b.sum()),
            'rescue':int(np.sum(b>a)),'regress':int(np.sum(a>b)), 'net':int((b-a).sum()),
            'delta_pp':float(delta.mean()*100),'ci95_pp':(ci*100).tolist(),
            'net_by_rep':(b-a).sum(axis=0).astype(int).tolist()}


def validate_response(payload, response):
    if response.get('infra'):
        return
    model = payload['body']['model']
    echo = response.get('model')
    alias = (payload['route'], model, echo) == (
        'https://aimpapi.midea.com/t-aigc/llm-openai-api', 'deepseek-v4-pro', 'deepseek_v4')
    if echo != model and not alias:
        raise R.StopRun(f'{model}: response model mismatch')


def live(out, E, m, rows, *, expected_saved=None):
    source = yaml.safe_load(L.CRED_FILE.read_text())['providers']
    transports = {}
    for model, route in ROUTES.items():
        p = source.get(model,{})
        if (p.get('model'),str(p.get('base_url','')).rstrip('/')) != (model,route) or not p.get('api_key'):
            raise R.StopRun(f'internal route not configured: {model}')
        transports[model] = L.make_transport({'base_url':route,'model':model,'api_key':p['api_key'],
                                               'aigc_user':p.get('aigc_user','')},timeout=150)
    raw = (ASSETS/'appsplus_historical_s0_system.md').read_text()
    # The preamble and task directions must not still prescribe stdin for function routes.
    middle = raw.partition('## Task Format\n')[0]
    assert 'expert competitive programmer solving stdin/stdout problems' in middle
    template = middle.replace('solving stdin/stdout problems','solving problems') + '{skill_section}Output one complete Python code block and follow the explicitly stated task interface.'
    skills = {'s0':'', **{a:(ASSETS/f'{a}_best.md').read_text() for a in ARMS[1:]}}
    jobs = [[] for _ in range(8)]
    for route, seq in m['panel'].items():
        for i, entry in enumerate(seq):
            q = entry['qid']
            for model in ROUTES:
                for rep in range(N_REP):
                    o = (i+rep) % len(ARMS)
                    for arm in ARMS[o:]+ARMS[:o]:
                        key = f'{model}/{arm}/{rep}/{q}'
                        jobs[i%8].append((key,model,arm,rep,route,q,entry['spec']))
    def payload_for(job):
        _,model,arm,_,_,q,spec = job
        return {'route':ROUTES[model],'role':'solver','body':request(model,template,skills[arm],rows[q],spec),
                'skill_sha256':R.hashed(skills[arm].encode())}

    if expected_saved is not None:
        count = 0
        for slot, planned in enumerate(jobs):
            by_key = {job[0]:job for job in planned}
            f = out/f'calls-{slot}.sqlite'
            with sqlite3.connect(f'file:{f}?mode=ro',uri=True) as db:
                for key,req,resp,status in db.execute('select id,request,response,status from calls'):
                    if status != 'receipt' or key not in by_key or not resp:
                        raise R.StopRun('unresolved or unplanned recovery receipt')
                    payload = payload_for(by_key[key])
                    if req != R.canonical(payload):
                        raise R.StopRun(f'recovery request drift: {key}')
                    validate_response(payload,json.loads(resp))
                    count += 1
        if count != expected_saved:
            raise R.StopRun(f'recovery receipt count {count} != {expected_saved}')
        print(f'Preflight verified {count} stored receipts; {m["points_total"]-count} unsent slots remain',flush=True)
    # One new request per slot. No retries, no retry of a prior ambiguous reservation.
    def worker(slot):
        values = []
        f = out/f'calls-{slot}.sqlite'
        f.touch(mode=0o600,exist_ok=True)
        j = R.Journal(f,{'role_caps':{'solver':CAP}, 'max_attempts':max(1,len(jobs[slot])),
                         'max_reserved_tokens':(CAP+48000)*max(1,len(jobs[slot])), 'framing_reserve':1000},lambda *_:None)
        try:
            for key,model,arm,rep,route,q,spec in jobs[slot]:
                payload=payload_for((key,model,arm,rep,route,q,spec))
                def send(k,p):
                    try:
                        return transports[model](k,p)
                    except L.LiveHttpError as e:
                        if e.status in (400,401,403,404):
                            raise R.StopRun(f'{model}: HTTP {e.status}, check authorized route and decoding schema') from None
                        return {'infra':f'HTTP {e.status}'}
                    except (L.LiveTransportError, TimeoutError, OSError):
                        return {'infra':'transport'}
                resp=j.call(key,payload,send)
                validate_response(payload,resp)
                task={**rows[q],'runtime':E.trunc(rows[q]['test_code'])}
                hard,signal,cases=P.judge(E,task,spec,resp)
                values.append({'model':model,'arm':arm,'rep':rep,'route':route,'qid':q,'hard':hard,'signal':signal,
                               'reasoning_nonempty':bool((resp.get('reasoning_content') or '').strip()),
                               'finish_reason':resp.get('finish_reason'),'response_label':resp.get('model'),'usage':resp.get('usage')})
        finally:
            j.db.close()
        return values
    with ThreadPoolExecutor(8) as pool:
        verdicts=[x for part in pool.map(worker,range(8)) for x in part]
    N.dump(out/'verdicts.json',verdicts)
    report={}
    for model in ROUTES:
        idx={(x['arm'],x['qid'],x['rep']):x['hard'] for x in verdicts if x['model']==model}
        report[model]={}
        for route in ('all',*QUOTA):
            qs=[e['qid'] for r,s in m['panel'].items() for e in s if route=='all' or route==r]
            keep=[q for q in qs if all(idx[a,q,i] is not None for a in ARMS for i in range(N_REP))]
            mat={a:[[idx[a,q,i] for i in range(N_REP)] for q in keep] for a in ARMS}
            report[model][route]={'excluded_qid':sorted(set(qs)-set(keep)),
                                  'comparisons':{f'{b}-{a}':paired(mat,a,b) for a,b in [('s0','glm'),('s0','pro'),('pro','glm')]} if keep else {}}
    N.dump(out/'summary.json',{'stage':'completed','results':report,'n_attempts':len(verdicts),
                              'infra_slots':sum(v['hard'] is None for v in verdicts)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--authorized-internal',action='store_true',help='without this flag, offline asset/panel freeze only')
    p.add_argument('--offline-manifest',type=Path,help='reuse reference preflight, never solver answers')
    p.add_argument('--resume-known-alias',action='store_true',help='recover the frozen 56-receipt Pro alias stop only')
    p.add_argument('--then-initialization',action='store_true')
    a=p.parse_args()
    out=a.out.absolute()
    if out.parent!=ROOT/'outputs' or out.resolve()!=out or not out.name.startswith('skill_historical_positive_'):
        p.error('dedicated outputs/skill_historical_positive_* directory required')
    if a.then_initialization and not (a.resume_known_alias and a.authorized_internal):
        p.error('initialization chain requires authorized recovery')
    out.mkdir(exist_ok=True)
    with R.locked(out/'supervisor'):
        summary=out/'summary.json'
        runner=str(Path(__file__).resolve().relative_to(ROOT))
        saved_count=None
        if a.resume_known_alias:
            if out != ROOT/'outputs/skill_historical_positive_live_20261221' or not a.offline_manifest:
                p.error('known alias recovery requires the original run and offline manifest')
            stop=S.load(summary)
            if stop != {'stage':'stopped','error':'StopRun: deepseek-v4-pro: response model mismatch'}:
                raise R.StopRun('not the expected frozen alias stop')
            original=S.load(out/'manifest.json')
            if original['code_sha256'][runner]!='1dac31440afc33f881f0e6783bf53d7575cfe963a0b8d440458a0bdd2332cd2c':
                raise R.StopRun('unexpected original runner version')
            saved_count=56
        elif summary.exists():
            raise R.StopRun('existing run summary; do not overwrite')
        freeze_assets()
        mod=P.load_module('historical_jail',P.R3/'scripts/replay.py')
        E=mod.Eval(ROOT,mod.Jail(P.S.DEFAULT_JAIL))
        # Rebuild in memory for exact comparison; never rewrite the original manifest.
        m,rows=build(None if a.resume_known_alias else out,E,a.offline_manifest)
        if saved_count is not None:
            recovered_sha=m['code_sha256'][runner]
            m['code_sha256'][runner]=original['code_sha256'][runner]
            if m != original:
                raise R.StopRun('frozen configuration drift')
        if a.authorized_internal:
            if saved_count is not None:
                S.freeze(out/'alias_recovery.json',{'verified_route':ROUTES['deepseek-v4-pro'],
                         'request_model':'deepseek-v4-pro','response_label':'deepseek_v4',
                         'evidence':'docs/DeepSeek Flash 原生 Thinking 调用与验收手册.md:847 and :963',
                         'independent_deployment_verification':False, 'runner_sha256':recovered_sha,
                         'expected_saved_receipts':saved_count,'original_stop':stop})
            try:
                live(out,E,m,rows,expected_saved=saved_count)
            except Exception as exc:
                dest=out/'alias_recovery_stop.json' if saved_count is not None else summary
                N.dump(dest,{'stage':'stopped','error':f'{type(exc).__name__}: {exc}'})
                raise
        else:
            print(json.dumps({'stage':'frozen','routes':{k:len(v) for k,v in m['panel'].items()},'max_calls':m['points_total']}))
    if a.then_initialization:
        import skill_historical_initialization_control as init
        init.run_authorized()


if __name__=='__main__':
    main()

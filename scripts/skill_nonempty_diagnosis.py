#!/usr/bin/env python3
"""Frozen GLM rejected-candidate evaluation and Train-only trajectory audit."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import re
from pathlib import Path

import skill_nonempty_v3 as V

Q, R, S = V.Q, V.R, V.S
OUT = V.ROOT / 'diagnosis'


def terms(text):
    return re.findall(r'\w+', text.casefold())


def grams(text):
    tokens = terms(text)
    return set(zip(tokens, tokens[1:], tokens[2:]))


def overlap(a, b, union=False):
    a,b = grams(a),grams(b)
    return round(len(a & b)/len(a | b if union else a), 3) if a and (b or not union) else None


def hist_audit():
    initial = Q.checked_initial()
    candidates = {}
    full = []
    ledgers = []
    for model, root in V.ARCHIVES.items():
        for db in sorted(root.glob('G?/*/requests.sqlite')):
            archive = V.archived(db)
            info = {'model': model, 'group': db.parents[1].name, 'arm': db.parent.name,
                    'status': dict(Counter(v[2] for v in archive.values())), 'roles': {}}
            for role in V.ROLE_CAPS:
                vals = [(V.request_size(req), val[1]) for val in archive.values()
                        if (req := __import__('json').loads(val[0]))['role'] == role]
                prompts = sorted(x.get('usage',{}).get('prompt_tokens') or 0 for _,x in vals if x.get('usage'))
                encoded = sorted(z['encoded_bytes'] for z,_ in vals)
                http_bytes = sorted(z['http_body_bytes'] for z,_ in vals)
                if not vals:
                    continue
                def summary(sorted_vals):
                    return {n:sorted_vals[round((len(sorted_vals)-1)*q)] for n,q in [('p50',.5),('p90',.9),('max',1)]} if sorted_vals else {}
                info['roles'][role] = {'count': len(vals), 'encoded_bytes': summary(encoded), 'http_body_bytes': summary(http_bytes),
                                      'prompt_tokens': summary(prompts), 'prompt_usage_count': len(prompts),
                                      'total_tokens': sum((x.get('usage') or {}).get('total_tokens',0) for _,x in vals),
                                      'infra': sum(bool(x.get('infra')) for _,x in vals)}
            ledgers.append(info)
        for f in sorted(root.glob('G?/*/finished.json')):
            group, arm = f.parents[1].name, f.parent.name
            if arm not in ('B','C'):
                continue
            prev = ''
            info = []
            ledger = V.archived(f.parent/'requests.sqlite')
            for row in S.load(f)['rounds']:
                i = row['round']
                parent, candidate = row['parent'],row['candidate']
                if parent != initial or row['accepted']:
                    raise R.StopRun('historical parent/promotion unexpected')
                legal = row['legal'] and candidate.strip() != parent.strip()
                sh = R.hashed(candidate.strip().encode()) if legal else None
                raw = {k:x[1] for k,x in ledger.items() if k.startswith(f'{i}/editor')}
                if legal:
                    compound = (model, sh)
                    if compound not in candidates:
                        candidates[compound] = dict(model=model, sha256=sh, text=candidate, parent_sha256=Q.HASH, origins=[])
                    candidates[compound]['origins'].append(f'{group}/{arm}/{i}')
                entries = row.get('merge_entries', [])
                pool = row.get('experience_pool', '')
                current = '\n'.join(x['text'] for x in entries) if arm == 'C' else next(iter(raw.values()),{}).get('content','')
                if arm == 'B':
                    try:
                        answer = __import__('json').loads(current.strip().removeprefix('```json').removesuffix('```').strip())
                        current = ' '.join(str(answer.get(k,'')) for k in ('diagnosis','content'))
                    except ValueError:
                        pass
                summary = {k:row[k] for k in ('round','operator','reason','accepted','granularity','diff')}
                summary.update(legal=legal, sha256=sh, editor_calls=len(raw), editor_length=sum(v.get('finish_reason')=='length' for v in raw.values()),
                               candidate_generation_calls=(len(raw) if arm=='B' else sum('/global/' in k for k in raw) - bool(entries and row.get('previous_pool'))),
                               selection=row.get('selection'), confirmation=row.get('confirmation'),
                               new_experience_trigram_jaccard_vs_previous=overlap(current,prev,True) if prev else None,
                               previous_pool_trigram_retention=overlap(row.get('previous_pool',''),pool),
                               new_experience_trigram_retention_in_pool=overlap(current,pool) if arm=='C' else None,
                               pool_trigram_retention_in_candidate=overlap(pool,candidate) if legal else None,
                               entries=[{'id':x['id'], 'titles':re.findall(r'^\[G\d+\].*$',x['text'],re.M)} for x in entries])
                info.append(summary)
                if current:
                    prev = current
            full.append({'model': model, 'group': group, 'arm': arm, 'rounds': info})
    return {'arms': full, 'ledgers': ledgers}, list(candidates.values())


def freeze_cases(groups):
    # D1/D2 are never selection/confirmation and were never scored in these
    # incomplete historical groups. Use both D1 panels (24 distinct Train IDs).
    panels = {f'G{i+1}D1':g['D1'] for i,g in enumerate(groups[:2])}
    flat = [x for p in panels.values() for x in p]
    seen = {Q.norm(x['question']) for g in groups[:2] for k,p in g.items()
            if k.startswith('train') or k in ('selection','confirm') for x in p}
    if len({x['id'] for x in flat}) != len(flat) or any(Q.norm(x['question']) in seen for x in flat):
        raise R.StopRun('development/train-selection overlap')
    return panels


def evaluate(E, folder, panels, texts, ledger, repeats=1):
    keys = list(texts)
    jobs = []
    for i,(panel,it) in enumerate((panel,it) for panel,rr in panels.items() for it in rr):
        for k in range(repeats):
            # Rotate order across the shared panel. Exact same text runs once per slot.
            bundles = {}
            shift = (i+k) % len(keys)
            order = keys[shift:] + keys[:shift]
            for arm in order:
                payload = Q.C.messages(it,texts[arm])
                bundles.setdefault(payload, []).append(arm)
            for msg,arms in bundles.items():
                jobs.append((panel,it,k,msg,arms))
    def one(job):
        panel,it,k,msg,arms = job
        stage = f'{panel}/rep{k}/{R.hashed(R.canonical(msg).encode())}'
        rx = ledger.solver(stage,it['id'],*msg)
        v = Q.C.grade(E,it,rx)
        if not v['agent_ok'] or v['hard'] not in (0,1):
            ledger.fatal.set()
            raise R.StopRun(f'candidate diagnosis: infra/contract at q{it["id"]}')
        return {'panel':panel,'qid':it['id'],'task_type':it['task_type'],'rep':k,'arms':arms,
                'key':f'{stage}/q{it["id"]}', **{n:v[n] for n in ('hard','case_status','error_type','finish_reason')}}
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(one,jobs))
    matrix = {arm:[[next(x['hard'] for x in rows if x['qid']==it['id'] and x['rep']==k and arm in x['arms'])
                   for k in range(repeats)] for p in panels.values() for it in p] for arm in keys}
    outcome = {'rows': rows, 'base': keys[0], 'matrix': matrix,
               'paired': {arm:Q.Q.H.H.paired(matrix,keys[0],arm) for arm in keys[1:]}, 'budget':ledger.stats()}
    S.freeze(folder/'finished.json', outcome)
    return outcome


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    args = p.parse_args()
    OUT.mkdir(parents=True,mode=0o700,exist_ok=True)
    with R.locked(OUT/'lock'):
        audit,candidates = hist_audit()
        glm = [c for c in candidates if c['model']=='glm']
        E,groups,_ = V.Resume.bind_protocol()
        panels = freeze_cases(groups)
        S.freeze(OUT/'history.json',audit)
        S.freeze(OUT/'candidates.json',candidates)
        texts = {'S0':Q.checked_initial(),**{x['sha256']:x['text'] for x in glm}}
        # These exact topics were never sent by the two incomplete nonempty
        # queues. Check canonical request compatibility before spending.
        expected = {R.canonical(V.build('glm','solver',
                    [{'role':role,'content':body} for role,body in zip(('system','user'),Q.C.messages(it,t))]))
                    for p in panels.values() for it in p for t in texts.values()}
        matches = [(str(db),k) for root in V.ARCHIVES.values() for db in root.glob('G?/*/requests.sqlite')
                   for k,(req,rr,st) in V.archived(db).items() if req in expected and st=='receipt' and not rr.get('infra')]
        if matches:
            raise R.StopRun('exact compatible archived receipts found; bind each to one planned slot before running')
        slots = sum(map(len,panels.values()))*len(texts)
        reserve = sum(V.request_size(__import__('json').loads(req))['reserve_proxy'] for req in expected)
        if slots != len(expected):
            raise R.StopRun('duplicate canonical planned solver request')
        manifest = {'version':1,'model':'glm','objective':'diagnostic only; no confirmatory claim','S0':Q.HASH,
                    'repeats':1,'workers':8,'thinking':False,'role_caps':V.ROLE_CAPS,'call_cap':slots,'reserve_proxy_cap':reserve,
                    'panels':{k:[Q.identity(x) for x in p] for k,p in panels.items()},
                    'candidate_list_sha256':Q.pin(OUT/'candidates.json'),'same_request_compatible_receipts':matches,
                    'protocol':V.Resume.MANIFEST,'code_sha256':Q.pin(Path(__file__)),'ledger_sha256':Q.pin(Path(V.__file__))}
        S.freeze(OUT/'manifest.json',manifest)
        if not args.execute or (OUT/'finished.json').is_file():
            print(OUT / 'manifest.json',flush=True)
            return
        gate = V.Slots(8)
        ledger = V.Ledger(OUT,'glm',gate,transport=V.live_transport('glm',gate),max_calls=slots,max_reserve=reserve)
        outcome = evaluate(E,OUT,panels,texts,ledger)
        print({a[:12]:r['net'] for a,r in outcome['paired'].items()},flush=True)


if __name__ == '__main__':
    main()

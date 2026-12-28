#!/usr/bin/env python3
"""AR stage for the Flash C0 experiment: evidence selection (from records whose solver parent is
the final P), supplementary Train-only collection if those records are insufficient, one diagnose
call + one revise call (frozen weekend templates), candidate R identity.

Reuses `prompting.py` / `weekend_appsplus_text.py` copied into code/ (keep the exact frozen prompt
templates).  Evidence only ever comes from TRAIN items whose solver parent == P (exact skill sha).
"""
from __future__ import annotations

import csv
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

EXP = Path('/data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227')
sys.path.insert(0, str(EXP / 'code'))
import fc_contract as C  # noqa: E402
import fc_engine as E  # noqa: E402
import prompting as PR  # noqa: E402
import weekend_appsplus_text as TX  # noqa: E402
import stage5_run as R  # noqa: E402


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def clamp(s, n):
    s = str(s or '')
    return s if len(s) <= n else s[:n] + f'\n...[truncated {len(s)-n} chars; full text in source journal]'


def records_from_rounds(rounds, parent_sha, train, led_programs):
    """Build evidence records from EVO round records whose solver parent == parent_sha.

    led_programs: dict f'{rnd}/programs/{qid}' -> {parent_code, codes: {slot: code}, variant_skills: {slot: text}}
    Returns {qid: rec} where rec = {qid, category, question, parent{}, variants[], all_variants[]}.
    """
    recs = {}
    for row in rounds:
        if row.get('parent_sha256') != parent_sha:
            continue
        rnd = row['round']
        for item in row.get('items', []):
            qid = str(item['qid'])
            if qid not in train:
                continue
            prog = led_programs.get(f'{rnd}/programs/{qid}') or {}
            art = led_programs.get(f'{rnd}/distill/{qid}') or {}
            variants = art.get('variants') or []
            all_v = [{'slot': v['slot'], 'hard': v['hard'], 'pass': v['pass']} for v in variants]
            cats = []
            if item['parent_hard'] == 0 and any(v['hard'] == 1 for v in variants):
                cats.append('rescue')
            elif item['parent_hard'] == 1:
                cats.append('protect')
            else:
                cats.append('hard')
            recs[qid] = {'qid': qid, 'category': cats[0], 'round': rnd,
                         'question': clamp(train[qid]['question'], 2500),
                         'parent': {'hard': item['parent_hard'], 'soft': item['parent_soft'],
                                    'finish': prog.get('parent_finish'),
                                    'code': clamp(prog.get('parent_code', ''), 3000),
                                    'code_chars': len(prog.get('parent_code', ''))},
                         'variants': [{'slot': v['slot'], 'hard': v['hard'], 'pass': v['pass'], 'delta': v['delta'],
                                       'code': clamp((prog.get('codes') or {}).get(str(v['slot']), ''), 1500),
                                       'code_chars': len((prog.get('codes') or {}).get(str(v['slot']), ''))}
                                      for v in variants],
                         'all_variants': all_v,
                         'source': {'journal': 'EVO', 'round': rnd, 'parent_sha256': parent_sha}}
    return recs


def select_evidence(recs, seed=42, n_rescue=12, n_protect=6, n_hard=6, max_cases=24):
    """Same selection rule as weekend build_evidence (seed 42; rescue 12 > protect 6 > hard 6; topups)."""
    cats = {'rescue': [], 'protect': [], 'hard': []}; prot_reg = []
    for qid in sorted(recs, key=int):
        r = recs[qid]
        if r['category'] == 'rescue':
            cats['rescue'].append(qid)
        elif r['category'] == 'protect':
            cats['protect'].append(qid)
            if any(v['hard'] == 0 for v in r['variants']):
                prot_reg.append(qid)
        else:
            cats['hard'].append(qid)
    rng = random.Random(seed)

    def shuf(lst):
        lst = list(lst); rng.shuffle(lst); return lst
    rescue_sel = shuf(cats['rescue']); prot_reg_s = shuf(prot_reg)
    prot_clean_s = shuf([q for q in cats['protect'] if q not in set(prot_reg)]); hard_sel = shuf(cats['hard'])
    chosen, picked = {}, []

    def take(lst, k, why):
        for q in lst:
            if len(picked) >= max_cases or k <= 0:
                break
            if q in chosen:
                continue
            chosen[q] = why; picked.append(q); k -= 1
        return k
    left = take(rescue_sel, n_rescue, 'rescue')
    left = take(prot_reg_s, n_protect, 'protect')
    if left > 0:
        take(prot_clean_s, left, 'protect')
    take(hard_sel, n_hard, 'hard')
    if len(picked) < max_cases:
        for lst, why in [(rescue_sel, 'rescue_topup'), (hard_sel, 'hard_topup'), (prot_clean_s, 'protect_topup')]:
            take(lst, max_cases - len(picked), why)
    return chosen, picked, {'rescue': len(cats['rescue']), 'protect': len(cats['protect']), 'hard': len(cats['hard']),
                            'protect_with_variant_regression': len(prot_reg)}


def evidence_shortfall(chosen, n_rescue=12, n_protect=6, n_hard=6):
    """True if selection cannot reach the target category counts (needs supplementary collection)."""
    have = {'rescue': 0, 'protect': 0, 'hard': 0}
    for q, why in chosen.items():
        k = why.replace('_topup', '')
        if k in have:
            have[k] += 1
    return have['rescue'] < n_rescue or have['protect'] < n_protect or have['hard'] < n_hard or len(chosen) < n_rescue + n_protect + n_hard


def supplementary_collect(eng: E.Engine, p_text: str, p_sha: str, qids: list, train: dict, items_per_q=9, workers=8):
    """Train-only supplementary collection for parent P on up to 70 qids (parent + 4 rewrite + 4 train).

    Ledger stage 'SUP': keys SUP/<role>/<qid>/<slot>.  No distill/merge/compose/gate.
    Returns {qid: rec} in the same evidence-record schema.
    """
    out = {}
    env = E.legacy_env(lambda *a, **k: '')
    led = eng.ledger('SUP')

    def one(qid):
        it = train[qid]
        pl = E.solve_payload(p_text, it, 'parent')
        r = eng.call('SUP', f'SUP/parent/{qid}/-', pl)
        if r.get('infra'):
            p = {'hard': None, 'soft': 0.0, 'reason': 'infra', 'code': ''}
        else:
            j = C.judge_c0(it, r.get('content') or '')
            p = {'hard': j['hard'], 'soft': j['soft'], 'reason': j['reason'], 'code': r.get('content') or ''}
        vs = []
        for slot in range(4):
            hint = f'Produce variation #{slot+1}: take a slightly different angle on the failure modes.'
            user = env['make_rewriter_user'](p_text, it['question'], 'stdin/stdout', '', hint)
            plr = E.edit_payload(env['REWRITER_SYSTEM'], user, 'rewrite', 1, qid, p_sha, slot, C.REWRITE_T[slot], C.REWRITE_CAP)
            rr = eng.call('SUP', f'SUP/rewrite/{qid}/{slot}', plr)
            if rr.get('infra') or not isinstance(rr.get('content'), str):
                c = p_text
            else:
                c = env['clean_skill_text'](rr['content'], p_text)
            plv = E.solve_payload(c, it, 'train')
            rv = eng.call('SUP', f'SUP/train/{qid}/{slot}', plv)
            if rv.get('infra'):
                v = {'hard': None, 'soft': 0.0, 'reason': 'infra', 'code': rv.get('content') or ''}
            else:
                jv = C.judge_c0(it, rv.get('content') or '')
                v = {'hard': jv['hard'], 'soft': jv['soft'], 'reason': jv['reason'], 'code': rv.get('content') or ''}
            vs.append({'slot': slot, 'hard': v['hard'], 'pass': v['soft'], 'delta': v['soft'] - 0.0,
                       'real': c.strip() != p_text.strip(), 'reason': v['reason'], 'code': v['code'], 'skill': c})
        cat = 'rescue' if (p['hard'] == 0 and any(v['hard'] == 1 for v in vs)) else ('protect' if p['hard'] == 1 else 'hard')
        return {'qid': qid, 'category': cat, 'round': 0,
                'question': clamp(it['question'], 2500),
                'parent': {'hard': p['hard'], 'soft': p['soft'], 'finish': None, 'code': clamp(p['code'], 3000),
                           'code_chars': len(p['code'])},
                'variants': [{'slot': v['slot'], 'hard': v['hard'], 'pass': v['pass'], 'delta': v['delta'],
                              'code': clamp(v['code'], 1500), 'code_chars': len(v['code'])} for v in vs],
                'all_variants': [{'slot': v['slot'], 'hard': v['hard'], 'pass': v['pass']} for v in vs],
                'source': {'journal': 'SUP', 'round': 0, 'parent_sha256': p_sha}}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, q): q for q in qids}
        for fut in as_completed(futs):
            q = futs[fut]
            out[q] = fut.result()
            print(f'[SUP] {q} cat={out[q]["category"]}', flush=True)
    return out


def write_evidence(out_dir: Path, recs: dict, chosen: dict, picked: list, parent_sha: str, meta_extra: dict, seed=42):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows, inputs = [], []
    for qid in sorted(picked, key=int):
        r = recs[qid]
        r = dict(r); r['category'] = chosen[qid]
        inputs.append(r)
        rows.append({'qid': qid, 'category': chosen[qid], 'parent_hard': r['parent']['hard'],
                     'parent_soft': round(float(r['parent']['soft'] or 0), 3),
                     'variants': '|'.join(f"s{v['slot']}:h{v['hard']}:p{v['pass']:.2f}" for v in r['variants']),
                     'n_contrast_variants': len(r['variants']), 'file': f'evidence/case_{qid}.json'})
        (out_dir / f'case_{qid}.json').write_text(json.dumps(r, ensure_ascii=False, indent=1))
    with open(out_dir / 'evidence_manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(out_dir / 'evidence_input.jsonl', 'w') as f:
        for r in inputs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    meta = {'seed': seed, 'n_selected': len(picked), 'parent_sha256': parent_sha,
            'selected_by_category': {k: sum(1 for q in picked if chosen[q] == k) for k in sorted(set(chosen.values()))},
            'selected_qids': sorted(picked, key=int), 'at': now(),
            'evidence_sha256': C.sha256_file(out_dir / 'evidence_input.jsonl'),
            'manifest_sha256': C.sha256_file(out_dir / 'evidence_manifest.csv'), **meta_extra}
    (out_dir / 'evidence_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def diagnose(eng: E.Engine, ev_dir: Path, out_dir: Path, parent_text: str, parent_sha: str, max_chars=320_000):
    """One diagnose call (weekend prompt). Ledger stage 'AR', key AR/diagnose/-/-."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in (Path(ev_dir) / 'evidence_input.jsonl').read_text().splitlines() if l.strip()]
    batches = PR.split_batches(EXP / 'code', recs, parent_text, max_chars=max_chars)
    assert len(batches) == 1, f'diagnose needs 1 batch (got {len(batches)})'
    s, u = PR.diag_prompt(EXP / 'code', batches[0], parent_text)
    (out_dir / 'diagnosis_request.md').write_text(f'# system\n{s}\n\n# user\n{u}')
    pl = E.edit_payload(s, u, 'diagnose', 1, '-', parent_sha, None, C.AR_DIAG_T, C.AR_DIAG_CAP)
    key = 'AR/diagnose/-/-'
    r = eng.call('AR', key, pl)
    content = r.get('content') or ''
    ok = (not r.get('infra')) and isinstance(r.get('content'), str) and len(content.strip()) > 200
    (out_dir / 'diagnosis_output.txt').write_text(content)
    meta = {'ok': ok, 'finish_reason': r.get('finish_reason'), 'model': r.get('model'), 'usage': r.get('usage'),
            'latency_s': r.get('_latency_s'), 'chars': len(content), 'prompt_chars': len(u),
            'prompt_sha256': C.sha_bytes((s + u).encode()), 'at': now(), 'qids': [x['qid'] for x in batches[0]]}
    (out_dir / 'diagnosis_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def revise(eng: E.Engine, ev_dir: Path, diag_dir: Path, out_dir: Path, parent_text: str, parent_sha: str, max_chars=320_000):
    """One revise call (weekend prompt). Ledger stage 'AR', key AR/revise/-/-. Returns candidate text + meta."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in (Path(ev_dir) / 'evidence_input.jsonl').read_text().splitlines() if l.strip()]
    diagnosis = (Path(diag_dir) / 'diagnosis_output.txt').read_text()
    lim = (3000, 1500)
    s, u = PR.revise_prompt(EXP / 'code', recs, parent_text, diagnosis, code_limit=lim)
    while len(u) > max_chars and lim[0] > 800:
        lim = (int(lim[0] * 0.8), int(lim[1] * 0.8))
        s, u = PR.revise_prompt(EXP / 'code', recs, parent_text, diagnosis, code_limit=lim)
    (out_dir / 'revise_request.md').write_text(f'# system\n{s}\n\n# user\n{u}')
    pl = E.edit_payload(s, u, 'revise', 1, '-', parent_sha, None, C.AR_REVISE_T, C.AR_REVISE_CAP)
    r = eng.call('AR', 'AR/revise/-/-', pl)
    content = r.get('content') or ''
    ok = (not r.get('infra')) and isinstance(r.get('content'), str) and bool(content.strip())
    finish = r.get('finish_reason')
    cand = PR.strip_wrapping(content) if ok else ''
    if ok and finish == 'length':
        # a truncated candidate is a technical failure: re-issue once with doubled cap (new key suffix)
        pl2 = E.edit_payload(s, u, 'revise', 1, '-', parent_sha, None, C.AR_REVISE_T, min(C.AR_REVISE_CAP * 2, 16384))
        r = eng.call('AR', 'AR/revise/-/-#c2', pl2)
        content = r.get('content') or ''
        ok = (not r.get('infra')) and isinstance(r.get('content'), str) and bool(content.strip())
        finish = r.get('finish_reason')
        cand = PR.strip_wrapping(content) if ok else ''
    (out_dir / 'revise_raw.txt').write_text(content)
    (out_dir / 'candidate_AR1.md').write_text(cand)
    same = C.sha_bytes(cand.encode()) == C.sha_bytes(parent_text.encode()) if cand else None
    meta = {'ok': ok, 'finish_reason': finish, 'model': r.get('model'), 'usage': r.get('usage'),
            'latency_s': r.get('_latency_s'), 'raw_chars': len(content), 'candidate_chars': len(cand),
            'same_as_P': same, 'prompt_chars': len(u), 'code_limit': lim,
            'prompt_sha256': C.sha_bytes((s + u).encode()), 'at': now(),
            'candidate_sha256': C.sha_bytes(cand.encode()) if cand else None}
    (out_dir / 'revise_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta

#!/usr/bin/env python3
"""APPS-Plus weekend 20261226-27 — A0fix-AR1: evidence -> diagnosis -> revision -> Gate337 -> Mini559
   -> selection -> freeze -> Mini241 -> Test2765 -> (conditional Direct / P control) -> reports.

State lives under outputs/weekend_20261226/appsplus (W); old experiments are read-only.
GLM-5.2 only via stage5_live (aimp-glm/v1, key from local yaml, never logged).
"""
from __future__ import annotations

import argparse, hashlib, json, os, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'weekend_appsplus_lib')); sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R
import stage5_appsplus_prod as P
import stage5_live as L
import stage5_os_sandbox as S
import stage5_a2_run as A2
import weekend_appsplus_lib.prompting as _pr

W = ROOT / 'outputs/weekend_20261226/appsplus'
MB = ROOT / 'outputs/stage5_mini_benchmark'
TEST_ITEMS = ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json'
TRAIN_ITEMS = ROOT / 'data/appsplus_seed42_boltonsplit/train/items.json'
P_SKILL = ROOT / 'outputs/stage5_a2_main_v1/skills/A0fix_final.md'
P_NAME = 'P_A0fix_R1'
P_MINI559 = 347
SKILLOPT_MINI559 = 388
A0FIX_JOURNAL = ROOT / 'outputs/stage5_a2_main_v1/A0fix/journal.sqlite'
MAX_TOKENS = 16384
MODEL = 'glm-5.2'


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p) -> str:
    return sha_bytes(Path(p).read_bytes())


def load_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except FileNotFoundError:
        return default


def dump_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1)); os.replace(tmp, p)


def event(name, **kw):
    with open(W / 'events.jsonl', 'a') as f:
        f.write(json.dumps({'ts': now(), 'event': name, **kw}, ensure_ascii=False) + '\n')


def update_state(**kw):
    p = W / 'state.json'; st = load_json(p, {}) or {}; st.update(kw); st['updated'] = now(); dump_json(p, st); return st


def read_skill(path):
    return Path(path).read_text(encoding='utf-8')


def skill_identity(text: str):
    b = text.encode('utf-8')
    sec = f'## Skill\n{text.strip()}\n\n' if text.strip() else ''
    system = P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=sec)
    try:
        sk = R.parse_skill(text); csha = sk.sha256; clauses = len(sk.clauses)
    except Exception:
        csha = None; clauses = None
    return {'text_sha256': sha_bytes(b), 'chars': len(text), 'bytes': len(b), 'clause_sha256': csha,
            'clauses': clauses, 'system_prompt_sha256': sha_bytes(system.encode()), 'system_len': len(system)}


class _Bucket:
    def __init__(self, rate, cap):
        self.rate = max(rate, 0.0); self.cap = max(int(cap), 1); self.tokens = float(self.cap)
        self.last = time.monotonic(); self.lock = threading.Lock()

    def acquire(self):
        if self.rate <= 0:
            return
        while True:
            with self.lock:
                t = time.monotonic(); self.tokens = min(self.cap, self.tokens + (t - self.last) * self.rate); self.last = t
                if self.tokens >= 1.0:
                    self.tokens -= 1.0; return
                w = (1.0 - self.tokens) / self.rate
            time.sleep(max(w, 0.05))


class Engine:
    def __init__(self, db_path, manifest):
        self.db_path = Path(db_path); self.db_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.db_path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        self.j = A2.SafeJournal(self.db_path, manifest, lambda *a: None)
        creds = L.load_credentials(); self._raw = L.make_transport(creds)
        rpm = float(os.environ.get('APPS_GLM_RPM', '8') or 8)
        self._bucket = _Bucket(rpm / 60.0 if rpm > 0 else 0.0, max(1, int(os.environ.get('APPS_GLM_BURST', '2'))))

    def transport(self, key, payload):
        self._bucket.acquire()
        try:
            return self._raw(key, payload)
        except (L.LiveHttpError, L.LiveTransportError) as e:
            return {'infra': f'{type(e).__name__}: {e}', 'model': None, 'finish_reason': None, 'usage': None}

    def close(self):
        try:
            self.j.db.close()
        except Exception:
            pass


def solver_payload(skill_text, item, role):
    section = f'## Skill\n{skill_text.strip()}\n\n' if skill_text.strip() else ''
    system = P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=section)
    user = P.SOLVER_USER_TEMPLATE.format(question=item['question'])
    body = {'model': MODEL, 'chat_template_kwargs': {'enable_thinking': False}, 'stream': True,
            'temperature': 0.0, 'max_tokens': MAX_TOKENS,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    return {'route': L.BASE_URL, 'role': role, 'qid': str(item['id']), 'round': 1, 'slot': None,
            'parent_sha256': sha_bytes(skill_text.encode()), 'prompt_skill_sha256': sha_bytes(system.encode()),
            'attempt': 1, 'body': body}


def judge(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'pass_rate': r.pass_rate,
            'reason': r.fail_reason or r.error_type, 'infra': r.infra, 'agent_ok': r.agent_ok}


def valid_score(v):
    return v is not None and not v.get('infra') and v.get('agent_ok') and v.get('hard') in (0, 1)


def score_from_receipt(r, item):
    if r.get('infra') or not isinstance(r.get('content'), str):
        return {'hard': None, 'soft': 0.0, 'pass_rate': -3.0, 'reason': 'infra', 'infra': True, 'agent_ok': False}
    res = judge(item, r['content']); res['_code_len'] = len(r['content']); return res


VAL_ITEMS = ROOT / 'data/appsplus_seed42_boltonsplit/val/items.json'


def _load_items_train():
    return {str(x['id']): x for x in json.loads(TRAIN_ITEMS.read_text())}


def _load_items_val():
    return {str(x['id']): x for x in json.loads(VAL_ITEMS.read_text())}


def _load_items_test():
    items = json.loads(TEST_ITEMS.read_text())
    return {str(x['id']): x for x in items}, items


def _subset_items(subset):
    if subset in ('mini_dev', 'mini_verify'):
        d = json.loads((MB / f'{subset}.json').read_text())
        items = json.loads((MB / d['items_file']).read_text())
        assert [str(x['id']) for x in items] == [str(q) for q in d['qids']]
        return subset, [str(x) for x in d['qids']], {str(x['id']): x for x in items}, d
    d = json.loads(Path(subset).read_text())
    qids = [str(q) for q in d['qids']]
    allitems, _ = _load_items_test()
    return Path(subset).stem, qids, {q: allitems[q] for q in qids}, d


# --------------------------------------------------------------------------- evidence
def _parse_round_record(con, rnd):
    row = con.execute('select value from rounds where round=?', (rnd,)).fetchone()
    return json.loads(row[0]) if row else None


def _call_get(con, key):
    row = con.execute('select response from calls where id=?', (key,)).fetchone()
    return json.loads(row[0]) if row and row[0] else None


def build_evidence(out_dir: Path, seed: int = 42, n_rescue=12, n_protect=6, n_hard=6, max_cases=24):
    """Select P-parented training evidence from the A0fix main_v1 R2 journal (parent calls = P injected)."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'evidence_input.jsonl').exists():
        return load_json(out_dir / 'evidence_meta.json', {})
    import sqlite3
    con = sqlite3.connect(A0FIX_JOURNAL)
    d = _parse_round_record(con, 2)
    items = {x['qid']: x for x in d['items']}
    arts = {}
    for (id_, val) in con.execute("select id, value from artifacts where id like '2/distill/%'"):
        arts[id_.split('/')[-1]] = json.loads(val)
    train = {str(x['id']): x for x in json.loads(TRAIN_ITEMS.read_text())}
    cats = {'rescue': [], 'protect': [], 'hard': []}; prot_reg = []
    for qid in sorted(items, key=int):
        x = items[qid]; a = arts[qid]; vh = {v['slot']: v for v in a['variants']}
        if x['parent_hard'] == 0 and any(v['hard'] == 1 for v in vh.values()):
            cats['rescue'].append(qid)
        elif x['parent_hard'] == 1:
            cats['protect'].append(qid)
            if any(v['hard'] == 0 for v in vh.values()):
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
            if len(picked) >= max_cases or k <= 0: break
            if q in chosen: continue
            chosen[q] = why; picked.append(q); k -= 1
        return k
    left = take(rescue_sel, n_rescue, 'rescue')
    left = take(prot_reg_s, n_protect, 'protect')
    if left > 0: take(prot_clean_s, left, 'protect')
    take(hard_sel, n_hard, 'hard')
    if len(picked) < max_cases:
        for lst, why in [(rescue_sel, 'rescue_topup'), (hard_sel, 'hard_topup'), (prot_clean_s, 'protect_topup')]:
            take(lst, max_cases - len(picked), why)
    manifest_rows, input_records = [], []
    def clamp(s, n):
        s = str(s or '')
        return s if len(s) <= n else s[:n] + f'\n...[truncated {len(s)-n} chars; full text in source journal]'
    for qid in sorted(picked, key=int):
        it = train[qid]; x = items[qid]; a = arts[qid]
        parent = _call_get(con, f'A0fix/2/parent/{qid}/-') or {}
        parent_code = parent.get('content') or ''
        vs_by = {v['slot']: v for v in a['variants']}
        picked_v = []
        if x['parent_hard'] == 0 and any(v['hard'] == 1 for v in a['variants']):
            picked_v += [v['slot'] for v in a['variants'] if v['hard'] == 1][:1]
            lo = [v['slot'] for v in a['variants'] if v['hard'] == 0]
            if lo: picked_v += [max(lo, key=lambda s: vs_by[s]['pass'])]
        elif x['parent_hard'] == 1:
            lo = [v['slot'] for v in a['variants'] if v['hard'] == 0]
            hi = [v['slot'] for v in a['variants'] if v['hard'] == 1]
            if lo: picked_v += [lo[0]] + (hi[:1] if hi else [])
            else: picked_v += [v['slot'] for v in a['variants'][:2]]
            picked_v = picked_v[:2]
        else:
            picked_v = [v['slot'] for v in sorted(a['variants'], key=lambda v: -v['pass'])[:2]]
        codes = {}
        for sl in picked_v:
            tr = _call_get(con, f'A0fix/2/train/{qid}/{sl}') or {}
            codes[sl] = tr.get('content') or ''
        rec = {'qid': qid, 'category': chosen[qid],
               'question': clamp(it['question'], 2500),
               'parent': {'hard': x['parent_hard'], 'soft': x['parent_soft'], 'finish': parent.get('finish_reason'),
                          'code': clamp(parent_code, 3000), 'code_chars': len(parent_code), 'usage': parent.get('usage') or {}},
               'variants': [{'slot': sl, 'hard': vs_by[sl]['hard'], 'pass': vs_by[sl]['pass'], 'delta': vs_by[sl]['delta'],
                             'code': clamp(codes[sl], 1500), 'code_chars': len(codes[sl])} for sl in picked_v],
               'all_variants': [{'slot': v['slot'], 'hard': v['hard'], 'pass': v['pass']} for v in a['variants']],
               'source': {'journal': str(A0FIX_JOURNAL), 'round': 2, 'parent_call': f'A0fix/2/parent/{qid}/-',
                          'variant_calls': [f'A0fix/2/train/{qid}/{sl}' for sl in picked_v]}}
        input_records.append(rec)
        (out_dir / f'case_{qid}.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        manifest_rows.append({'qid': qid, 'category': chosen[qid], 'parent_hard': x['parent_hard'],
                              'parent_soft': round(x['parent_soft'], 3),
                              'variants': '|'.join(f"s{v['slot']}:h{v['hard']}:p{v['pass']:.2f}" for v in a['variants']),
                              'n_contrast_variants': len(picked_v), 'file': f'evidence/case_{qid}.json'})
    import csv as _csv
    with open(out_dir / 'evidence_manifest.csv', 'w', newline='') as f:
        w = _csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys())); w.writeheader(); w.writerows(manifest_rows)
    with open(out_dir / 'evidence_input.jsonl', 'w') as f:
        for r in input_records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    meta = {'source_journal': str(A0FIX_JOURNAL), 'source_round': 2, 'parent': P_NAME,
            'parent_injected_system_sha256': skill_identity(read_skill(P_SKILL))['system_prompt_sha256'],
            'seed': seed, 'n_selected': len(picked),
            'cats_total': {k: len(v) for k, v in cats.items()}, 'protect_with_variant_regression': len(prot_reg),
            'selected_by_category': {k: sum(1 for q in picked if chosen[q] == k) for k in sorted(set(chosen.values()))},
            'selected_qids': sorted(picked, key=int), 'at': now(),
            'evidence_sha256': sha_file(out_dir / 'evidence_input.jsonl'),
            'manifest_sha256': sha_file(out_dir / 'evidence_manifest.csv'),
            'note': 'A0fix main_v1 R2 journal parent calls (P injected); no hidden test outputs, reference solutions, SkillOpt text, Mini/Test items.'}
    dump_json(out_dir / 'evidence_meta.json', meta)
    update_state(evidence={'n': len(picked), 'meta_sha256': meta['manifest_sha256'], 'at': meta['at']})
    event('evidence_built', n=len(picked), cats=meta['selected_by_category'], sha=meta['evidence_sha256'][:12])
    return meta


# --------------------------------------------------------------------------- diagnosis / revision (via lib)
def cmd_diagnose(ev_dir, out_dir, max_chars=320_000):
    return _pr.diagnose(sys.modules[__name__], HERE, ev_dir, out_dir, max_chars=max_chars)


def cmd_revise(ev_dir, diag_dir, out_dir, max_chars=320_000):
    return _pr.revise(sys.modules[__name__], HERE, ev_dir, diag_dir, out_dir, max_chars=max_chars)


def cmd_direct(ev_dir, out_dir, max_chars=320_000):
    """Conditional Direct Evidence Synthesis: P + original evidence (same view as revise), NO diagnosis; one call."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    recs = _pr.ev_cases(ev_dir); parent = read_skill(P_SKILL)
    lim = (3000, 1500)
    s, u = _pr.direct_prompt(HERE, recs, parent, code_limit=lim)
    while len(u) > max_chars and lim[0] > 800:
        lim = (int(lim[0] * 0.8), int(lim[1] * 0.8)); s, u = _pr.direct_prompt(HERE, recs, parent, code_limit=lim)
    (out_dir / 'direct_request.md').write_text(f"# system\n{s}\n\n# user\n{u}")
    manifest = _pr.edit_manifest(sys.modules[__name__], 'direct', prompt_sha256=sha_bytes((s + u).encode()),
                                 parent_sha256=sha_bytes(parent.encode()),
                                 evidence_sha256=sha_file(Path(ev_dir) / 'evidence_input.jsonl'))
    eng = Engine(out_dir / 'journal.sqlite', manifest)
    try:
        r = _pr.edit_call(sys.modules[__name__], eng, 'direct/1/direct/-/-', s, u, manifest['parent_sha256'])
    finally:
        eng.close()
    content = r.get('content') or ''
    ok = (not r.get('infra')) and isinstance(r.get('content'), str) and bool(content.strip())
    cand = _pr.strip_wrapping(content) if ok else ''
    (out_dir / 'direct_raw.txt').write_text(content); (out_dir / 'candidate_direct.md').write_text(cand)
    ident = skill_identity(cand)
    meta = {'finish_reason': r.get('finish_reason'), 'model': r.get('model'), 'usage': r.get('usage'),
            'latency_s': r.get('_latency_s'), 'raw_chars': len(content), 'candidate_chars': len(cand), 'ok': ok,
            'prompt_chars': len(u), 'at': now(), **{f'cand_{k}': v for k, v in ident.items()}}
    dump_json(out_dir / 'direct_meta.json', meta)
    event('direct', ok=ok, chars=len(cand), sha=ident['text_sha256'][:12])
    print(json.dumps(meta)[:500])
    return meta


# --------------------------------------------------------------------------- Gate337
def gate_ids_and_refs():
    prod = P.load_frozen_inputs()
    return P.gate_rows_with_s0(prod, A2.HIST_VAL_RUN)


def _p_gate_reference():
    con = __import__('sqlite3').connect(A0FIX_JOURNAL)
    d = json.loads(con.execute('select value from rounds where round=1').fetchone()[0])
    g = d['gate']; s0 = {str(x['id']): int(x['s0_hard']) for x in gate_ids_and_refs()}
    resc = regr = unc = hp = 0
    for q, v in g.items():
        s0h = s0[q]
        if v is None:
            if s0h == 1: unc += 1
            continue
        if v == 1:
            hp += 1
            if s0h == 0: resc += 1
        elif s0h == 1:
            regr += 1
    return {'hard_pass': hp, 'rescues': resc, 'regressions': regr, 'uncertain': unc, 'net': resc - regr - unc,
            'n': len(g), 'skill_sha256': 'dafd3d69779d9a61c2440dad6bc851f6ca11a1dd8264bb4e86d8eb732440961c', 'len_chars': 3555}


def _gate_row(scores, gate_rows, cand_ident, wall_s=0.0, cand_len_chars=None):
    rescues = regressions = uncertain = hard_pass = infra = 0
    for g in gate_rows:
        qid = str(g['id']); v = scores.get(qid) or {}; s0h = int(g['s0_hard'])
        h = v.get('hard') if (v.get('agent_ok') and not v.get('infra')) else None
        if h is None:
            if s0h == 1: uncertain += 1
            infra += 1; continue
        if h == 1:
            hard_pass += 1
            if s0h == 0: rescues += 1
        elif s0h == 1:
            regressions += 1
    net = rescues - regressions - uncertain
    p_ref = _p_gate_reference(); p_len = p_ref['len_chars']
    promoted = (net > p_ref['net']) or (net == p_ref['net'] and cand_len_chars is not None and cand_len_chars < p_len)
    return {'n': len(gate_rows), 'hard_pass': hard_pass, 'rescues': rescues, 'regressions': regressions,
            'uncertain': uncertain, 'net': net, 'infra': infra, 'p_ref': p_ref, 'promoted': bool(promoted),
            'candidate_len_chars': cand_len_chars, 'p_len_chars': p_len, 'wall_s': wall_s,
            'scores': scores, 'candidate_ident': cand_ident}


def _gate_manifest(cand_ident, parent_ident):
    return {'mode': 'weekend-gate', 'version': 'appsplus-weekend-gate-1', 'model': MODEL, 'route': L.BASE_URL,
            'response_models': [MODEL], 'max_attempts': 1200, 'max_reserved_tokens': 60_000_000, 'framing_reserve': 1000,
            'skill_text_sha256': cand_ident['text_sha256'], 'skill_system_sha256': cand_ident['system_prompt_sha256'],
            'parent_skill_sha256': parent_ident['text_sha256'], 'n_items': 337, 'role': 'gate', 'round': 1,
            'temperature': 0.0, 'max_tokens': MAX_TOKENS, 'thinking': False}


def run_gate(cand_path: Path, out_dir: Path, workers: int = 8, key_arm='AR1'):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    gate_rows = gate_ids_and_refs(); assert len(gate_rows) == 337
    items = _load_items_val()
    cand_text = read_skill(cand_path); cand_ident = skill_identity(cand_text)
    p_ident = skill_identity(read_skill(P_SKILL))
    if cand_ident['text_sha256'] == p_ident['text_sha256']:
        res = {'same_as_P': True, 'gate_executed': False, 'n': 337, 'hard_pass': 223, 'rescues': 46, 'regressions': 30,
               'uncertain': 0, 'net': 16, 'promoted': False, 'p_ref': _p_gate_reference(),
               'notes': 'candidate identical to P (NO_CHANGE): reuse P gate record (223/337, net +16)'}
        dump_json(out_dir / 'gate_row.json', res); event('gate_skip_same_as_P'); return res
    manifest = _gate_manifest(cand_ident, p_ident)
    db = out_dir / 'journal.sqlite'
    with R.locked(db):
        eng = Engine(db, manifest)
        try:
            stored = eng.j.db.execute('SELECT value FROM rounds WHERE round=1').fetchone()
            if stored:
                row = json.loads(stored[0]); dump_json(out_dir / 'gate_row.json', row); return row
            done = {}
            for (id_, resp, st) in eng.j.db.execute("select id, response, status from calls where status in ('receipt','manual_infra')"):
                parts = id_.split('/')
                if len(parts) >= 4 and parts[1] == '1' and parts[2] == 'gate':
                    done[parts[3]] = json.loads(resp) if resp else None
            scores = {q: score_from_receipt(done[q], items[q]) for q in done if q in items}
            todo = [g for g in gate_rows if str(g['id']) not in scores]
            print(f'[gate] n=337 done={len(scores)} todo={len(todo)} workers={workers}', flush=True)
            t0 = time.time()
            def one(g):
                qid = str(g['id']); it = items[qid]
                payload = solver_payload(cand_text, it, 'gate')
                r = eng.j.call(f'{key_arm}/1/gate/{qid}/-', payload, eng.transport)
                return qid, score_from_receipt(r, it)
            if todo:
                with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                    futs = {ex.submit(one, g): g for g in todo}
                    done_n = 0
                    for fut in as_completed(futs):
                        qid, res = fut.result(); scores[qid] = res; done_n += 1
                        if done_n % 20 == 0 or done_n == len(todo):
                            print(f'[gate] {len(scores)}/337 elapsed={time.time()-t0:.0f}s', flush=True)
            row = _gate_row(scores, gate_rows, cand_ident, wall_s=round(time.time() - t0, 1), cand_len_chars=len(cand_text))
            eng.j.commit(1, row)
        finally:
            eng.close()
    dump_json(out_dir / 'gate_row.json', row)
    update_state(gate={k: row[k] for k in ('n', 'hard_pass', 'rescues', 'regressions', 'uncertain', 'net', 'promoted', 'promoted_reason')})
    event('gate_done', net=row['net'], hard_pass=row['hard_pass'], promoted=row['promoted'])
    print(json.dumps({k: row[k] for k in ('n', 'hard_pass', 'rescues', 'regressions', 'uncertain', 'net', 'promoted')}))
    return row


# --------------------------------------------------------------------------- mini / test evaluator
def _eval_manifest(arm, role, qids, ident, subset_name):
    return {'mode': f'weekend-{role}', 'version': 'appsplus-weekend-eval-1', 'arm': arm, 'subset': subset_name,
            'qids_sha256': sha_bytes(json.dumps(sorted(qids)).encode()), 'n_items': len(qids),
            'skill_text_sha256': ident['text_sha256'], 'skill_system_sha256': ident['system_prompt_sha256'],
            'model': MODEL, 'route': L.BASE_URL, 'response_models': [MODEL], 'temperature': 0.0,
            'max_tokens': MAX_TOKENS, 'thinking': False, 'max_attempts': len(qids) + 60,
            'max_reserved_tokens': 60_000_000 + len(qids) * 70_000, 'framing_reserve': 1000, 'role': role, 'round': 1}


def run_eval(arm, role, subset, skill_path, out_dir, workers=8, qids_override=None):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if qids_override is not None:
        subset_name = subset; allitems, _ = _load_items_test()
        qids = [str(q) for q in qids_override]; items = {q: allitems[q] for q in qids}
    else:
        subset_name, qids, items, _ = _subset_items(subset)
    skill_text = read_skill(skill_path); ident = skill_identity(skill_text)
    manifest = _eval_manifest(arm, role, qids, ident, subset_name)
    db = out_dir / 'journal.sqlite'
    with R.locked(db):
        eng = Engine(db, manifest)
        try:
            stored = eng.j.db.execute('SELECT value FROM rounds WHERE round=1').fetchone()
            if stored:
                row = json.loads(stored[0]); print(f'[{arm}] already done: n={row.get("n")} hard={row.get("hard_pass")}', flush=True); return row
            done = {}
            for (id_, resp, st) in eng.j.db.execute("select id, response, status from calls where status in ('receipt','manual_infra')"):
                parts = id_.split('/')
                if len(parts) >= 4 and parts[1] == '1' and parts[2] == role and parts[3] in items:
                    done[parts[3]] = json.loads(resp) if resp else None
            scores = {}
            for q in qids:
                if q in done:
                    r = done[q]
                    scores[q] = score_from_receipt(r, items[q]) if r else {'hard': None, 'soft': 0.0, 'pass_rate': -3.0, 'reason': 'infra', 'infra': True, 'agent_ok': False}
            todo = [q for q in qids if q not in scores]
            print(f'[{arm}] {role} subset={subset_name} n={len(qids)} done={len(scores)} todo={len(todo)} workers={workers}', flush=True)
            t0 = time.time()
            def one(qid):
                it = items[qid]; payload = solver_payload(skill_text, it, role)
                r = eng.j.call(f'{arm}/1/{role}/{qid}/-', payload, eng.transport)
                return qid, score_from_receipt(r, it)
            if todo:
                with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                    futs = {ex.submit(one, q): q for q in todo}
                    n_done = 0
                    for fut in as_completed(futs):
                        qid, res = fut.result(); scores[qid] = res; n_done += 1
                        if n_done % 25 == 0 or n_done == len(todo):
                            print(f'[{arm}] {role} {len(scores)}/{len(qids)} elapsed={time.time()-t0:.0f}s', flush=True)
            ok = [q for q in qids if valid_score(scores.get(q))]
            hard = sum(1 for q in ok if scores[q]['hard'] == 1)
            row = {'arm': arm, 'role': role, 'subset': subset_name, 'n': len(qids), 'n_ok': len(ok), 'n_infra': len(qids) - len(ok),
                   'hard_pass': hard, 'rate': hard / max(1, len(ok)), 'scores': scores, 'wall_s': round(time.time() - t0, 1),
                   'manifest': manifest, 'skill_ident': ident, 'finished_at': now()}
            eng.j.commit(1, row)
        finally:
            eng.close()
    dump_json(out_dir / 'result.json', row)
    event('eval_done', arm=arm, role=role, subset=subset_name, n=len(qids), hard=hard, ok=len(ok))
    print(f'[{arm}] {role} done n={len(qids)} ok={len(ok)} hard={hard} rate={hard/max(1,len(ok)):.4f}', flush=True)
    return row


# --------------------------------------------------------------------------- selection
def hard_map(scores_or_result):
    sc = scores_or_result.get('scores', scores_or_result) if isinstance(scores_or_result, dict) else scores_or_result
    out = {}
    for q, v in sc.items():
        if isinstance(v, dict):
            if v.get('agent_ok') and not v.get('infra') and v.get('hard') in (0, 1):
                out[str(q)] = int(v['hard'])
        elif v in (0, 1):
            out[str(q)] = int(v)
    return out


def paired_stats(a: dict, b: dict, qids=None):
    import numpy as np, math
    qs = [q for q in (qids if qids is not None else a.keys()) if q in a and q in b]
    if not qs:
        return None
    a_only = sum(1 for q in qs if a[q] == 1 and b[q] == 0)
    b_only = sum(1 for q in qs if a[q] == 0 and b[q] == 1)
    both = sum(1 for q in qs if a[q] == 1 and b[q] == 1)
    neither = sum(1 for q in qs if a[q] == 0 and b[q] == 0)
    n = len(qs)
    diff = np.array([a[q] - b[q] for q in qs], dtype=float)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(10000, n))
    vals = diff[idx].mean(axis=1) * 100
    lo, hi = np.percentile(vals, [2.5, 97.5])
    nn = a_only + b_only; m = min(a_only, b_only)
    if nn == 0:
        p = 1.0
    else:
        lc = math.lgamma(nn + 1) - math.lgamma(m + 1) - math.lgamma(nn - m + 1)
        term = 1.0; rsum = 1.0
        for j in range(1, m + 1):
            term *= (m - (j - 1)) / (nn - m + j); rsum += term
        lp = math.log(2.0) + lc + math.log(rsum) - nn * math.log(2.0)
        p = 1.0 if lp >= 0 else min(1.0, math.exp(lp))
    return {'n_common': n, 'a_hard': sum(a[q] for q in qs), 'b_hard': sum(b[q] for q in qs),
            'a_rate': sum(a[q] for q in qs) / n, 'b_rate': sum(b[q] for q in qs) / n,
            'a_only': a_only, 'b_only': b_only, 'both': both, 'neither': neither,
            'diff_pp': 100.0 * float(diff.mean()), 'ci95_pp': [float(lo), float(hi)], 'mcnemar_p': p}


def decide(gate_promoted, mini_hard, same_as_P, n_mini_valid=559):
    if same_as_P:
        return {'winner': 'P', 'rule': 'NO_CHANGE/same as P: reuse parent', 'tier': 'same_skill'}
    if n_mini_valid < 559:
        return {'winner': 'PENDING', 'rule': 'sample incomplete: restore first', 'tier': 'incomplete'}
    if not gate_promoted:
        tier = 'gate_not_promoted'
        if mini_hard > P_MINI559:
            tier = 'gate_not_promoted_mini_higher_rank_inconsistent'
        return {'winner': 'P', 'rule': f'Gate not promoted (mini={mini_hard}): P', 'tier': tier}
    if mini_hard <= P_MINI559:
        return {'winner': 'P', 'rule': f'Gate promoted but Mini559 {mini_hard} <= P {P_MINI559}: P', 'tier': 'gate_promoted_mini_not_higher'}
    if mini_hard <= 354: t = 'mini_348_354_small'
    elif mini_hard <= 364: t = 'mini_355_364_partial'
    elif mini_hard <= 387: t = 'mini_365_387_clear'
    else: t = 'mini_ge388_ge_skillopt_point'
    return {'winner': 'AR1', 'rule': f'Gate promoted AND Mini559 {mini_hard} > P {P_MINI559}', 'tier': t, 'direct_eligible': mini_hard >= 365}


def cmd_select(gate_row_path, mini_result_path, out_path):
    g = load_json(gate_row_path) or {}
    m = load_json(mini_result_path) if Path(mini_result_path).exists() else None
    mini_hard = None; n_valid = 0
    if m is not None:
        hm = hard_map(m); mini_hard = sum(hm.values()); n_valid = len(hm)
    same = bool(g.get('same_as_P'))
    gp = g.get('promoted')
    gate_promoted = (gp is True) or (gp == 'true')
    dec = decide(gate_promoted, mini_hard if mini_hard is not None else -1, same, n_valid)
    out = {'gate': {k: g.get(k) for k in ('n', 'hard_pass', 'rescues', 'regressions', 'uncertain', 'net', 'promoted', 'same_as_P',
                                          'candidate_len_chars', 'p_len_chars', 'promoted_reason')},
           'mini559_ar1': mini_hard, 'mini559_p': P_MINI559, 'mini559_n_valid': n_valid, 'decision': dec, 'at': now()}
    dump_json(out_path, out); update_state(selection=dec, mini559_ar1=mini_hard)
    event('selection', winner=dec['winner'], tier=dec.get('tier'), mini=mini_hard, gate_promoted=gate_promoted)
    print(json.dumps(dec, ensure_ascii=False)); return out


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd')
    p = sub.add_parser('evidence'); p.add_argument('--dir', default=str(W / 'evidence')); p.add_argument('--seed', type=int, default=42)
    p = sub.add_parser('diagnose'); p.add_argument('--ev', default=str(W / 'evidence')); p.add_argument('--out', default=str(W / 'diagnosis'))
    p = sub.add_parser('revise'); p.add_argument('--ev', default=str(W / 'evidence')); p.add_argument('--diag', default=str(W / 'diagnosis')); p.add_argument('--out', default=str(W / 'diagnosis'))
    p = sub.add_parser('direct'); p.add_argument('--ev', default=str(W / 'evidence')); p.add_argument('--out', default=str(W / 'ablation/direct'))
    p = sub.add_parser('gate'); p.add_argument('--cand', default=str(W / 'diagnosis/candidate_AR1.md')); p.add_argument('--out', default=str(W / 'gate')); p.add_argument('--workers', type=int, default=8)
    p = sub.add_parser('mini'); p.add_argument('--arm', required=True); p.add_argument('--subset', required=True); p.add_argument('--skill', required=True); p.add_argument('--out', required=True); p.add_argument('--workers', type=int, default=8)
    p = sub.add_parser('test'); p.add_argument('--arm', required=True); p.add_argument('--skill', required=True); p.add_argument('--out', required=True); p.add_argument('--workers', type=int, default=8); p.add_argument('--qids-file', default=None)
    p = sub.add_parser('select'); p.add_argument('--gate', default=str(W / 'gate/gate_row.json')); p.add_argument('--mini', default=str(W / 'mini559/AR1/result.json')); p.add_argument('--out', default=str(W / 'selection.json'))
    p = sub.add_parser('analyze')
    p = sub.add_parser('status')
    a = ap.parse_args()
    if a.cmd == 'evidence': print(json.dumps(build_evidence(Path(a.dir), seed=a.seed), ensure_ascii=False)[:400])
    elif a.cmd == 'diagnose': cmd_diagnose(Path(a.ev), Path(a.out))
    elif a.cmd == 'revise': cmd_revise(Path(a.ev), Path(a.diag), Path(a.out))
    elif a.cmd == 'direct': cmd_direct(Path(a.ev), Path(a.out))
    elif a.cmd == 'gate': run_gate(Path(a.cand), Path(a.out), workers=a.workers)
    elif a.cmd == 'mini': run_eval(a.arm, 'mini', a.subset, Path(a.skill), Path(a.out), workers=a.workers)
    elif a.cmd == 'test':
        qids = None
        if a.qids_file:
            q = json.loads(Path(a.qids_file).read_text()); qids = q['qids'] if isinstance(q, dict) else q
        run_eval(a.arm, 'test', 'test2765', Path(a.skill), Path(a.out), workers=a.workers, qids_override=qids)
    elif a.cmd == 'select': cmd_select(Path(a.gate), Path(a.mini), Path(a.out))
    elif a.cmd == 'analyze':
        import subprocess
        r = subprocess.run([sys.executable, str(HERE / 'weekend_appsplus_analyze.py')]); sys.exit(r.returncode)
    elif a.cmd == 'status': print(json.dumps(load_json(W / 'state.json', {}), ensure_ascii=False, indent=1)[:2000])


if __name__ == '__main__':
    main()


# --------------------------------------------------------------------------- analysis / reports (filled in below)

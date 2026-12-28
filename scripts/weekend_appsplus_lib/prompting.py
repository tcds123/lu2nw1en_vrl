"""Prompts + diagnosis/revision (batch-capable) for APPS-Plus weekend."""
import difflib, importlib.util, json, time
from pathlib import Path

def _sys_text(HERE):
    spec = importlib.util.spec_from_file_location('weekend_text', HERE / 'weekend_appsplus_text.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def ev_cases(ev_dir):
    return [json.loads(l) for l in (Path(ev_dir) / 'evidence_input.jsonl').read_text().splitlines() if l.strip()]

def clip(s, n):
    s = str(s or '')
    if len(s) <= n:
        return s
    return s[:n] + f'\n...[excerpt clipped at {n} chars; full text in evidence_input.jsonl]'

def case_text(r, code_limit=(1200, 900)):
    ql, vl = code_limit
    out = [f"### Case {r['qid']}  (category: {r['category']})",
           f"Problem (excerpt):\n{r['question']}",
           f"Parent (current skill) execution: hard={r['parent']['hard']}, pass_rate(soft)={r['parent']['soft']:.3f}, finish={r['parent']['finish']}",
           f"Parent key program (excerpt):\n{clip(r['parent']['code'], ql)}"]
    for v in r['variants']:
        out.append(f"Variant slot {v['slot']}: hard={v['hard']}, pass_rate={v['pass']:.3f}, delta_vs_parent={v['delta']:+.3f}")
        out.append(f"Variant program (excerpt):\n{clip(v['code'], vl)}")
    return "\n".join(out)

def diag_prompt(HERE, records, parent_skill, code_limit=(3000, 1500)):
    tx = _sys_text(HERE)
    body = "\n\n".join(case_text(r, code_limit) for r in records)
    user = (f"## CURRENT SKILL (the system prompt being diagnosed)\n{parent_skill}\n\n"
            f"## TRAINING EXECUTION RECORDS (parent = current skill; variants = different system prompts tried on the SAME task; "
            f"hard=1 means all tests passed; pass_rate=fraction of tests passed)\n\n{body}\n\n## TASK\n{tx.DIAG_PROMPT}\n")
    return tx.DIAG_SYSTEM, user

def revise_prompt(HERE, records, parent_skill, diagnosis, code_limit=(3000, 1500)):
    tx = _sys_text(HERE)
    body = "\n\n".join(case_text(r, code_limit) for r in records)
    user = (f"## PARENT SKILL (the skill to revise)\n{parent_skill}\n\n"
            f"## DIAGNOSIS (from the same training records)\n{diagnosis}\n\n"
            f"## ORIGINAL TRAINING EXECUTION EVIDENCE (key programs for verification)\n\n{body}\n\n"
            f"## TASK\n{tx.REVISE_PROMPT}\n")
    return tx.REVISE_SYSTEM, user

def direct_prompt(HERE, records, parent_skill, code_limit=(3000, 1500)):
    tx = _sys_text(HERE)
    body = "\n\n".join(case_text(r, code_limit) for r in records)
    user = (f"## PARENT SKILL\n{parent_skill}\n\n"
            f"## ORIGINAL TRAINING EXECUTION EVIDENCE\n\n{body}\n\n## TASK\n{tx.DIRECT_PROMPT}\n")
    return tx.REVISE_SYSTEM, user

def strip_wrapping(text):
    import re
    t = (text or '').strip()
    m = re.match(r'^```[A-Za-z0-9_-]*\s*\n(.*?)\n?```\s*$', t, re.S)
    if m and m.group(1).strip():
        return m.group(1).strip() + '\n'
    return t + ('\n' if t and not t.endswith('\n') else '')

def split_batches(HERE, recs, parent, max_chars=320_000, code_limit=(3000, 1500)):
    batches, cur = [], []
    for r in recs:
        cur.append(r)
        _, u = diag_prompt(HERE, cur, parent, code_limit=code_limit)
        if len(u) > max_chars and len(cur) > 1:
            cur.pop(); batches.append(cur); cur = [r]
    if cur:
        batches.append(cur)
    return batches

def edit_call(engine_mod, engine, key, system, user, parent_sha, max_tokens=16384, temperature=0.3):
    def body_of(cap):
        return {'model': engine_mod.MODEL, 'chat_template_kwargs': {'enable_thinking': False}, 'stream': True,
                'temperature': temperature, 'max_tokens': cap,
                'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    payload = {'route': engine_mod.L.BASE_URL, 'role': 'edit', 'qid': '-', 'round': 1, 'slot': None,
               'parent_sha256': parent_sha, 'prompt_skill_sha256': engine_mod.sha_bytes(system.encode()),
               'attempt': 1, 'body': body_of(max_tokens)}
    r = engine.j.call(key, payload, engine.transport)
    if r.get('finish_reason') == 'length' and max_tokens < 16384:
        payload2 = dict(payload); payload2['body'] = body_of(16384)
        r = engine.j.call(key + '#c2', payload2, engine.transport)
    return r

def edit_manifest(engine_mod, kind, **kw):
    return {'mode': 'weekend-edit', 'version': 'appsplus-weekend-1', 'model': engine_mod.MODEL,
            'route': engine_mod.L.BASE_URL, 'response_models': [engine_mod.MODEL], 'max_attempts': 12,
            'max_reserved_tokens': 6_000_000, 'framing_reserve': 1000, **kw}

def diagnose(engine_mod, HERE, ev_dir, out_dir, max_chars=320_000):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    recs = ev_cases(ev_dir); parent = engine_mod.read_skill(engine_mod.P_SKILL)
    batches = split_batches(HERE, recs, parent, max_chars=max_chars)
    assert 1 <= len(batches) <= 4, f'too many diagnosis batches: {len(batches)}'
    prompts = []
    for b in batches:
        s, u = diag_prompt(HERE, b, parent)
        prompts.append((s, u, [r['qid'] for r in b]))
    manifest = edit_manifest(engine_mod, 'diagnose', prompt_sha256=[engine_mod.sha_bytes((s + u).encode()) for s, u, _ in prompts],
                             parent_sha256=engine_mod.sha_bytes(parent.encode()),
                             evidence_sha256=engine_mod.sha_file(Path(ev_dir) / 'evidence_input.jsonl'))
    eng = engine_mod.Engine(out_dir / 'journal.sqlite', manifest)
    contents, metas = [], []
    try:
        for i, (s, u, qids) in enumerate(prompts, 1):
            fn = 'diagnosis_request.md' if len(prompts) == 1 else f'diagnosis_request_{i}.md'
            (out_dir / fn).write_text(f"# system\n{s}\n\n# user\n{u}")
            print(f'[diagnose] batch {i}/{len(prompts)} chars={len(u)} qids={len(qids)}', flush=True)
            r = edit_call(engine_mod, eng, f'diag/{i}/diagnose/-/-', s, u, manifest['parent_sha256'])
            content = r.get('content') or ''
            ok = (not r.get('infra')) and isinstance(r.get('content'), str) and len(content.strip()) > 200
            metas.append({'batch': i, 'qids': qids, 'finish_reason': r.get('finish_reason'), 'model': r.get('model'),
                          'usage': r.get('usage'), 'latency_s': r.get('_latency_s'), 'chars': len(content), 'ok': ok,
                          'prompt_chars': len(u)})
            contents.append(content if ok else f'[batch {i} failed: {r.get("infra") or r.get("finish_reason")}]')
            if len(prompts) > 1:
                (out_dir / f'diagnosis_part{i}.txt').write_text(content)
    finally:
        eng.close()
    full = ('\n\n'.join(contents)).strip()
    (out_dir / 'diagnosis_output.txt').write_text(full)
    meta = {'n_batches': len(prompts), 'batches': metas, 'chars': len(full), 'ok': all(m['ok'] for m in metas),
            'at': engine_mod.now(), 'prompt_sha256': manifest['prompt_sha256']}
    engine_mod.dump_json(out_dir / 'diagnosis_meta.json', meta)
    engine_mod.event('diagnosis', ok=meta['ok'], chars=meta['chars'], n_batches=len(prompts))
    print(json.dumps({k: v for k, v in meta.items() if k != 'batches'})[:500])
    return meta

def revise(engine_mod, HERE, ev_dir, diag_dir, out_dir, max_chars=320_000):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    recs = ev_cases(ev_dir); parent = engine_mod.read_skill(engine_mod.P_SKILL)
    diagnosis = (Path(diag_dir) / 'diagnosis_output.txt').read_text()
    lim = (3000, 1500)
    s, u = revise_prompt(HERE, recs, parent, diagnosis, code_limit=lim)
    while len(u) > max_chars and lim[0] > 800:
        lim = (int(lim[0] * 0.8), int(lim[1] * 0.8))
        s, u = revise_prompt(HERE, recs, parent, diagnosis, code_limit=lim)
    (out_dir / 'revise_request.md').write_text(f"# system\n{s}\n\n# user\n{u}")
    print(f'[revise] prompt chars={len(u)} limit={lim}', flush=True)
    manifest = edit_manifest(engine_mod, 'revise', prompt_sha256=engine_mod.sha_bytes((s + u).encode()),
                             parent_sha256=engine_mod.sha_bytes(parent.encode()),
                             evidence_sha256=engine_mod.sha_file(Path(ev_dir) / 'evidence_input.jsonl'),
                             diagnosis_sha256=engine_mod.sha_file(Path(diag_dir) / 'diagnosis_output.txt'))
    eng = engine_mod.Engine(out_dir / 'revise_journal.sqlite', manifest)
    try:
        r = edit_call(engine_mod, eng, 'rev_ar1/1/revise/-/-', s, u, manifest['parent_sha256'])
    finally:
        eng.close()
    content = r.get('content') or ''
    ok = (not r.get('infra')) and isinstance(r.get('content'), str) and bool(content.strip())
    finish = r.get('finish_reason')
    cand = strip_wrapping(content) if ok else ''
    (out_dir / 'revise_raw.txt').write_text(content)
    (out_dir / 'candidate_AR1.md').write_text(cand)
    ident = engine_mod.skill_identity(cand)
    p_ident = engine_mod.skill_identity(parent)
    same = ident['text_sha256'] == p_ident['text_sha256']
    diff = ''.join(difflib.unified_diff(parent.splitlines(True), cand.splitlines(True), 'P', 'AR1', n=1))
    (out_dir / 'skill_diff_vs_P.txt').write_text(diff)
    meta = {'finish_reason': finish, 'model': r.get('model'), 'usage': r.get('usage'), 'latency_s': r.get('_latency_s'),
            'raw_chars': len(content), 'candidate_chars': len(cand), 'ok': ok, 'same_as_P_bytes': same,
            'prompt_chars': len(u), 'code_limit': lim, 'prompt_sha256': manifest['prompt_sha256'],
            'truncated_suspect': finish == 'length', 'at': engine_mod.now(), 'diff_lines': len(diff.splitlines()),
            **{f'cand_{k}': v for k, v in ident.items()}, **{f'parent_{k}': v for k, v in p_ident.items()}}
    engine_mod.dump_json(out_dir / 'revise_meta.json', meta)
    engine_mod.update_state(candidate={'ident': ident, 'same_as_P': same, 'ok': ok, 'meta': str(out_dir / 'revise_meta.json'), 'at': engine_mod.now()})
    engine_mod.event('revise', ok=ok, chars=len(cand), same_as_P=same, sha=ident['text_sha256'][:12])
    print(json.dumps(meta)[:600])
    return meta

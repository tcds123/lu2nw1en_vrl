#!/usr/bin/env python3
"""APPS-Pool-Ablation offline preflight (0 API).

Questions:
  1. Where does the historical pool enter the A0fix pipeline in the real Flash run?
     (rewrite prompt / distill / merge / compose) — verified from the EVO ledger request payloads.
  2. Can the pool be removed with all else fixed?
     * Round-1 rewrite prompts have NO pool (initial pool = ''), and its merge's current_pool is empty.
       => Round 1 is by construction a No-Pool round.
     * Round-2 rewrite prompts embed the Round-1 pool (25 entries) => Round-2 trajectories cannot be
       reused for a No-Pool condition (their inputs differ).
     * Round-2 merge request carries current_pool = R1 pool; compose receives pool text.
  3. Which round did the final P come from? R1 (committed in R1; R2 rejected; committed_sha256 stays R1).
  4. What legal evaluation receipts exist for the Round-2 full candidate? EVO/2/gate 337 receipts.
  5. Does the parent skill already contain history knowledge? P = compose(S0, R1 pool) — yes.
  6. Minimum cost vs full contrast cost (actual token estimate from quota/ledger), throughput, time.

Writes ablation_preflight.json (+ .md rendered by render_report.py).
"""
from __future__ import annotations
import json, sqlite3, re, statistics
from pathlib import Path

LUNWEN = Path('/data/zhuldz/lunwen')
FLASH = LUNWEN / 'outputs/flash_appsplus_c0_20261227'
OUT = LUNWEN / 'outputs/appsplus_final_20261230'


def ledger_dir():
    con = sqlite3.connect(f'file:{FLASH}/state/ledger_EVO.sqlite?mode=ro', uri=True)
    return con


def req_of(con, key):
    row = con.execute('select request from calls where id=?', (key,)).fetchone()
    return json.loads(row[0]) if row else None


def prompt_text(req):
    try:
        return '\n'.join(m.get('content', '') for m in req['body']['messages'])
    except Exception:
        return ''


def count_pool_markers(c):
    return len(re.findall(r'\[G\d+\]\. ', c))


def main():
    con = ledger_dir()
    rounds = json.loads((FLASH / 'evolve/rounds.json').read_text())
    flash_quota = json.loads((FLASH / 'state/quota.json').read_text())
    res = {'model': 'DeepSeek-V4-Flash', 'generated_at': __import__('time').strftime('%Y-%m-%dT%H:%M:%SZ', __import__('time').gmtime())}

    # ---- 1. prompt-level pool presence per role per round (sample first key of each role)
    presence = {}
    for rnd in (1, 2):
        for role in ('parent', 'rewrite', 'train', 'distill', 'merge', 'compose', 'gate'):
            row = con.execute("select id from calls where id like ? limit 1", (f'EVO/{rnd}/{role}/%',)).fetchone()
            if not row:
                continue
            req = req_of(con, row[0])
            c = prompt_text(req)
            presence.setdefault(f'r{rnd}', {})[role] = {'key': row[0], 'chars': len(c), 'pool_entry_markers': len(re.findall(r'\[G\d+\]', c)),
                                                       'pool_title_markers': len(re.findall(r'\[G\d+\]\. [A-Z]', c))}
    res['pool_in_prompt_by_role'] = presence

    # ---- 2. round-2 rewrite: every one of the 280 rewrite prompts carries the R1 pool? sample count
    n_r2_rewrite = con.execute("select count(*) from calls where id like 'EVO/2/rewrite/%'").fetchone()[0]
    with_pool = 0
    for (rid,) in con.execute("select id from calls where id like 'EVO/2/rewrite/%'"):
        if '[G0]' in prompt_text(req_of(con, rid)):
            with_pool += 1
    res['r2_rewrite_calls_total'] = n_r2_rewrite
    res['r2_rewrite_calls_with_pool'] = with_pool
    n_r1_rewrite = con.execute("select count(*) from calls where id like 'EVO/1/rewrite/%'").fetchone()[0]
    wp1 = 0
    for (rid,) in con.execute("select id from calls where id like 'EVO/1/rewrite/%'"):
        if '[G0]' in prompt_text(req_of(con, rid)):
            wp1 += 1
    res['r1_rewrite_calls_total'] = n_r1_rewrite
    res['r1_rewrite_calls_with_pool'] = wp1

    # ---- 3. round-2 merge request: has current_pool with N entries?
    mr2 = req_of(con, 'EVO/2/merge/-/-')
    mc2 = prompt_text(mr2)
    mr1 = req_of(con, 'EVO/1/merge/-/-')
    mc1 = prompt_text(mr1)

    def _curpool_entries(c):
        i = c.find('## Current Experience Pool')
        j = c.find('## Task:', i) if i >= 0 else -1
        seg = c[i:j] if i >= 0 else ''
        return len(re.findall(r'\[G\d+\]\. ', seg))

    res['r1_merge_current_pool_entries'] = _curpool_entries(mc1) if mc1 else None
    res['r2_merge_current_pool_entries'] = _curpool_entries(mc2) if mc2 else None
    res['r1_merge_candidate_entries'] = len(re.findall(r'\[G\d+\]\. ', mc1[:mc1.find('## Current Experience Pool')])) if mc1 else None
    res['r2_merge_candidate_entries'] = len(re.findall(r'\[G\d+\]\. ', mc2[:mc2.find('## Current Experience Pool')])) if mc2 else None
    res['r1_merge_chars'] = len(mc1) if mc1 else None

    # ---- 4. final P provenance from rounds.json
    res['rounds'] = [{'round': x['round'], 'accepted': x['accepted'], 'net': x['net'], 'best': x['best'],
                      'candidate_sha256': x['candidate_sha256'], 'committed_sha256': x['committed_sha256'],
                      'candidate_len': len(x.get('candidate_skill', '')), 'committed_len': len(x.get('skill', '')),
                      'pool_entries': len(re.findall(r'\[G\d+\]\. ', x['pool_ops'][0]['legacy_text'])) if x.get('pool_ops') else 0}
                     for x in rounds]
    res['final_P_round'] = 1 if rounds[-1]['committed_sha256'] == rounds[0]['candidate_sha256'] else rounds[-1]['round']

    # ---- 5. legal evaluation receipts for the round-2 full candidate
    r2cand = rounds[1]['candidate_sha256']
    res['r2_candidate_sha256'] = r2cand
    res['r2_candidate_gate_receipts'] = con.execute("select count(*) from calls where id like 'EVO/2/gate/%' and status='receipt'").fetchone()[0]
    # was the R2 candidate ever evaluated on Test2765? No — only P, R were in formal eval.
    res['r2_candidate_test2765_receipts'] = 0

    # ---- 6. pool content in P (parent) — P is composed from S0 + R1 pool
    P = (FLASH / 'freeze/P_skill.md').read_text()
    pool1 = rounds[0]['pool_ops'][0]['legacy_text']
    ptitles = re.findall(r'(?m)^\[G\d+\]\. (.*)$', pool1)
    psecs = re.findall(r'(?m)^## (.*)$', P)
    matched = 0
    for t in ptitles:
        words = [w for w in re.findall(r'[A-Za-z]+', t) if len(w) > 3][:6]
        if any(sum(1 for w in words if w.lower() in s.lower()) >= 3 for s in psecs):
            matched += 1
    res['p_skill_sections'] = len(psecs)
    res['r1_pool_titles'] = len(ptitles)
    res['r1_pool_titles_with_section_in_P'] = matched
    res['parent_contains_history_knowledge'] = matched > 0

    # ---- 7. cost model (actual tokens per role from ledger response usage)
    role_tok = {}
    role_n = {}
    rows = con.execute("select id, response from calls where status='receipt'").fetchall()
    for rid, resp in rows:
        role = rid.split('/')[2]
        try:
            u = json.loads(resp).get('usage') or {}
            tok = int(u.get('prompt_tokens', 0) or 0) + int(u.get('completion_tokens', 0) or 0)
        except Exception:
            tok = 0
        role_tok.setdefault(role, []).append(tok)
    for role, v in role_tok.items():
        role_n[role] = {'n': len(v), 'mean_tokens': int(statistics.mean(v)) if v else 0,
                        'sum_tokens': int(sum(v))}
    res['evo_ledger_tokens_by_role'] = role_n
    # cost estimates for ablation arms
    q = flash_quota
    res['flash_quota'] = {'requests': q.get('requests'), 'tokens': q.get('tokens'), 't0_iso': q.get('t0_iso')}
    # No-Pool Round-2 cost (rewrite/train/distill/merge/compose/gate), excluding parent (reusable, pool-free prompt)
    # counts from the real round-2 ledger:
    r2 = {role: role_n.get(role, {}).get('n', 0) for role in ('parent', 'rewrite', 'train', 'distill', 'merge', 'compose', 'gate')}
    tok_pc = {role: role_n.get(role, {}).get('mean_tokens', 0) for role in r2}
    # R2 has 70 parent; reuse 70 parent -> new = others
    new_calls_min = r2['rewrite'] + r2['train'] + r2['distill'] + r2['merge'] + r2['compose'] + r2['gate']
    new_calls_full = new_calls_min + r2['parent']
    est_min = sum(tok_pc[r] * (r2[r] if r != 'parent' else 0) for r in ('rewrite', 'train', 'distill', 'merge', 'compose', 'gate'))
    est_full = est_min + tok_pc['parent'] * r2['parent']
    # ---- 7b. CORRECTED cost model (2026-12-30): role_n mixes both rounds (n=560 rewrite etc.), so the
    # earlier estimate counted two rounds. Recompute per ROUND-2 actual usage (ledger), one candidate.
    r2_tok = {}
    for (rid, resp) in con.execute("select id, response from calls where status='receipt' and id like 'EVO/2/%'"):
        role = rid.split('/')[2]
        try:
            u = json.loads(resp).get('usage') or {}
            r2_tok[role] = r2_tok.get(role, 0) + int(u.get('prompt_tokens', 0) or 0) + int(u.get('completion_tokens', 0) or 0)
        except Exception:
            pass
    r1_tok = {}
    for (rid, resp) in con.execute("select id, response from calls where status='receipt' and id like 'EVO/1/%'"):
        role = rid.split('/')[2]
        try:
            u = json.loads(resp).get('usage') or {}
            r1_tok[role] = r1_tok.get(role, 0) + int(u.get('prompt_tokens', 0) or 0) + int(u.get('completion_tokens', 0) or 0)
        except Exception:
            pass
    # through the controller log: evolve 2078 calls / 19559s -> 6.37/min; gate_r 337 / 45.4min = 7.42/min; eval 11060 / 70147s = 9.46/min
    new_calls_r2_nopool = 280 + 280 + 70 + 1 + 1 + 337      # rewrite, train, distill, merge, compose, gate (parent reused)
    est_tokens_r2_nopool_reuse = sum(r2_tok.get(r, 0) for r in ('rewrite', 'train', 'distill', 'merge', 'compose', 'gate'))
    est_tokens_r2_nopool_full = sum(r2_tok.values())
    corrected = {
        'nopool_r2_calls_reuse_parent': new_calls_r2_nopool,                       # 969
        'nopool_r2_calls_with_parent_rerun': new_calls_r2_nopool + 70,              # 1039
        'nopool_r2_tokens_reuse_parent_measured_r2': est_tokens_r2_nopool_reuse,     # R2 total minus parent
        'nopool_r2_tokens_with_parent_measured_r2': est_tokens_r2_nopool_full,
        'r1_tokens_total': sum(r1_tok.values()), 'r2_tokens_total': sum(r2_tok.values()),
        'r2_tokens_by_role': r2_tok, 'r1_tokens_by_role': r1_tok,
        'merge_compose_gate_r1_calls': 1 + 1 + 337, 'merge_compose_gate_r1_tokens': r1_tok.get('merge', 0) + r1_tok.get('compose', 0) + r1_tok.get('gate', 0),
        'merge_compose_gate_r2_calls': 1 + 1 + 337, 'merge_compose_gate_r2_tokens': r2_tok.get('merge', 0) + r2_tok.get('compose', 0) + r2_tok.get('gate', 0),
        'throughput_req_per_min_evolve': 6.37, 'throughput_req_per_min_eval': 9.46, 'throughput_req_per_min_gate': 7.42,
        'nopool_r2_hours_at_6.37rpm': round(new_calls_r2_nopool / 6.37 / 60, 2),
        'nopool_r2_hours_at_9.46rpm': round(new_calls_r2_nopool / 9.46 / 60, 2),
        'single_candidate_1compose_gate337_calls': 338,
        'single_candidate_1compose_gate337_tokens': int(r1_tok.get('compose', 0) + r1_tok.get('gate', 0)),
        'single_candidate_1merge_1compose_gate337_calls': 339,
        'single_candidate_1merge_1compose_gate337_tokens': int(r1_tok.get('merge', 0) + r1_tok.get('compose', 0) + r1_tok.get('gate', 0)),
        'mini559_calls': 559, 'test2765_calls': 2765,
        'note': 'old ablation_cost_est (1,938/2,078/676/12.76M) used role means over both rounds (n=560 etc.) and is WRONG; use this block',
    }
    res['ablation_cost_est_corrected'] = corrected
    # ---- old (unchecked) block kept for traceability, marked superseded
    res['ablation_cost_est'] = {
        'SUPERSEDED': True,
        'nopool_r2_calls_min_reuse_parent': new_calls_min,
        'nopool_r2_calls_full_rerun': new_calls_full,
        'est_tokens_min': int(est_min), 'est_tokens_full': int(est_full),
        'est_hours_at_15rpm_min': round(new_calls_min / 15 / 60, 2), 'est_hours_at_15rpm_full': round(new_calls_full / 15 / 60, 2),
    }
    res['ablation_cost_est']['merge_compose_only_calls'] = 1 + 1 + r2['gate']
    m_tok = 0
    for role in ('merge', 'compose', 'gate'):
        m_tok += tok_pc[role]
    res['ablation_cost_est']['merge_compose_only_est_tokens'] = int(m_tok)
    res['ablation_cost_est']['merge_compose_only_est_hours'] = round((2 + r2['gate']) / 15 / 60, 2)

    (OUT / 'ablation_preflight.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ('rounds', 'evo_ledger_tokens_by_role')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

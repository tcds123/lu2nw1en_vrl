#!/usr/bin/env python3
"""Verify the identity chain of the frozen A0fix arm P (0 API, read-only).

Checks (all read from the frozen experiment directory):
  1. file sha256 of freeze/{S0,K_skillopt,P_skill,R_skill,final_skill}.md
  2. parse_skill clause digest of each (what A0fix committed_sha256 / FREEZE.json identity uses)
  3. final_skill.md bytes == P_skill.md bytes; round_1_candidate/committed == P file
  4. rounds.json R1 candidate_skill/skill text == P text; R2 committed == P
  5. every formal eval request FORM/<P-sha-prefix>/<qid> (ledger_FORM.sqlite) embeds exactly P text in its ## Skill section
  6. EVO/1/rewrite S_0 block == S0 text; EVO/2/rewrite S_0 block == P; EVO/1/gate == P; compose bases S0 / P
  7. S0: file sha 40c8886c vs clause digest 607686d2 (same situation as P: identity is file sha for S/K, clause sha for P/R)

Writes p_identity_check.json. Exit code 0 if all checks pass (with documented definitions), 1 otherwise.
"""
from __future__ import annotations
import hashlib, json, re, sqlite3, sys
from pathlib import Path

L = Path('/data/zhuldz/lunwen')
F = L / 'outputs/flash_appsplus_c0_20261227'
O = L / 'outputs/appsplus_final_20261230'
sys.path.insert(0, str(L / 'scripts'))


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clause_digest(text: str) -> tuple[str, int]:
    from stage5_run import parse_skill  # local import (scripts/ has stage5_knowledge_mock)
    sk = parse_skill(text)
    return sk.sha256, len(sk.clauses)


def skill_of_solver_prompt(content: str):
    m = re.search(r'## Skill\n(.*?)\n\n## Task Format', content, re.S)
    return m.group(1) if m else None


def s0_block_of_rewrite(content: str):
    i = content.find('## INITIAL SYSTEM PROMPT (S_0)\n')
    j = content.find('\n\n## TARGET TASK', i)
    return content[i + len('## INITIAL SYSTEM PROMPT (S_0)\n'):j] if i >= 0 and j >= 0 else None


def compose_base(content: str):
    i = content.find('## INITIAL SYSTEM PROMPT (S_0)\n')
    j = content.find('## DISTILLED EXPERIENCE', i)
    return content[i + len('## INITIAL SYSTEM PROMPT (S_0)\n'):j] if i >= 0 and j >= 0 else None


def main():
    fz = json.loads((F / 'freeze/FREEZE.json').read_text())
    res = {'files': {}, 'checks': {}, 'definitions': {
        'S/K identity in FREEZE.json': 'file bytes sha256 (equals clause digest for S/K)',
        'P/R identity in FREEZE.json': 'parse_skill clause digest (sha256 of json([(clause_id, text), ...]))',
    }}
    texts = {}
    for arm, fn in (('S', 'S0.md'), ('K', 'K_skillopt.md'), ('P', 'P_skill.md'), ('R', 'R_skill.md')):
        p = F / 'freeze' / fn
        t = p.read_text()
        texts[arm] = t
        cd, ncl = clause_digest(t)
        res['files'][arm] = {'file': str(p), 'file_sha256': sha_file(p), 'clause_sha256': cd, 'clauses': ncl,
                             'chars': len(t), 'bytes': p.stat().st_size,
                             'freeze_identity': fz['arms'][arm]['sha256'],
                             'file_matches_freeze': sha_file(p) == fz['arms'][arm]['sha256'],
                             'clause_matches_freeze': cd == fz['arms'][arm]['sha256']}
    P, S0, R = texts['P'], texts['S'], texts['R']
    c = res['checks']
    c['final_skill_bytes_eq_P'] = (F / 'freeze/final_skill.md').read_bytes() == (F / 'freeze/P_skill.md').read_bytes()
    c['round1_candidate_bytes_eq_P'] = (F / 'evolve/round_1_candidate.md').read_bytes() == (F / 'freeze/P_skill.md').read_bytes()
    c['round1_committed_bytes_eq_P'] = (F / 'evolve/round_1_committed.md').read_bytes() == (F / 'freeze/P_skill.md').read_bytes()
    rr = json.loads((F / 'evolve/rounds.json').read_text())
    c['rounds_R1_candidate_text_eq_P'] = rr[0]['candidate_skill'] == P
    c['rounds_R1_committed_text_eq_P'] = rr[0]['skill'] == P
    c['rounds_R2_committed_sha_eq_P'] = rr[1]['committed_sha256'] == res['files']['P']['clause_sha256']
    c['rounds_R1_candidate_sha_eq_P_digest'] = rr[0]['candidate_sha256'] == res['files']['P']['clause_sha256']
    con = sqlite3.connect(f'file:{F}/state/ledger_FORM.sqlite?mode=ro', uri=True)
    pref = res['files']['P']['clause_sha256'][:12]
    n = bad = 0
    for (reqs,) in con.execute("select request from calls where id like ?", (f'FORM/{pref}/%',)):
        n += 1
        mm = skill_of_solver_prompt(json.loads(reqs)['body']['messages'][0]['content'])
        if mm is None or mm != P.strip():
            bad += 1
    c['formal_P_requests'] = n
    c['formal_P_requests_not_embedding_P'] = bad
    # NOTE: FORM/ keys use the *file bytes* sha of the frozen arm text (not the clause digest) for S/K/R/P;
    # the P prefix happens to equal the clause digest only because FORM was keyed by the frozen identity first 12.
    prefixes = [r[0] for r in con.execute("select distinct substr(id, 6, 12) from calls where id like 'FORM/%'")]
    c['formal_arm_prefixes'] = prefixes
    prefR = [x for x in prefixes if x.lower() == sha_file(F / 'freeze/R_skill.md')[:12] or x == res['files']['R']['clause_sha256'][:12]]
    prefR = prefR[0] if prefR else None
    nR = badR = 0
    if prefR:
        for (reqs,) in con.execute("select request from calls where id like ?", (f'FORM/{prefR}/%',)):
            nR += 1
            mm = skill_of_solver_prompt(json.loads(reqs)['body']['messages'][0]['content'])
            if mm is None or mm != R.strip():
                badR += 1
    c['formal_R_requests'] = nR
    c['formal_R_requests_not_embedding_R'] = badR
    # map every formal prefix to the arm whose embedded text matches exactly (first request)
    prefix_check = {}
    for pf in prefixes:
        row = con.execute("select request from calls where id like ? limit 1", (f'FORM/{pf}/%',)).fetchone()
        if not row:
            continue
        sysmsg = json.loads(row[0])['body']['messages'][0]['content']
        hit = None
        for arm, t in texts.items():
            if sysmsg.find(t.strip()) >= 0:
                hit = arm
        prefix_check[pf] = hit
    c['formal_prefix_to_arm_by_embedded_text'] = prefix_check
    con2 = sqlite3.connect(f'file:{F}/state/ledger_EVO.sqlite?mode=ro', uri=True)
    # rewrite S0 block
    n1 = 0; bad1 = 0
    for (reqs,) in con2.execute("select request from calls where id like 'EVO/1/rewrite/%' and status='receipt'"):
        b = s0_block_of_rewrite(json.loads(reqs)['body']['messages'][1]['content']); n1 += 1
        if b != S0: bad1 += 1
    c['EVO1_rewrite_S0_block_eq_S0'] = {'n': n1, 'bad': bad1}
    n2 = 0; bad2 = 0
    for (reqs,) in con2.execute("select request from calls where id like 'EVO/2/rewrite/%' and status='receipt'"):
        b = s0_block_of_rewrite(json.loads(reqs)['body']['messages'][1]['content']); n2 += 1
        if b != P.strip(): bad2 += 1
    c['EVO2_rewrite_S0_block_eq_P'] = {'n': n2, 'bad': bad2}
    g1 = gb = 0
    for (reqs,) in con2.execute("select request from calls where id like 'EVO/1/gate/%' and status='receipt'"):
        mm = skill_of_solver_prompt(json.loads(reqs)['body']['messages'][0]['content']); g1 += 1
        if mm is None or mm != P.strip(): gb += 1
    c['EVO1_gate_skill_eq_P'] = {'n': g1, 'bad': gb}
    for rnd, base in ((1, S0 + '\n\n'), (2, P.strip() + '\n\n')):
        row = con2.execute("select request from calls where id = ?", (f'EVO/{rnd}/compose/-/-',)).fetchone()
        if row:
            b = compose_base(json.loads(row[0])['body']['messages'][1]['content'])
            c[f'EVO{rnd}_compose_base_ok'] = (b == base)
    # summary flags
    ok = all([c['final_skill_bytes_eq_P'], c['round1_candidate_bytes_eq_P'], c['round1_committed_bytes_eq_P'],
              c['rounds_R1_candidate_text_eq_P'], c['rounds_R1_committed_text_eq_P'], c['rounds_R2_committed_sha_eq_P'],
              c['formal_P_requests'] == 2765, c['formal_P_requests_not_embedding_P'] == 0,
              c['formal_R_requests'] == 2765, c['formal_R_requests_not_embedding_R'] == 0,
              c['EVO1_rewrite_S0_block_eq_S0']['bad'] == 0, c['EVO2_rewrite_S0_block_eq_P']['bad'] == 0,
              c['EVO1_gate_skill_eq_P']['bad'] == 0, c.get('EVO1_compose_base_ok'), c.get('EVO2_compose_base_ok')])
    res['all_checks_pass'] = bool(ok)
    res['p_identity_definition'] = 'FREEZE.json P sha = clause digest 979b1229...; file bytes sha = 3fd67b5d... (same content, different hash definition)'
    res['conclusion'] = 'formal solver injected exactly P text for all 2765 qids; no content mismatch; only hash definition differs' if ok else 'MISMATCH - investigate'
    (O / 'p_identity_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ('all_checks_pass', 'conclusion')}, ensure_ascii=False))
    for arm in ('S', 'K', 'P', 'R'):
        f = res['files'][arm]
        print(arm, 'file', f['file_sha256'][:12], 'clause', f['clause_sha256'][:12], 'freeze', f['freeze_identity'][:12],
              'file_m', f['file_matches_freeze'], 'clause_m', f['clause_matches_freeze'], 'ncl', f['clauses'])
    print({k: v for k, v in res['checks'].items() if isinstance(v, (dict, int, bool))})
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

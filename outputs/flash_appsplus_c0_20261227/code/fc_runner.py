#!/usr/bin/env python3
"""Flash APPS-Plus C0 — phase runner (idempotent, resume-friendly).

Phases:
  fixtures   synthetic fixture acceptance (offline, no API)
  smoke      <=12 synthetic API requests (stdin / class / fn / diagnose / revise / long context)
  s0         Flash S0 on Train785 (fail pool) + Gate337 (gate reference); optional dev Mini559
  evolve     Flash A0fix two rounds (R1, R2) with Flash S0 start
  evidence   AR evidence from P's own training records; Train-only supplementary collection if needed
  ar         one diagnose + one revise -> candidate R
  gate_r     R on Gate337 (only if R valid, != P)
  mini       P Mini559; R Mini559 (if R valid != P)
  select     locked selection -> freeze/FREEZE.json
  eval       4 arms x Test2765 (shuffled, interleaved) — only after freeze
  analyze    tables / stats inputs (delegates to fc_analyze.py)

State files: state/state.json, state/events.jsonl, state/ledger_*.sqlite, state/quota.json, logs/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

EXP = Path('/data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227')
sys.path.insert(0, str(EXP / 'code'))
import fc_contract as C  # noqa: E402
import fc_engine as E  # noqa: E402
import fc_ar as AR  # noqa: E402
import stage5_run as R  # noqa: E402

STATE = EXP / 'state'
STATE.mkdir(parents=True, exist_ok=True)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def load_json(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except FileNotFoundError:
        return default


def dump_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    os.replace(tmp, p)


def event(name, **kw):
    with open(STATE / 'events.jsonl', 'a') as f:
        f.write(json.dumps({'ts': now(), 'event': name, **kw}, ensure_ascii=False) + '\n')


def update_state(**kw):
    p = STATE / 'state.json'; st = load_json(p, {}) or {}; st.update(kw); st['updated'] = now(); dump_json(p, st); return st


def all_items():
    return {str(x['id']): x for x in json.loads(C.TEST_ITEMS.read_text())}


def train_items():
    return {str(x['id']): x for x in json.loads(C.TRAIN_ITEMS.read_text())}


def val_items():
    return {str(x['id']): x for x in json.loads(C.VAL_ITEMS.read_text())}


def qids_sets():
    dev = [str(q) for q in json.loads(C.MINI_DEV.read_text())['qids']]
    ver = [str(q) for q in json.loads(C.MINI_VERIFY.read_text())['qids']]
    return dev, ver


def gate_qids():
    m = json.loads(C.MANIFEST_STAGE5.read_text())
    return [str(q) for q in m['historical_val_gate_eligible']['sorted_ids']]


def s0_text():
    return C.S_SKILL.read_text()


def training_order(fail_qids, rounds=2, train_n=70):
    rng = random.Random(42)
    pool = sorted(fail_qids, key=int)
    rng.shuffle(pool)
    order = pool * ((rounds * train_n) // len(pool) + 2)
    return [order[i * train_n:(i + 1) * train_n] for i in range(rounds)]


# --------------------------------------------------------------------------- generic evaluation
def eval_skill(eng, stage, prefix, skill_text, items, workers=8):
    """C0-evaluate skill_text on items (qid->item). Ledger key <prefix>/<qid>; one logical call each."""
    led = eng.ledger(stage)
    qs = list(items)
    out = {}

    def one(qid):
        it = items[qid]
        pl = E.solve_payload(skill_text, it, 'solve')
        key = f'{prefix}/{qid}'
        r = eng.call(stage, key, pl)
        shp = C.item_shape(it)
        if r.get('infra'):
            return qid, {'hard': None, 'soft': 0.0, 'pass_rate': 0.0, 'reason': 'infra', 'infra': True,
                         'agent_ok': False, 'route': shp, 'finish_reason': r.get('finish_reason')}
        j = C.judge_c0(it, r.get('content') or '')
        j['finish_reason'] = r.get('finish_reason')
        j['usage'] = r.get('usage')
        return qid, j

    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, q): q for q in qs}
        for fut in as_completed(futs):
            q, res = fut.result()
            out[q] = res; done += 1
            if done % 50 == 0 or done == len(qs):
                hp = sum(1 for v in out.values() if v.get('hard') == 1)
                print(f'[{prefix}] {done}/{len(qs)} hard={hp} elapsed={time.time()-t0:.0f}s', flush=True)
    return out


def summarize(scores):
    ok = [q for q, v in scores.items() if v.get('hard') in (0, 1) and not v.get('infra')]
    hard = sum(1 for q in ok if scores[q]['hard'] == 1)
    return {'n': len(scores), 'n_ok': len(ok), 'n_infra': len(scores) - len(ok), 'hard_pass': hard,
            'rate': round(hard / max(1, len(ok)), 6)}


# --------------------------------------------------------------------------- phases
def phase_s0(eng, workers=8):
    """Flash S0 on Train785 and Gate337."""
    s = s0_text()
    train = train_items()
    val = val_items()
    # --- train 785
    rec = load_json(EXP / 'evolve/s0_train785/scores.json')
    if rec is None:
        print('[s0] train785 ...', flush=True)
        sc = eval_skill(eng, 'S0', 'S0/train', s, train, workers=workers)
        rec = sc
        dump_json(EXP / 'evolve/s0_train785/scores.json', rec)
        print('[s0] train785', summarize(sc), flush=True)
    # knobs: fail pool source 'c0' (hard==0) or 'c0_or_infra' (hard==0 or infra) — default c0; infra is not an algorithm failure
    s0_train = {q: v['hard'] for q, v in rec.items() if v.get('hard') in (0, 1) and not v.get('infra')}
    update_state(s0_train=summarize(rec))
    event('s0_train_done', **summarize(rec))
    # --- gate 337
    gq = gate_qids()
    gitems = {q: val[q] for q in gq}
    rec = load_json(EXP / 'evolve/s0_gate337/scores.json')
    if rec is None:
        print('[s0] gate337 ...', flush=True)
        rec = eval_skill(eng, 'S0', 'S0/gate', s, gitems, workers=workers)
        dump_json(EXP / 'evolve/s0_gate337/scores.json', rec)
    s0_gate = {q: v['hard'] for q, v in rec.items() if v.get('hard') in (0, 1) and not v.get('infra')}
    dump_json(EXP / 'evolve/s0_gate337/s0_hard.json', s0_gate)
    update_state(s0_gate=summarize(rec))
    event('s0_gate_done', **summarize(rec))
    return s0_train, s0_gate


def _gate_items(s0_gate):
    val = val_items()
    out = []
    for q in gate_qids():
        it = dict(val[q]); it['s0_hard'] = s0_gate.get(q, 0); it['test_repr'] = 'stdin/stdout'
        out.append(it)
    return out


def phase_evolve(eng, workers=8):
    """Flash A0fix two rounds."""
    s0_train, s0_gate = phase_s0(eng, workers=workers)
    train = train_items()
    pool_q = [q for q, h in s0_train.items() if h == 0]
    order = training_order(pool_q, 2, 70)
    round_qids = {1: order[0], 2: order[1]}
    dump_json(EXP / 'evolve/round_qids.json', {'fail_pool': sorted(pool_q, key=int), 'round1': order[0], 'round2': order[1]})
    gate_items = _gate_items(s0_gate)
    rounds = E.run_a0fix(eng, round_qids, gate_items, train, s0_text(), EXP / 'evolve', workers=workers, max_rounds=2)
    st = []
    for r in rounds:
        st.append({'round': r['round'], 'accepted': r['accepted'], 'net': r['net'], 'best': r['best'],
                   'candidate_sha256': r['candidate_sha256'], 'parent_sha256': r['parent_sha256'],
                   'committed_sha256': r['committed_sha256'], 'gate_executed': r['gate_executed']})
    update_state(evo=st)
    event('evolve_done', rounds=st)
    return rounds


def final_parent(rounds):
    """Return (P_text, P_sha, P_is_new, p_gate_net, p_gate_scores, source_round_info)."""
    s = s0_text()
    committed_sha = R.parse_skill(s).sha256
    promoted_rounds = [r for r in rounds if r['accepted']]
    if not promoted_rounds:
        return s, committed_sha, False, 0, None, None
    last = rounds[-1]
    # final committed = last round's committed skill
    p_text = last['skill']
    p_sha = last['committed_sha256']
    if p_sha == R.parse_skill(s).sha256:
        return s, committed_sha, False, 0, None, None
    # gate record of the committed round: the accepted round that produced it
    src = None
    for r in rounds:
        if r['candidate_sha256'] == p_sha and r['accepted']:
            src = r
    return p_text, p_sha, True, last['best'], (src['gate'] if src else None), {'producing_round': src['round'] if src else None}


def phase_evidence(eng, workers=8):
    """Build AR evidence for the final parent P from its own training records (or supplementary collection)."""
    rounds = load_json(EXP / 'evolve/rounds.json')
    p_text, p_sha, p_is_new, p_net, p_gate, src = final_parent(rounds)
    if not p_is_new:
        update_state(ar_evidence={'skipped': 'no promoted parent (both rounds rejected) -> F=S, no AR'})
        event('ar_evidence_skipped', reason='no_promoted_parent')
        return None
    train = train_items()
    led = eng.ledger('EVO')
    progs = {}
    for r in rounds:
        for it in r['items']:
            q = str(it['qid'])
            progs[f'{r["round"]}/programs/{q}'] = led.get_artifact(f'{r["round"]}/programs/{q}')
            progs[f'{r["round"]}/distill/{q}'] = led.get_artifact(f'{r["round"]}/distill/{q}')
    for k, v in list(progs.items()):
        if v is None:
            progs.pop(k)
    recs = AR.records_from_rounds(rounds, p_sha, train, progs)
    chosen, picked, cat_stats = AR.select_evidence(recs, seed=42)
    ev_dir = EXP / 'evolve/evidence_from_records'
    meta = {'source': 'EVO records with solver parent == P', 'n_usable_records': len(recs), 'cat_stats': cat_stats}
    # supplementary Train-only collection if the records are insufficient (or there are none)
    need_sup = len(recs) == 0 or AR.evidence_shortfall(chosen)
    if need_sup:
        print(f'[evidence] records={len(recs)} selected={len(picked)} shortfall -> supplementary Train-only collection', flush=True)
        s0_train, _ = phase_s0(eng, workers=workers)
        pool_q = [q for q, h in s0_train.items() if h == 0]
        order = training_order(pool_q, 1, 70)[0]
        # collect in the locked training order; stop early when targets reachable from merged set
        sup_qids = [q for q in order if q not in recs]
        sup_recs = {}
        # collect sequentially-ish in chunks of 10 until enough
        idx = 0
        while idx < len(sup_qids):
            chunk = sup_qids[idx:idx + 10]; idx += 10
            part = AR.supplementary_collect(eng, p_text, p_sha, chunk, train, workers=workers)
            sup_recs.update(part)
            merged = dict(recs); merged.update(sup_recs)
            ch2, pk2, st2 = AR.select_evidence(merged, seed=42)
            if len(merged) >= 70 or not AR.evidence_shortfall(ch2):
                recs = merged; chosen, picked, cat_stats = ch2, pk2, st2
                break
            recs = merged; chosen, picked, cat_stats = ch2, pk2, st2
        meta['supplementary'] = {'collected': len(sup_recs), 'qids': sorted(sup_recs, key=int)}
    meta['cat_stats'] = cat_stats
    g = AR.write_evidence(ev_dir, recs, chosen, picked, p_sha, meta, seed=42)
    update_state(ar_evidence={'n': g['n_selected'], 'cats': g['selected_by_category'], 'meta_sha256': g['manifest_sha256'],
                              'supplementary': meta.get('supplementary')})
    event('ar_evidence_done', n=g['n_selected'], cats=g['selected_by_category'], supplementary=bool(meta.get('supplementary')))
    return g


def phase_ar(eng, workers=8):
    """One diagnose + one revise -> candidate R."""
    rounds = load_json(EXP / 'evolve/rounds.json')
    p_text, p_sha, p_is_new, p_net, p_gate, src = final_parent(rounds)
    if not p_is_new:
        update_state(ar={'skipped': 'no promoted parent'})
        return None
    ev_dir = EXP / 'evolve/evidence_from_records'
    if not (ev_dir / 'evidence_input.jsonl').exists():
        phase_evidence(eng, workers=workers)
    out = EXP / 'ar'
    if (out / 'diagnosis_output.txt').exists() and (out / 'diagnosis_meta.json').exists():
        dm = json.loads((out / 'diagnosis_meta.json').read_text())
    else:
        dm = AR.diagnose(eng, ev_dir, out, p_text, p_sha)
    if not dm.get('ok'):
        raise RuntimeError('diagnose failed (infra); will retry on next run')
    rm = AR.revise(eng, ev_dir, out, out, p_text, p_sha)
    update_state(ar={'diagnose': {k: dm[k] for k in ('ok', 'chars', 'finish_reason')},
                     'revise': {k: rm[k] for k in ('ok', 'candidate_chars', 'same_as_P', 'finish_reason', 'candidate_sha256')}})
    event('ar_done', diagnose_ok=dm['ok'], revise_ok=rm['ok'], same_as_P=rm['same_as_P'])
    return rm


def phase_gate_r(eng, workers=8):
    """R on Gate337 with Flash S0 gate reference."""
    rounds = load_json(EXP / 'evolve/rounds.json')
    p_text, p_sha, p_is_new, p_net, p_gate, src = final_parent(rounds)
    rm = load_json(EXP / 'ar/revise_meta.json')
    if not p_is_new or not rm or not rm.get('ok'):
        update_state(gate_r={'skipped': 'no P or no R'})
        return None
    cand = (EXP / 'ar/candidate_AR1.md').read_text()
    r_sha = C.sha_bytes(cand.encode())
    if r_sha == p_sha:
        update_state(gate_r={'skipped': 'R identical to P (same bytes)'})
        event('gate_r_skipped_same_as_P')
        return None
    s0_gate = load_json(EXP / 'evolve/s0_gate337/s0_hard.json')
    gate_items = {str(it['id']): it for it in _gate_items(s0_gate)}
    res = eval_skill(eng, 'CTRL', f'CTRL/gateR/{r_sha[:16]}', cand, gate_items, workers=workers)
    dump_json(EXP / 'ar/gate_r/scores.json', res)
    scores = {q: v['hard'] for q, v in res.items()}
    rescue = sum(s0_gate[q] == 0 and v == 1 for q, v in scores.items())
    regress = sum(s0_gate[q] == 1 and v == 0 for q, v in scores.items())
    uncertain = sum(s0_gate[q] == 1 and v is None for q, v in scores.items())
    net = rescue - regress - uncertain
    promoted = (net > p_net) or (net == p_net and len(cand) < len(p_text))
    row = {'n': len(gate_items), 'hard_pass': sum(1 for v in scores.values() if v == 1), 'rescues': rescue,
           'regressions': regress, 'uncertain': uncertain, 'net': net, 'p_net': p_net,
           'promoted': bool(promoted), 'candidate_len_chars': len(cand), 'p_len_chars': len(p_text),
           'r_sha256': r_sha, 'scores': scores}
    dump_json(EXP / 'ar/gate_r/gate_row.json', row)
    update_state(gate_r={k: row[k] for k in ('n', 'hard_pass', 'rescues', 'regressions', 'uncertain', 'net', 'promoted', 'p_net')})
    event('gate_r_done', net=net, p_net=p_net, promoted=bool(promoted), hard_pass=row['hard_pass'])
    return row


def _mini_items(dev):
    allit = all_items()
    return {q: allit[q] for q in dev}


def phase_mini(eng, workers=8):
    """P Mini559 (dev); R Mini559 if R is valid, != P and gate promoted."""
    rounds = load_json(EXP / 'evolve/rounds.json')
    p_text, p_sha, p_is_new, p_net, p_gate, src = final_parent(rounds)
    dev, _ = qids_sets()
    mdev = _mini_items(dev)
    out = {}
    if p_is_new:
        rec = load_json(EXP / 'ar/mini_p/scores.json')
        if rec is None:
            if p_text == s0_text():
                pass
            print('[mini] P mini559 ...', flush=True)
            rec = eval_skill(eng, 'CTRL', f'CTRL/miniP/{p_sha[:16]}', p_text, mdev, workers=workers)
            dump_json(EXP / 'ar/mini_p/scores.json', rec)
        out['P'] = summarize(rec)
        dump_json(EXP / 'ar/mini_p/summary.json', out['P'])
        update_state(mini_p=out['P'])
        event('mini_p_done', **out['P'])
    gr = load_json(EXP / 'ar/gate_r/gate_row.json')
    rm = load_json(EXP / 'ar/revise_meta.json')
    if p_is_new and gr and gr.get('promoted') and rm and rm.get('ok') and rm.get('candidate_sha256') != p_sha:
        cand = (EXP / 'ar/candidate_AR1.md').read_text()
        r_sha = C.sha_bytes(cand.encode())
        rec = load_json(EXP / 'ar/mini_r/scores.json')
        if rec is None:
            print('[mini] R mini559 ...', flush=True)
            rec = eval_skill(eng, 'CTRL', f'CTRL/miniR/{r_sha[:16]}', cand, mdev, workers=workers)
            dump_json(EXP / 'ar/mini_r/scores.json', rec)
        out['R'] = summarize(rec)
        dump_json(EXP / 'ar/mini_r/summary.json', out['R'])
        update_state(mini_r=out['R'])
        event('mini_r_done', **out['R'])
    return out


def decide_selection(rounds, gate_r, mini_p, mini_r, p_sha):
    """Locked selection rule (task book 3.3)."""
    s = s0_text(); s_sha = R.parse_skill(s).sha256
    p_text, p_sha2, p_is_new, p_net, _, _ = final_parent(rounds)
    if not p_is_new:
        return {'F': 'S', 'reason': 'both A0fix rounds not promoted -> F=S, no AR', 'p_is_new': False}
    rm = load_json(EXP / 'ar/revise_meta.json')
    if not rm or not rm.get('ok'):
        return {'F': 'P', 'reason': 'no valid R (revise failed or abstained) -> F=P', 'p_is_new': True}
    if rm.get('same_as_P') or rm.get('candidate_sha256') == p_sha2:
        return {'F': 'P', 'reason': 'R identical to P -> F=P (no re-evaluation of same skill)', 'p_is_new': True}
    if not gate_r or not gate_r.get('promoted'):
        return {'F': 'P', 'reason': 'R gate not promoted -> F=P (R kept as pre-planned revision control)', 'p_is_new': True}
    if mini_p is None or mini_r is None:
        return {'F': 'PENDING', 'reason': 'mini559 of P or R missing', 'p_is_new': True}
    if mini_r['hard_pass'] > mini_p['hard_pass']:
        return {'F': 'R', 'reason': f"R gate promoted AND Mini559 R {mini_r['hard_pass']} > P {mini_p['hard_pass']} -> F=R", 'p_is_new': True}
    return {'F': 'P', 'reason': f"R gate promoted but Mini559 R {mini_r['hard_pass']} <= P {mini_p['hard_pass']} -> F=P", 'p_is_new': True}


def phase_select(eng, workers=8):
    """Selection + freeze (FROZEN BEFORE any Test score is read)."""
    rounds = load_json(EXP / 'evolve/rounds.json')
    p_text, p_sha, p_is_new, p_net, p_gate, src = final_parent(rounds)
    gate_r = load_json(EXP / 'ar/gate_r/gate_row.json')
    mini_p = load_json(EXP / 'ar/mini_p/summary.json')
    mini_r = load_json(EXP / 'ar/mini_r/summary.json')
    dec = decide_selection(rounds, gate_r, mini_p, mini_r, p_sha)
    update_state(selection=dec)
    event('selection', **dec)
    if dec['F'] not in ('S', 'P', 'R'):
        raise RuntimeError(f'selection not final: {dec}')
    fz = EXP / 'freeze'; fz.mkdir(parents=True, exist_ok=True)
    s = s0_text(); k = C.K_SKILL.read_text()
    ident = {'S': {'text': s, 'sha256': C.sha_bytes(s.encode()), 'source': str(C.S_SKILL)},
             'K': {'text': k, 'sha256': C.sha_bytes(k.encode()), 'source': str(C.K_SKILL)}}
    if p_is_new:
        ident['P'] = {'text': p_text, 'sha256': p_sha, 'producing_round': src['producing_round'] if src else None}
    rm = load_json(EXP / 'ar/revise_meta.json')
    r_valid = bool(rm and rm.get('ok') and rm.get('candidate_sha256') and rm.get('candidate_sha256') != p_sha)
    if p_is_new and r_valid:
        r_text = (EXP / 'ar/candidate_AR1.md').read_text()
        ident['R'] = {'text': r_text, 'sha256': C.sha_bytes(r_text.encode())}
    F = dec['F']
    final = ident[F]['text']
    (fz / 'final_skill.md').write_text(final)
    (fz / 'S0.md').write_text(s)
    (fz / 'K_skillopt.md').write_text(k)
    if 'P' in ident:
        (fz / 'P_skill.md').write_text(ident['P']['text'])
    if 'R' in ident:
        (fz / 'R_skill.md').write_text(ident['R']['text'])
    # arms for formal eval: unique skills among F, K, S, P, R → each evaluated once
    arms = {}
    for name in ['S', 'K', 'P', 'R']:
        if name in ident:
            arms[name] = {'sha256': ident[name]['sha256'], 'chars': len(ident[name]['text'])}
    rec = {'frozen_at': now(), 'F': F, 'decision': dec, 'arms': arms,
           'identities': {k2: {'sha256': v['sha256'], 'chars': len(v['text'])} for k2, v in ident.items()},
           'identity_files': {'S': str(C.S_SKILL), 'K': str(C.K_SKILL)},
           'files': {k2: str(fz / f) for k2, f in [('S', 'S0.md'), ('K', 'K_skillopt.md'), ('P', 'P_skill.md'), ('R', 'R_skill.md')] if (fz / f).exists()},
           'p_is_new': p_is_new, 'p_gate_net': p_net, 'gate_r': (None if gate_r is None else {k2: gate_r[k2] for k2 in ('n', 'hard_pass', 'rescues', 'regressions', 'uncertain', 'net', 'p_net', 'promoted')}),
           'mini_p': mini_p, 'mini_r': mini_r,
           'selection_rule': {'gate': 'net > P.net or (net == P.net and len(R) < len(P))', 'mini': 'R gate promoted AND Mini559_R > Mini559_P -> F=R; else F=P'},
           'formal_eval': {'arms': 'unique skills among S, K, P (if exists), R (if valid & != P); F is an alias', 'n_items': 2765,
                           'shuffle_seed': 42, 'interleave': 'round-robin across arms per item'},
           'known_13': C.KNOWN_13, 'test_items_sha256': C.sha256_file(C.TEST_ITEMS),
           'solver_contract_sha256': {'system_template': C.sha_bytes(C.SOLVER_SYSTEM_TEMPLATE.encode()),
                                      'user_template': C.sha_bytes(C.SOLVER_USER_TEMPLATE.encode())},
           'judge': {'stdin': 'stage5_os_sandbox.evaluate_isolated (frozen)',
                     'non_stdin': 'harness_v2.eval_program (frozen copy code/harness_v2.py, sha256 ' + C.sha256_file(C.CODE / 'harness_v2.py') + ')'},
           'code_hashes': {p.name: C.sha256_file(p) for p in sorted((EXP / 'code').glob('*.py'))},
           'budget': {'max_logical_calls': 16918, 'max_outbound_requests': 18000, 'max_tokens': 150_000_000, 'wall_hours_48_from_first_real_request': True}}
    (fz / 'FREEZE.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    update_state(frozen={'F': F, 'at': rec['frozen_at'], 'arms': arms})
    event('freeze', F=F, arms=arms)
    return rec


def phase_eval(eng, workers=8, limit=None):
    """C0 formal evaluation on Test2765 for every frozen unique arm (shuffled seed 42, interleaved)."""
    fz = load_json(EXP / 'freeze/FREEZE.json')
    if not fz:
        raise RuntimeError('freeze first')
    allit = all_items()
    qids = list(allit)
    rng = random.Random(42)
    rng.shuffle(qids)
    if limit:
        qids = qids[:limit]
    arms = {}
    for name, meta in fz['arms'].items():
        f = {'S': 'S0.md', 'K': 'K_skillopt.md', 'P': 'P_skill.md', 'R': 'R_skill.md'}[name]
        arms[name] = (EXP / 'freeze' / f).read_text()
    # interleaved order: per item, all arms; ledger stage FORM, key FORM/<arm_sha8>/<qid>
    led = eng.ledger('FORM')
    tasks = [(a, q) for q in qids for a in arms]
    out = {a: {} for a in arms}
    done = [0]

    def one(a, q):
        it = allit[q]
        pl = E.solve_payload(arms[a], it, 'solve')
        sha = fz['arms'][a]['sha256'][:12]
        key = f'FORM/{sha}/{q}'
        r = eng.call('FORM', key, pl)
        if r.get('infra'):
            return a, q, {'hard': None, 'soft': 0.0, 'pass_rate': 0.0, 'reason': 'infra', 'infra': True, 'agent_ok': False, 'route': C.item_shape(it)}
        j = C.judge_c0(it, r.get('content') or '')
        j['finish_reason'] = r.get('finish_reason')
        return a, q, j

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, a, q): (a, q) for a, q in tasks}
        for fut in as_completed(futs):
            a, q, res = fut.result()
            out[a][q] = res; done[0] += 1
            if done[0] % 200 == 0 or done[0] == len(tasks):
                summ = {a2: sum(1 for v in out[a2].values() if v.get('hard') == 1) for a2 in arms}
                print(f'[FORM] {done[0]}/{len(tasks)} {summ} elapsed={time.time()-t0:.0f}s', flush=True)
    for a in arms:
        dump_json(EXP / f'eval/scores_{a}.json', out[a])
        s = summarize(out[a])
        update_state(**{f'eval_{a}': s})
        event('eval_arm_done', arm=a, **s)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['fixtures', 'smoke', 's0', 'evolve', 'evidence', 'ar', 'gate_r', 'mini', 'select', 'eval'])
    ap.add_argument('--workers', type=int, default=int(os.environ.get('FC_WORKERS', '8')))
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    eng = E.Engine()
    if a.phase == 'fixtures':
        import fc_fixtures as FX
        sys.exit(FX.main())
    elif a.phase == 's0':
        phase_s0(eng, workers=a.workers)
    elif a.phase == 'evolve':
        phase_evolve(eng, workers=a.workers)
    elif a.phase == 'evidence':
        phase_evidence(eng, workers=a.workers)
    elif a.phase == 'ar':
        phase_ar(eng, workers=a.workers)
    elif a.phase == 'gate_r':
        phase_gate_r(eng, workers=a.workers)
    elif a.phase == 'mini':
        phase_mini(eng, workers=a.workers)
    elif a.phase == 'select':
        phase_select(eng, workers=a.workers)
    elif a.phase == 'eval':
        phase_eval(eng, workers=a.workers, limit=a.limit or None)
    elif a.phase == 'smoke':
        import fc_smoke as SM
        SM.main()

#!/usr/bin/env python3
"""Flash APPS-Plus C0 engine: logical calls (ledger + transport), A0fix two-round evolution,
C0 judge hooks, gate/mini/dev evaluation and the state machine helpers.

All model calls go through one FlashTransport (fc_flash) and are journaled by logical key in one
SQLite ledger per stage.  Stage keys:
  S0   : S0/<phase>/<role>/<qid>
  EVO  : EVO/<rnd>/<role>/<qid>/<slot>          (A0fix two rounds)
  SUP  : SUP/<role>/<qid>/<slot>                (supplementary Train-only collection for AR evidence)
  AR   : AR/<role>/<qid>                        (diagnose / revise; qid='-')
  CTRL : CTRL/<role>/<qid>                      (gate / mini evaluations)
  FORM : FORM/<arm>/<qid>                       (formal Test2765 evaluation)
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import os as _os
exp_root = Path(_os.environ.get('FC_EXP', '/data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fc_contract as C  # noqa: E402
import fc_flash as F  # noqa: E402
from fc_ledger import Ledger  # noqa: E402

import stage5_run as R  # noqa: E402
import stage5_prod_v2 as V2  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402


# --------------------------------------------------------------------------- payload builders
def flash_body(messages, temperature, max_tokens):
    return {'model': C.FLASH_WIRE_MODEL, 'temperature': temperature, 'max_tokens': max_tokens,
            'stream': True, 'reasoning_effort': 'none', 'messages': messages}


def solve_payload(skill_text, item, role, key_extra=None):
    system = C.solver_system(skill_text)
    user = C.solver_user(item)
    body = flash_body([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], C.SOLVER_T, C.SOLVER_MAX_TOKENS)
    p = {'route': C.FLASH_ROUTE, 'role': role, 'qid': str(item['id']), 'round': 1, 'slot': None,
         'parent_sha256': C.sha_bytes(skill_text.encode()) if skill_text else '-',
         'prompt_skill_sha256': C.sha_bytes(system.encode()), 'attempt': 1, 'body': body}
    return p


def edit_payload(system, user, role, rnd, qid, parent_sha, slot, temperature, max_tokens):
    body = flash_body([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], temperature, max_tokens)
    return {'route': C.FLASH_ROUTE, 'role': role, 'qid': qid, 'round': rnd, 'slot': slot,
            'parent_sha256': parent_sha, 'prompt_skill_sha256': C.sha_bytes(system.encode()),
            'attempt': 1, 'body': body}


# --------------------------------------------------------------------------- single shared transport (process)
class Engine:
    """One transport + quota + per-stage ledger. Thread-safe."""

    def __init__(self, quota=None, rpm=None, timeout=None):
        self.quota = quota or C.Quota()
        self.transport = F.FlashTransport(self.quota, rpm=rpm or C.RPM, timeout=timeout or C.TIMEOUT_S)
        self.ledgers = {}
        self.lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.consecutive_errors = 0
        self.error_events = []          # timestamps of recent infra failures
        self.paused = False
        self.workers_now = int(__import__('os').environ.get('FC_WORKERS', '8'))

    def ledger(self, name):
        with self.lock:
            if name not in self.ledgers:
                self.ledgers[name] = Ledger(exp_root / 'state' / f'ledger_{name}.sqlite')
            return self.ledgers[name]

    def _note_ok(self):
        with self.stats_lock:
            self.consecutive_errors = 0

    def _note_err(self):
        with self.stats_lock:
            self.consecutive_errors += 1
            self.error_events.append(time.time())
            self.error_events = [t for t in self.error_events if time.time() - t < 3600]
        self._adapt()

    def _adapt(self):
        """Dynamic concurrency: errors in the last 10 events -> halve the rate (min 1 rpm); no errors for a
        while -> recover gradually towards FC_RPM. Ceiling from env FC_RPM (default 24 rpm incl. workers=8)."""
        import time as _t
        with self.stats_lock:
            now_ = _t.time()
            self.error_events = [t for t in self.error_events if now_ - t < 600]
            n = len(self.error_events)
            last_err = self.error_events[-1] if self.error_events else 0
        rpm = self.transport.rate.rate * 60.0
        if n >= 3:
            new = max(1.0, rpm * 0.5)
        elif (now_ - last_err) > 120 and rpm < C.RPM:
            new = min(C.RPM, rpm * 1.25)
        else:
            new = rpm
        if abs(new - rpm) > 0.01:
            self.transport.rate.set_rate(new)

    def call(self, stage, key, payload, max_attempts=3):
        """Logical call via stage ledger (idempotent). Returns receipt dict (may be infra)."""
        led = self.ledger(stage)

        def _send(pl, k):
            rec = self.transport.call(k, pl, max_attempts=max_attempts)
            if rec.get('infra'):
                self._note_err()
            else:
                self._note_ok()
            return rec
        return led.call(key, payload, _send)


# --------------------------------------------------------------------------- A0fix prompts (copied from stage5_a2_run, unchanged)
A0FIX_DISTILL_TEMPLATE = None  # filled below from the frozen module to guarantee identity


def _load_a0fix_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location('s5_a2_ref', str(C.CODE / 'stage5_a2_run.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A2 = _load_a0fix_module()


def legacy_env(llm):
    return R.legacy_functions(R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes(), llm)


# --------------------------------------------------------------------------- skill identity
class Skill:
    def __init__(self, text):
        self.text = text
        self.sk = R.parse_skill(text)

    @property
    def sha(self):
        return self.sk.sha256

    def render(self):
        return self.sk.render()


# --------------------------------------------------------------------------- A0fix round engine (frozen logic, Flash transport)
def _text_of(r):
    return r.get('content') if isinstance(r.get('content'), str) else ''


def run_a0fix(eng: Engine, round_qids: dict, gate_items: list, train_items: dict, s0_text: str,
              out_dir: Path, workers: int = 8, max_rounds: int = 2):
    """Two-round A0fix evolution with Flash, C0 judge.

    round_qids: {round_no: [qid,...]}
    gate_items: list of {'id','question','s0_hard','test_code', ...}
    train_items: {qid: item}  (only Train785 items)
    Ledger stage 'EVO', keys EVO/<rnd>/<role>/<qid>/<slot>.
    Returns rounds list (same schema as stage5_a2_run) and writes rounds.json.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    led = eng.ledger('EVO')
    gate = {str(g['id']): g for g in gate_items}
    parent = Skill(s0_text)
    best = 0
    pool = ''
    rounds = []
    _T = [None]
    _legacy_llm_box = [None]

    # legacy llm adapter used by legacy make_rewriter_user / compose (no network by itself)
    def _llm_marker(*a, **k):  # not used in a0fix mode
        raise RuntimeError('legacy llm not used in a0fix mode')
    env = legacy_env(_llm_marker)

    def one_solve(rnd, role, qid, item, text, parent_sha, slot=None):
        pl = solve_payload(text, item, role)
        key = f'EVO/{rnd}/{role}/{qid}/{"-" if slot is None else slot}'
        r = eng.call('EVO', key, pl)
        if r.get('infra'):
            return {'hard': None, 'soft': 0.0, 'reason': 'infra', 'infra': True, 'code': '', 'raw': r}
        j = C.judge_c0(item, r.get('content') or '')
        return {'hard': j['hard'], 'soft': j['soft'], 'reason': j['reason'], 'infra': False,
                'code': r.get('content') or '', 'raw': r}

    def rewrite_call(rnd, qid, parent_sha, system, user, slot):
        pl = edit_payload(system, user, 'rewrite', rnd, qid, parent_sha, slot, C.REWRITE_T[slot], C.REWRITE_CAP)
        key = f'EVO/{rnd}/rewrite/{qid}/{slot}'
        return eng.call('EVO', key, pl)

    def edit_call(role, rnd, qid, parent_sha, system, user, temperature, max_tokens):
        pl = edit_payload(system, user, role, rnd, qid, parent_sha, None, temperature, max_tokens)
        key = f'EVO/{rnd}/{role}/{qid}/-'
        r = eng.call('EVO', key, pl)
        # truncation retry once with doubled cap (A0fix: call_with_retry), new key suffix #c2
        cap = max_tokens
        if (not r.get('infra')) and r.get('finish_reason') == 'length' and cap < 8192:
            pl2 = edit_payload(system, user, role, rnd, qid, parent_sha, None, temperature, min(cap * 2, 8192))
            r = eng.call('EVO', key + '#c2', pl2)
        return r

    for rnd in range(1, max_rounds + 1):
        qids = round_qids[rnd]
        stored = led.kv_get(f'round_{rnd}')
        if stored:
            row = stored
        else:
            def process(qid):
                it = train_items[qid]
                pr = parent.render()
                p = one_solve(rnd, 'parent', qid, it, pr, parent.sha)
                variants = []
                for slot in range(4):
                    hint = f'Produce variation #{slot+1}: take a slightly different angle on the failure modes.'
                    ptxt = pool_to_prompt_text(pool) if pool else ''
                    user = env['make_rewriter_user'](pr, it['question'], 'stdin/stdout', ptxt, hint)
                    rr = rewrite_call(rnd, qid, parent.sha, env['REWRITER_SYSTEM'], user, slot)
                    if rr.get('infra') or not isinstance(rr.get('content'), str):
                        c = pr
                    else:
                        c = env['clean_skill_text'](rr['content'], pr)
                    v = one_solve(rnd, 'train', qid, it, c, parent.sha, slot)
                    variants.append({'slot': slot, 'skill': c, 'hard': v['hard'], 'pass': v['soft'],
                                     'delta': v['soft'] - 0.0, 'real': c.strip() != pr.strip(),
                                     'reason': v['reason'], 'code': v.get('code', '')})
                # distill (a0fix mode)
                pfull = {'hard': p['hard'], 'soft': p['soft'], 'reason': p['reason'], 'code': p.get('code', ''), 'sha': parent.sha}
                ops, dmeta = distill_call(eng, rnd, qid, it['question'], pfull, variants, parent.sha)
                for o in ops:
                    o['qid'] = qid
                rescues = [v['slot'] for v in variants if v['hard'] == 1 and v['real']]
                obs = {'qid': qid, 'parent_hard': p['hard'], 'parent_soft': p['soft'],
                       'candidate_rescues': rescues, 'n_candidates_real': sum(v['real'] for v in variants),
                       'n_ops': len(ops)}
                return {'qid': qid, 'ops': ops, 'meta': dmeta, 'obs': obs,
                        'variants': [{'slot': v['slot'], 'hard': v['hard'], 'pass': v['pass'], 'delta': v['delta']} for v in variants],
                        'parent_hard': p['hard'], 'parent_soft': p['soft'],
                        'codes': {str(v['slot']): v.get('code', '') for v in variants}, 'parent_code': p.get('code', ''),
                        'variant_skills': {str(v['slot']): v['skill'] for v in variants}}
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(process, q): q for q in qids}
                res_by_q = {}
                for fut in as_completed(futs):
                    q = futs[fut]
                    res_by_q[q] = fut.result()
                    print(f'[EVO] r{rnd} {q} parent={res_by_q[q]["parent_hard"]} rescues={res_by_q[q]["obs"]["candidate_rescues"]} ops={res_by_q[q]["obs"]["n_ops"]}', flush=True)
            all_ops, item_obs = [], []
            for q in qids:
                res = res_by_q[q]
                all_ops.extend(res['ops'])
                item_obs.append(res['obs'])
                led.artifact(f'{rnd}/distill/{q}', {'ops': res['ops'], 'meta': res['meta'], 'parent_hard': res['parent_hard'],
                                                    'parent_soft': res['parent_soft'], 'variants': res['variants']})
                led.artifact(f'{rnd}/programs/{q}', {'parent_code': res['parent_code'], 'codes': res['codes'],
                                                     'variant_skills': res['variant_skills']})
            # merge (a0fix mode)
            blocks = [o['legacy_text'] for o in all_ops if 'legacy_text' in o]
            import importlib.util as _iu
            spec = _iu.spec_from_file_location('templates_mod', str(R.TEMPLATES))
            tm = _iu.module_from_spec(spec); spec.loader.exec_module(tm)
            prompt = tm.CROSS_PROBLEM_MERGE_TEMPLATE.format(num_problems=len(blocks),
                                                            candidate_experiences='\n\n---\n\n'.join(blocks),
                                                            current_pool=pool, max_experiences=24)
            mr = edit_call('merge', rnd, '-', parent.sha, 'You are managing a pool of prompt engineering best practices for code generation.',
                           prompt, C.EDIT_T, C.EDIT_CAPS['merge'])
            if mr.get('infra') or not isinstance(mr.get('content'), str):
                body = pool
            else:
                txt = mr['content']
                mm = re.search(r'<Experiences>(.*?)</Experiences>', txt, re.S)
                body = mm.group(1).strip() if mm else txt.strip()
            pool_ops = [{'legacy_text': body}]
            pool_json = json.dumps(pool_ops, ensure_ascii=False)
            led.artifact(f'{rnd}/merge', {'meta': {'mode': 'a0fix', 'len': len(body), 'finish': mr.get('finish_reason')}, 'pool_ops': pool_ops})
            # compose (legacy-v2 via legacy compose_global_skill)
            pool_text = ''.join(o.get('legacy_text', '') for o in pool_ops)
            compose_user = None
            # legacy compose_global_skill builds its own prompt and calls llm(system, user, ...)
            calls = {}
            def _llm(system, user, *, max_tokens=None, temperature=None, stage=None, **kw):
                r = edit_call('compose', rnd, '-', parent.sha, system, user, C.EDIT_T, C.EDIT_CAPS['compose'])
                calls['raw'] = r
                return _text_of(r)
            env2 = legacy_env(_llm)
            txt = env2['compose_global_skill'](parent.render(), pool_text, v2=False)
            if not (isinstance(txt, str) and txt.strip()):
                txt = parent.render()
            candidate = Skill(txt)
            # gate
            scores = {}
            gitems = list(gate.values())
            if candidate.sha != parent.sha:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = {ex.submit(gate_solve, eng, rnd, 'EVO', candidate, it, 'gate'): str(it['id']) for it in gitems}
                    for fut in as_completed(futs):
                        scores[futs[fut]] = fut.result()
            rescue = sum(gate[q]['s0_hard'] == 0 and v == 1 for q, v in scores.items())
            regress = sum(gate[q]['s0_hard'] == 1 and v == 0 for q, v in scores.items())
            uncertain = sum(gate[q]['s0_hard'] == 1 and v is None for q, v in scores.items())
            net = rescue - regress - uncertain
            accepted = bool(scores) and (net > best or (net == best and len(candidate.render()) < len(parent.render())))
            committed = candidate if accepted else parent
            row = {'round': rnd, 'parent_sha256': parent.sha, 'candidate_sha256': candidate.sha,
                   'committed_sha256': committed.sha, 'skill': committed.render(),
                   'candidate_skill': candidate.text, 'accepted': accepted,
                   'pool': pool_json, 'pool_ops': pool_ops, 'best': net if accepted else best,
                   'gate': scores, 'true_regressions': regress, 'rescues': rescue,
                   'candidate_infra': sum(v is None for v in scores.values()),
                   'items': item_obs, 'net': net if scores else None, 'gate_executed': bool(scores),
                   'merge_meta': {'mode': 'a0fix', 'len': len(body), 'finish': mr.get('finish_reason')},
                   'compose_meta': {'mode': 'legacy-v2', 'len': len(txt)}}
            led.kv_set(f'round_{rnd}', row)
            stored = row
            (out_dir / f'round_{rnd}_candidate.md').write_text(candidate.text)
            (out_dir / f'round_{rnd}_committed.md').write_text(committed.render())
        # advance state
        parent = Skill(stored['committed_sha256'] if False else stored['skill'])
        if parent.sha != stored['committed_sha256']:
            raise RuntimeError('committed sha mismatch')
        pool = stored['pool']
        pool_ops = stored['pool_ops'] if 'pool_ops' in stored else json.loads(pool)
        best = stored['best']
        rounds.append(stored)
        (out_dir / 'rounds.json').write_text(json.dumps(rounds, indent=1, ensure_ascii=False))
        print(f"[EVO] round {rnd} accepted={stored['accepted']} net={stored['net']} best={best} "
              f"committed={parent.sha[:12]} len={len(parent.render())}", flush=True)
    return rounds


def gate_solve(eng, rnd, stage, skill_text, item, role):
    """Gate/mini solve under C0 judge using stage 'EVO' (rnd-scoped) or CTRL."""
    pl = solve_payload(skill_text if isinstance(skill_text, str) else skill_text.render(), item, role)
    if stage == 'EVO':
        key = f'EVO/{rnd}/{role}/{item["id"]}/-'
    else:
        key = f'CTRL/{role}/{item["id"]}'
    r = eng.call(stage, key, pl)
    if r.get('infra'):
        return None
    return C.judge_c0(item, r.get('content') or '')['hard']


def distill_call(eng, rnd, qid, question, parent, variants, parent_sha):
    """A0fix distill (identical template/logic to stage5_a2_run._distill a0fix branch)."""
    # reuse the frozen _a0fix_distill_user text builder
    ranked = sorted(variants, key=lambda v: v['delta'], reverse=True)
    parts = []
    for i, v in enumerate(ranked):
        parts.append(f"### Variant {i+1} slot={v['slot']} hard={v['hard']} pass={v['pass']:.2f} "
                     f"delta={v['delta']:+.2f}\nreason: {str(v.get('reason', ''))[:200]}\n"
                     f"<skill>\n{v['skill'][:900]}\n</skill>")
    variant_summaries = '\n\n'.join(parts)
    parent_summary = (f"hard={parent.get('hard')} pass={parent.get('soft')}\nreason: {str(parent.get('reason', ''))[:400]}\n"
                      f"<code>\n{str(parent.get('code', ''))[:1500]}\n</code>")
    user = A2._a0fix_distill_user(question, parent, variants, num_exp=3)
    pl = edit_payload('You are an expert in prompt engineering for code generation.', user, 'distill', rnd, qid, parent_sha,
                      None, C.EDIT_T, C.EDIT_CAPS['distill'])
    key = f'EVO/{rnd}/distill/{qid}/-'
    r = eng.call('EVO', key, pl)
    if (not r.get('infra')) and r.get('finish_reason') == 'length' and C.EDIT_CAPS['distill'] < 8192:
        pl2 = edit_payload('You are an expert in prompt engineering for code generation.', user, 'distill', rnd, qid, parent_sha,
                           None, C.EDIT_T, min(C.EDIT_CAPS['distill'] * 2, 8192))
        r = eng.call('EVO', key + '#c2', pl2)
    if r.get('infra') or not isinstance(r.get('content'), str):
        return [], {'error': 'infra'}
    txt = r['content']
    mm = re.search(r'<Experiences>(.*?)</Experiences>', txt, re.S)
    body = mm.group(1).strip() if mm else txt.strip()
    return [{'legacy_text': body}], {'mode': 'a0fix', 'finish': r.get('finish_reason'), 'raw_len': len(txt)}


def pool_to_prompt_text(pool_text):
    return A2.pool_to_prompt_text(pool_text)

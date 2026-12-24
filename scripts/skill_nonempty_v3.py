#!/usr/bin/env python3
"""Train-only recovery of native SkillOpt. Never writes to the v2 archives."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import threading

import resume_skill_nonempty_night as Resume
import skill_nonempty_flash as Flash
from skill_adaptive_slots import Slots

Q = Resume.Q
R, S = Q.R, Q.S
ROOT = Q.ROOT / 'outputs/skill_nonempty_recovery_v3_20261223'
ARCHIVES = {'glm': Resume.ROOT, 'flash': Flash.ROOT}
# Registry metadata, not a claim about the active serving limits. Charge one
# token per canonical byte plus framing and completion as a pessimistic proxy.
CONTEXT = {'glm': 202752, 'flash': 128000}
ROLE_CAPS = Q.Q.CAPS.copy()
MAX_CALLS, MAX_RESERVE, FRAMING = 224, 12_000_000, 1000


def archived(path):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        return {k: (req, json.loads(res or '{}'), status) for k, req, res, status in
                db.execute('select id,request,response,status from calls')}


def build(model, role, messages):
    if role not in ROLE_CAPS or any(set(m) != {'role', 'content'} or
            m['role'] not in ('system', 'user', 'assistant') or not isinstance(m['content'], str) for m in messages):
        raise R.StopRun('invalid editor/solver message schema')
    if model == 'flash':
        return Flash.build(role, messages)
    return {'role': role, 'route': Q.Q.ROUTE, 'body': {'model': Q.Q.MODEL,
            'temperature': 0.0, 'max_tokens': ROLE_CAPS[role], 'stream': True,
            'chat_template_kwargs': {'enable_thinking': False}, 'messages': messages}}


def request_size(req):
    encoded = len(R.canonical(req).encode())
    return {'encoded_bytes': encoded, 'http_body_bytes': len(json.dumps(req['body'], ensure_ascii=False).encode()),
            'output_cap': req['body']['max_tokens'], 'reserve_proxy': encoded + FRAMING + req['body']['max_tokens']}


class OfflineBoundary(BaseException):
    """Stop the real trainer at the first unseen request, even if it catches Exception."""
    def __init__(self, key, req):
        self.key, self.req = key, req


class Ledger(Q.Ledger):
    def __init__(self, folder, model, gate, *, source=None, reuse=False, transport=None,
                 max_calls=MAX_CALLS, max_reserve=MAX_RESERVE):
        Q.Q.Ledger.__init__(self, folder, transport, budget=max_calls, reserve=max_reserve)
        self.model, self.gate, self.folder = model, gate, folder
        self.previous = archived(source) if source else {}
        self.reuse = reuse
        self.used = set()
        with self.open() as j:
            if j.db.execute("select 1 from calls where status='reserved'").fetchone():
                raise R.StopRun('Ambiguous old reservation in v3; not resent')
            j.db.execute('create table if not exists provenance (id text primary key, source text not null)')

    def call(self, key, role, messages):
        req = build(self.model, role, messages)
        encoded = R.canonical(req)
        size = request_size(req)
        with self.gate:
            with self.lock, self.open() as j:
                if self.fatal.is_set():
                    raise R.StopRun('previous untrusted receipt or local budget rejection')
                old = j.db.execute('select request,response,status from calls where id=?', (key,)).fetchone()
                if old:
                    if old[0] != encoded or old[2] != 'receipt':
                        raise R.StopRun(f'v3 binding or receipt drift at {key}')
                    rr = json.loads(old[1])
                    if rr.get('infra'):
                        raise R.StopRun(f'v3 infrastructure receipt at {key}; not resent')
                    return rr
                cached = self.previous.get(key)
                missing = not cached
                if cached:
                    if cached[0] != encoded or cached[2] != 'receipt' or cached[1].get('infra'):
                        if self.reuse:
                            raise R.StopRun(f'old binding/receipt drift at {key}')
                        raise OfflineBoundary(key, req)
                    self.used.add(key)
                    if not self.reuse and self.transport is not None:
                        cached = None
                if self.transport is None and missing:
                    raise OfflineBoundary(key, req)
                n = size['reserve_proxy']
                if (n > CONTEXT[self.model] or j.spent >= self.cfg['max_attempts'] or
                        n + j.db.execute('select coalesce(sum(reserved_tokens),0) from calls').fetchone()[0] > self.cfg['max_reserved_tokens']):
                    self.fatal.set()
                    S.freeze(self.folder/'local_rejection.json', {'key': key, 'role': role, **size})
                    raise R.StopRun(f'v3 context proxy or arm budget rejected {key}')
                with j.db:
                    j.db.execute('insert into calls values (?,?,null,?,?)', (key, encoded, 'reserved', n))
                    j.db.execute('insert into provenance values (?,?)', (key, 'archive' if cached else 'live'))
            if cached:
                rr = cached[1]
            else:
                rr = self.transport(key, req)
                Q.Q.H.H.validate_response(req, rr)
            if rr.get('infra'):
                self.fatal.set()
            with self.lock, self.open() as j:
                j.db.execute("update calls set response=?,status='receipt' where id=?", (R.canonical(rr), key))
            return rr


def run_native(E, group, folder, ledger):
    roll = Q.N.ContractRollouts(E, ledger.solver)
    batches = [group[f'train{i}'] for i in range(1, 5)]
    text, hist = Q.A.native(folder, batches, group['selection'], Q.INITIAL, roll, ledger)
    if len(hist) != len(batches) or hist[0]['parent'] != Q.checked_initial():
        raise R.StopRun('native did not complete four nonempty rounds')
    return {'text': text, 'rounds': hist, 'budget': ledger.stats()}


def live_transport(model, gate):
    if model == 'flash':
        return gate.wrap(Flash.make_transport(Flash.provider()))
    raw = Q.Q.make_transport()
    def observe(key, req):
        try:
            rr = raw(key, req)
            Q.Q.H.H.validate_response(req, rr)
            if rr.get('reasoning_content') or (rr.get('usage') or {}).get('reasoning_tokens', 0):
                return {'infra': 'response_identity', 'detail': 'unexpected GLM reasoning in OFF mode'}
            return rr
        except Q.Q.H.L.LiveHttpError as exc:
            return {'infra': f'HTTP {exc.status}'}
        except (Q.Q.H.L.LiveTransportError, OSError, TimeoutError):
            return {'infra': 'transport'}
        except R.StopRun:
            return {'infra': 'response_identity'}
    return gate.wrap(observe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=ARCHIVES, default='glm')
    p.add_argument('--group', choices=('G1', 'G2'), default='G2')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    model, g = args.model, args.group
    folder = ROOT / model / g / ('native' if args.execute else 'offline')
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    with R.locked(folder / 'lock'):
        E, groups, _ = Resume.bind_protocol()
        selected = groups[int(g[-1])-1]
        source = ARCHIVES[model] / g / 'A' / 'requests.sqlite'
        group_manifest = {'version': 3, 'model': model, 'group': g, 'session': 'live' if args.execute else 'offline',
                          'train_protocol_sha256': Resume.MANIFEST, 'S0': Q.HASH,
                          'source_receipts_sha256': R.hashed(R.canonical(archived(source)).encode()),
                          'source': str(source), 'context_registry_metadata': CONTEXT[model],
                          'role_caps': ROLE_CAPS, 'call_cap': MAX_CALLS, 'reserve_cap_proxy': MAX_RESERVE,
                          'framing_proxy': FRAMING, 'workers': 8, 'thinking': False,
                          'code_sha256': Q.pin(Path(__file__))}
        S.freeze(folder / 'manifest.json', group_manifest)
        out = folder / ('finished.json' if args.execute else 'replay.json')
        if out.exists():
            print(out, flush=True)
            return
        if args.execute and not (folder.parent / 'offline/replay.json').is_file():
            raise R.StopRun('complete offline archive replay first')
        gate = Slots(8)
        sent = live_transport(model, gate) if args.execute else None
        ledger = Ledger(folder, model, gate, source=source, reuse=True, transport=sent)
        try:
            with Flash.flash_paths() if model == 'flash' else __import__('contextlib').nullcontext():
                final = run_native(E, selected, folder, ledger)
        except OfflineBoundary as edge:
            if args.execute:
                raise
            if ledger.used != set(ledger.previous):
                raise R.StopRun(f'replay stopped before matching all archived requests at {edge.key}')
            size = request_size(edge.req)
            if not (edge.req['role'] == 'editor' and size['encoded_bytes'] > Q.MAX_BYTES['editor']
                    and size['reserve_proxy'] <= CONTEXT[model]):
                raise R.StopRun(f'first missing slot is not the expected oversize editor: {edge.key}, {size}')
            # Preserve the complete evidence in the new local, private run directory.
            S.freeze(folder / 'blocked_request.json', edge.req)
            final = {'key': edge.key, **size, 'archive_matches': len(ledger.used),
                     'old_local_limit_bytes': Q.MAX_BYTES['editor'], 'budget_before_slot': ledger.stats(),
                     'fits_v3_arm_reserve': ledger.stats()['reserved_tokens'] + size['reserve_proxy'] <= MAX_RESERVE}
            if not final['fits_v3_arm_reserve']:
                raise R.StopRun('oversize request does not fit v3 arm reserve')
        S.freeze(out, final)
        print(out, flush=True)


if __name__ == '__main__':
    main()

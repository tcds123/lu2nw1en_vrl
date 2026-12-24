"""Stage 5 APPS-Plus production profile (offline / fake-transport only; 0 API).

Wraps the frozen contracts in stage5_run (journal, attempts/reserved-token cap,
fake transport port, crash hooks) with the APPS-Plus specific bindings that the
fixture runner left open:

* explicit Train / historical-Val / S0 intake pinned to the 2026-12-16 manifest
  hashes; Test paths are never constructed and are blocked at the file-open layer;
* a single wall-clock stamp per committed round and a SHA-256 parent hash chain
  (round 2 synthesises strictly from round 1's committed snapshot);
* production A1 prompt templates; all role wire parameters come from ROLE.
* no live network transport exists in this file.

Pay is NO-GO. Anything not `offline-fixture` is rejected by stage5_run.
"""
from __future__ import annotations

import builtins
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import re
import sqlite3
from datetime import datetime, timezone

import stage5_run as R
from stage5_knowledge_mock import Decision, Evidence, apply_patches, check_decisions, digest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_FILE = ROOT / 'docs/stage5_appsplus_manifest_20261216.json'

A1_DISTILL_SYSTEM = (
    'You are an APPS-Plus experience extractor. Given one Train task, its parent-failure evidence and four '
    'sanitised candidate rollouts, return ONLY a JSON list (at most 3) of {slot, trigger, scope, recipe}. '
    'Each record must reference an allowed rescue slot; return [] when no new knowledge is supported. '
    'trigger = the concrete failure pattern; scope = where it applies; recipe = the minimal fix.')
A1_MERGE_SYSTEM = (
    'You are an APPS-Plus knowledge curator. Return one decision per evidence occurrence as a JSON list of '
    '{evidence_id, disposition, reason, knowledge_id?, representative_id?}. disposition is one of retained, '
    'deduplicated, conflict, rejected, dropped, unknown. Deduplicate only equivalent trigger, scope and '
    'behaviour; when uncertain mark unknown and never merge two non-equivalent records.')
A1_COMPOSE_SYSTEM = (
    'You are an APPS-Plus skill curator. Return JSON {parent_sha256, operations}. Each operation is '
    '{action, sources, before_hashes, outputs, evidence_ids, reason, after_id} with action in add/modify/'
    'delete/merge. Only cite retained evidence. Outputs must be one rendered "## Title\\n..." section ending '
    'with newline and at most 1600 bytes. Return empty operations when no safe anchored edit exists. Do NOT '
    'return the full skill.')


class TestAccessBlocked(PermissionError):
    """Raised by access_guard when code under it opens a Test-like path."""


def test_like(name):
    """True when a path points at the formal APPS-Plus test split or test caches."""
    parts = [x.lower() for x in Path(str(name)).parts]
    base = Path(str(name)).name.lower()
    return 'test' in parts or 'tests' in parts or base.startswith('test_code')


SOLVER_SYSTEM_TEMPLATE = (
    "You are an expert competitive programmer solving stdin/stdout problems in Python.\n\n"
    "{skill_section}## Task Format\n"
    "You will receive a competitive-programming problem statement. Your program must read from "
    "standard input and write the answer to standard output.\n"
)


SOLVER_USER_TEMPLATE = (
    "## Problem\n{question}\n\n"
    "## Instruction\n"
    "Write a complete, self-contained Python program that reads from stdin "
    "and writes to stdout. Solve the problem for arbitrary inputs that satisfy "
    "the constraints. Do NOT read from any file. Output the solution "
    "inside a single ```python ... ``` code block."
)


@contextmanager
def access_guard(allowed_paths, *, block_network=True):
    """Python-layer file/network guard for real-entry rehearsal.

    Every attempted open is logged; anything not on the explicit allowlist is
    refused, and Test-like paths raise TestAccessBlocked specifically. Sockets
    are disabled so a fake transport cannot escape to a real gateway.
    """
    allowed = {os.path.realpath(str(p)) for p in allowed_paths}
    log = {'attempts': [], 'blocked': []}
    real = {'builtins': builtins.open, 'io': io.open, 'os': os.open}
    import unittest.mock as mock

    def check(path):
        if isinstance(path, int):
            return
        name = os.fsdecode(path)
        log['attempts'].append(name)
        if test_like(name) and os.path.realpath(name) not in allowed:
            log['blocked'].append({'path': name, 'reason': 'test-like path'})
            raise TestAccessBlocked(f'test path blocked: {name}')
        if os.path.realpath(name) not in allowed:
            log['blocked'].append({'path': name, 'reason': 'not allowlisted'})
            raise PermissionError(f'not on allowlist: {name}')

    def b_open(file, *a, **kw):
        check(file)
        return real['builtins'](file, *a, **kw)

    def i_open(file, *a, **kw):
        check(file)
        return real['io'](file, *a, **kw)

    def o_open(path, *a, **kw):
        check(path)
        return real['os'](path, *a, **kw)

    with mock.patch.object(builtins, 'open', b_open), mock.patch.object(io, 'open', i_open), \
            mock.patch('os.open', o_open), mock.patch('socket.socket', side_effect=AssertionError('network forbidden')), \
            mock.patch('socket.create_connection', side_effect=AssertionError('network forbidden')), \
            mock.patch('socket.getaddrinfo', side_effect=AssertionError('network forbidden')):
        yield log


def load_frozen_inputs(manifest_path=MANIFEST_FILE):
    """Read only the pinned Train / historical-Val / S0 sources named in the manifest.

    Refuses the formal test split and anything outside the explicit allowlist.
    Returns the JSON payload plus SHA-256 receipts. No Test path is built.
    """
    mf = json.loads(Path(manifest_path).read_bytes())
    receipts = {}
    paths = {
        'train': ROOT.parent / mf['train_source']['path'],
        'val': ROOT.parent / mf['val_source']['path'],
        's0': ROOT.parent / mf['s0_source_file']['path'],
    }
    for key, p in paths.items():
        if 'test' in [x.lower() for x in p.parts]:
            raise R.StopRun(f'refusing Test source for {key}')
        if p.is_symlink() or not p.is_file():
            raise R.StopRun(f'missing or symlinked source: {key}')
        data = p.read_bytes()
        want = mf['train_source']['sha256'] if key == 'train' else (
            mf['val_source']['sha256'] if key == 'val' else mf['s0_source_file']['sha256'])
        if R.hashed(data) != want:
            raise R.StopRun(f'source hash mismatch: {key}')
        receipts[key] = {'path': str(p), 'sha256': want, 'bytes': len(data)}
    train = json.loads((ROOT.parent / mf['train_source']['path']).read_bytes())
    val = json.loads((ROOT.parent / mf['val_source']['path']).read_bytes())
    s0 = (ROOT.parent / mf['s0_source_file']['path']).read_text()
    return {'manifest': mf, 'train': train, 'val': val, 's0': s0, 'receipts': receipts}


def historical_val_eligible(mf, val):
    """The 337 historical-GLM scored Val items (stdin-only). 57 fn-call infra excluded."""
    eligible = set(mf['historical_val_gate_eligible']['sorted_ids'])
    rows = [x for x in val if str(x['id']) in eligible]
    if len(rows) != mf['historical_val_gate_eligible']['n']:
        raise R.StopRun('historical Val eligible count drifted')
    return rows


def val_s0_hard_cache(run_dir):
    """Read historical S0 Val cache metadata and map eligible qid -> hard 0/1."""
    cache = json.loads((Path(run_dir) / 's0_cache_val_d5.json').read_bytes())
    out = {}
    for qid, row in cache.items():
        pr = row.get('pass_rate')
        if row.get('agent_ok') is True and isinstance(pr, (int, float)) and pr >= 0:
            out[str(qid)] = 1 if pr >= 1 else 0
    return out


def gate_rows_with_s0(prod, run_dir):
    """Eligible historical Val rows annotated with historical S0 hard (no Test)."""
    hist = val_s0_hard_cache(run_dir)
    rows = []
    for x in historical_val_eligible(prod['manifest'], prod['val']):
        qid = str(x['id'])
        if qid not in hist:
            raise R.StopRun(f'eligible Val qid missing historical S0: {qid}')
        rows.append({**x, 's0_hard': hist[qid]})
    return sorted(rows, key=lambda x: int(x['id']))


def train_fail_pool(prod, run_dir, train_cache_path):
    """Train S0-fail pool from the historical cache; returns qid -> row."""
    cache = json.loads(Path(train_cache_path).read_bytes())
    pool = []
    for x in prod['train']:
        qid = str(x['id'])
        row = cache.get(qid)
        if row and row.get('agent_ok') is True and row.get('hard') == 0:
            pool.append({**x, 's0_soft': float(row.get('soft', 0.0)), 's0_hard': 0})
    return sorted(pool, key=lambda x: int(x['id']))


def write_inputs(directory, train_rows, gate_rows, s0_text):
    """Materialise allowlisted intake files exactly like stage5_run.read_inputs expects."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    payload = {'train.json': R.canonical(train_rows), 'gate.json': R.canonical(gate_rows), 's0.md': s0_text}
    hashes = {}
    for name, text in payload.items():
        p = out / name
        p.write_bytes(text.encode())
        hashes[name] = R.hashed(p.read_bytes())
    return hashes


def build_val_scores(s0_cache_path):
    """Read the historical GLM S0 Val cache (metadata only, no Test)."""
    cache = json.loads(Path(s0_cache_path).read_bytes())
    out = {}
    for qid, row in cache.items():
        pr = row.get('pass_rate')
        if row.get('agent_ok') is True and isinstance(pr, (int, float)) and pr >= 0:
            out[str(qid)] = 1 if pr >= 1 else 0
    return out


def parent_chain(rows, s0_sha):
    """Verify and render the committed parent hash chain for receipt/audit."""
    chain = [{'round': 0, 'label': 'S0', 'parent_sha256': None, 'committed_sha256': s0_sha}]
    for row in rows:
        if row['parent_sha256'] != chain[-1]['committed_sha256']:
            raise R.StopRun(f'broken parent chain at round {row["round"]}')
        chain.append({'round': row['round'], 'label': f'{row["round"]}', 'parent_sha256': row['parent_sha256'],
                      'candidate_sha256': row['candidate_sha256'], 'committed_sha256': row['committed_sha256'],
                      'accepted': row['accepted']})
    return chain


def committed_rows(db_path):
    with sqlite3.connect(db_path) as d:
        return [json.loads(v) for (v,) in d.execute('SELECT value FROM rounds ORDER BY round')]


def stamp_round(db_path, rnd):
    """Record wall-clock metadata for an already committed round (idempotent)."""
    db = sqlite3.connect(db_path, isolation_level=None)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS round_stamps(round INTEGER PRIMARY KEY, ts TEXT NOT NULL)')
        db.execute('INSERT OR IGNORE INTO round_stamps VALUES(?,?)', (rnd, utcnow()))
    finally:
        db.close()


def write_receipts(out_dir, db_path, manifest, s0_text, extra=None):
    """Write an append-only receipt bundle for the committed DB (no secrets)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = committed_rows(db_path)
    s0_sha = R.parse_skill(s0_text).sha256
    receipt = {
        'schema': 'stage5-appsplus-receipt-v1',
        'run_id': manifest['run_id'], 'arm': manifest['arm'], 'mode': manifest['mode'],
        'manifest_sha256': R.hashed(R.canonical(manifest).encode()),
        'parent_chain': parent_chain(rows, s0_sha),
        'rounds': [{k: r[k] for k in ('round', 'parent_sha256', 'candidate_sha256', 'committed_sha256',
                                      'accepted', 'patch_error', 'rescues', 'true_regressions',
                                      'candidate_infra', 'spent')} for r in rows],
        'written_by': 'stage5_appsplus_prod.write_receipts (offline fixture only)',
        'paid_authorized': False,
    }
    if extra:
        receipt.update(extra)
    path = out / f'receipt_{manifest["arm"]}_{manifest["run_id"]}.json'
    for p in (out, path):
        if 'test' in [x.lower() for x in Path(p).parts]:
            raise R.StopRun('refusing to write receipt under a Test path')
    tmp = path.with_suffix('.json.tmp')
    tmp.write_bytes(R.canonical(receipt).encode() + b'\n')
    os.replace(tmp, path)
    return path, receipt


def parent_inputs(directory, manifest):
    """Confirm that the intake file bytes match the manifest and contain no Test rows."""
    inputs = R.read_inputs(directory, manifest)
    for name in ('train.json', 'gate.json'):
        for row in inputs[name]:
            if str(row.get('id', '')).lower().startswith('test'):
                raise R.StopRun(f'Test-like ID in {name}')
    return inputs


def run_offline_guarded(train_json, gate_json, s0_text, manifest, *, transport, evaluator,
                         db_path, crash=lambda *_: None, extra_allow=()):
    """Single offline guarded entry for the production profile (fake transport only).

    Writes Train/Val/S0 intake from caller-supplied rows and manifest into a
    private run directory, checks the frozen manifest hashes are unchanged,
    and executes stage5_run.run under access_guard (no files outside the
    run allowlist, no sockets).
    """
    if manifest.get('mode') != 'offline-fixture' or manifest.get('paid_authorized') is not False:
        raise R.StopRun('paid/live runs are refused by the production profile')
    for key in ('route', 'model'):
        if manifest.get(key) != {'route': 'fixture://glm', 'model': 'glm-5.2'}[key]:
            raise R.StopRun('only fixture route/model is bound')
    work = Path(db_path).absolute().parent / 'intake'
    rows = tuple({'id': str(x['id'])} for x in train_json)
    gate = tuple({'id': str(x['id'])} for x in gate_json)
    base = [{'id': x['id'], 'question': x['question'], 'test_repr': x.get('test_repr', 'stdin/stdout'),
             's0_soft': float(x.get('s0_soft', 0.0)),
             'solver_user': SOLVER_USER_TEMPLATE.format(question=x['question'])} for x in train_json]
    gate_rows = [{'id': x['id'], 'question': x['question'], 's0_hard': int(x['s0_hard']),
                  'test_repr': x.get('test_repr', 'stdin/stdout'),
                  'solver_user': SOLVER_USER_TEMPLATE.format(question=x['question'])} for x in gate_json]
    shaped = dict(manifest)
    shaped['inputs'] = None
    if not (work / 'train.json').exists():
        P_write_inputs(work, base, gate_rows, s0_text)
    if not (work / 'train.json').exists():
        raise R.StopRun('intake write failed')
    hashes = {n: R.hashed((work / n).read_bytes()) for n in R.INPUTS}
    if manifest.get('inputs') and manifest['inputs'] != hashes:
        raise R.StopRun('intake hash mismatch against manifest')
    shaped['inputs'] = hashes
    db = Path(db_path).absolute()
    allow = {R.LEGACY, R.TEMPLATES, db, Path(str(db) + '.lock')}
    allowed = {*(work / n for n in R.INPUTS), *allow, *map(Path, extra_allow)}
    with access_guard(allowed) as log:
        rows_out = R.run(work, db, shaped, offline_transport=transport, evaluator=evaluator, crash=crash)
    receipt = {'log': log, 'manifest': shaped}
    return rows_out, receipt




def P_write_inputs(directory, train_rows, gate_rows, s0_text):
    return write_inputs(directory, train_rows, gate_rows, s0_text)


def val_gate_manifest(manifest, gate_rows):
    """Manifest component acknowledging historical Val; never used as Audit."""
    return {**manifest, 'historical_val_used': sorted(str(x['id']) for x in gate_rows),
            'note': 'Bolton Val 337 history-used mechanism comparison; NO independent Audit'}


def mechanism_hint(env=None):
    """Stage 5 binds Generic hint; return the bound value and refuse mechanism buckets."""
    e = os.environ if env is None else env
    v = e.get('TF_MECH_HINT', '0')
    if v not in ('0', ''):
        raise R.StopRun(f'TF_MECH_HINT={v} refused: Stage 5 binds Generic hint (0)')
    return 'generic'

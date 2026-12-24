"""Stage 5.2 manual recovery for ambiguous (reserved-without-receipt) calls.

Policy: a call row with status='reserved' means the request may have been sent and
billed, but no receipt was recorded. It must NEVER be auto-replayed. This module
provides an explicit human-decision workflow on the journal DB:

  list_ambiguous(db)            -> reserved call ids + request metadata (read-only)
  record_decision(db, key, decision, *, operator, reason, evidence)
      decision in:
        'replay'       -> operator confirms the gateway did NOT charge / request never
                          left; the row is moved to status='voided' and may be re-run
                          once by the runner (a new attempt row is created on retry).
        'accept_infra' -> operator confirms it was sent but unconfirmed; row becomes
                          status='manual_infra' with a synthetic infra receipt so the
                          run proceeds and the call is counted as infra (charged once).
        'abort'        -> run cannot continue; mark status='aborted' and keep counts.
  Decisions are append-only in a `recovery_decisions` table with operator, reason,
  timestamp and evidence SHA-256; no decision can be silently overwritten.

The runner's default behaviour is unchanged: `Journal.call` still raises
`StopRun('ambiguous request ...')` unless a matching decision exists and the policy
allows it. Auto replay is prohibited: replay only happens after a recorded human
'voided' decision, and only once per key.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import time

DECISIONS = ('replay', 'accept_infra', 'abort')


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def ensure_schema(db):
    db.execute('CREATE TABLE IF NOT EXISTS recovery_decisions('
               'id INTEGER PRIMARY KEY AUTOINCREMENT, call_id TEXT NOT NULL, decision TEXT NOT NULL, '
               'operator TEXT NOT NULL, reason TEXT NOT NULL, evidence_sha256 TEXT, ts TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS recovery_applied('
               'call_id TEXT PRIMARY KEY, decision_id INTEGER NOT NULL)')


def list_ambiguous(db_path):
    """Read-only listing of reserved rows awaiting a human decision."""
    with sqlite3.connect(db_path) as d:
        ensure_schema(d)
        rows = d.execute("SELECT id, status, reserved_tokens, request FROM calls WHERE status='reserved' ORDER BY id").fetchall()
        out = []
        for cid, status, tok, req in rows:
            p = json.loads(req)
            dec = d.execute("SELECT decision, operator, reason, ts FROM recovery_decisions WHERE call_id=? ORDER BY id DESC LIMIT 1",
                            (cid,)).fetchone()
            out.append({'call_id': cid, 'status': status, 'reserved_tokens': tok,
                        'role': p.get('role'), 'round': p.get('round'), 'qid': p.get('qid'),
                        'slot': p.get('slot'), 'latest_decision': dec})
        return out


def record_decision(db_path, call_id, decision, *, operator, reason, evidence=''):
    if decision not in DECISIONS:
        raise ValueError(f'decision must be one of {DECISIONS}')
    if not operator.strip() or not reason.strip():
        raise ValueError('operator and reason are required')
    ev_sha = hashlib.sha256(evidence.encode()).hexdigest() if evidence else None
    db = sqlite3.connect(db_path, isolation_level=None)
    try:
        ensure_schema(db)
        row = db.execute('SELECT status FROM calls WHERE id=?', (call_id,)).fetchone()
        if not row:
            raise KeyError(f'unknown call_id: {call_id}')
        if row[0] != 'reserved':
            raise RuntimeError(f'call {call_id} is {row[0]}, not reserved; nothing to decide')
        existing = db.execute('SELECT d.decision FROM recovery_applied a JOIN recovery_decisions d ON d.id=a.decision_id WHERE a.call_id=?', (call_id,)).fetchone()
        if existing:
            raise RuntimeError(f'call {call_id} already has an applied decision: {existing[0]}')
        db.execute('BEGIN IMMEDIATE')
        try:
            cur = db.execute('INSERT INTO recovery_decisions(call_id,decision,operator,reason,evidence_sha256,ts) '
                             'VALUES(?,?,?,?,?,?)', (call_id, decision, operator, reason, ev_sha, _now()))
            db.execute('INSERT INTO recovery_applied(call_id,decision_id) VALUES(?,?)', (call_id, cur.lastrowid))
            db.commit()
        except BaseException:
            db.rollback()
            raise
        return {'call_id': call_id, 'decision': decision, 'decision_id': cur.lastrowid}
    finally:
        db.close()


def apply_decision(db_path, call_id):
    """Apply an already-recorded decision to the call row (called by the runner before it
    hits the ambiguous-row check). Returns the decision or None.

    replay       -> status becomes 'voided' (not counted as spent; the runner will re-issue once
                    under a new row `{key}#r2`; the original row stays for audit).
    accept_infra -> status 'manual_infra' with synthetic infra receipt; counts as charged/infra.
    abort        -> raises RuntimeError (run must stop).
    """
    db = sqlite3.connect(db_path, isolation_level=None)
    try:
        ensure_schema(db)
        dec = db.execute('SELECT d.decision FROM recovery_applied a JOIN recovery_decisions d ON d.id=a.decision_id '
                         'WHERE a.call_id=?', (call_id,)).fetchone()
        if not dec:
            return None
        dec = dec[0]
        status = db.execute('SELECT status FROM calls WHERE id=?', (call_id,)).fetchone()[0]
        if status != 'reserved':
            return {'decision': dec, 'already_applied': True, 'status': status}
        if dec == 'abort':
            raise RuntimeError(f'call {call_id}: operator chose abort')
        if dec == 'replay':
            db.execute("UPDATE calls SET status='voided' WHERE id=?", (call_id,))
            return {'decision': 'replay', 'status': 'voided'}
        if dec == 'accept_infra':
            receipt = {'infra': 'manual_recovery: sent without receipt; operator accepted as infra',
                       'model': None, 'finish_reason': None, 'usage': None}
            db.execute("UPDATE calls SET response=?, status='manual_infra' WHERE id=?",
                       (json.dumps(receipt, ensure_ascii=False, sort_keys=True, separators=(',', ':')), call_id))
            return {'decision': 'accept_infra', 'status': 'manual_infra'}
    finally:
        db.close()

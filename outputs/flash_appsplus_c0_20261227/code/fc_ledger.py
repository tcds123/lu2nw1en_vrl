#!/usr/bin/env python3
"""SQLite ledger for logical calls of the Flash C0 experiment.

- One row per logical call key: request payload (canonical JSON), response receipt, status.
- Idempotent: an existing 'receipt' (non-infra) row is returned without re-sending.
- 'infra' receipt: stored; the caller may retry the SAME logical call under a new attempt key suffix.
- 'reserved' (process crashed while in flight): the next start re-sends the key (idempotent target,
  at most once per restart cycle).
- Artifacts table for deterministic intermediate records (KV).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path


class Ledger:
    def __init__(self, path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY, request TEXT NOT NULL, response TEXT,
            status TEXT NOT NULL, attempts INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT NOT NULL);
        ''')

    @staticmethod
    def canonical(obj):
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

    def get(self, key):
        with self.lock:
            r = self.db.execute('SELECT response, status FROM calls WHERE id=?', (key,)).fetchone()
            if not r:
                return None
            return {'status': r[1], 'response': json.loads(r[0]) if r[0] else None}

    def call(self, key, payload, transport_fn):
        """Idempotent logical call. transport_fn(payload, key) -> receipt dict."""
        enc = self.canonical(payload)
        with self.lock:
            row = self.db.execute('SELECT request, response, status FROM calls WHERE id=?', (key,)).fetchone()
            if row:
                if row[0] != enc:
                    raise RuntimeError(f'request identity drift: {key}')
                if row[2] == 'receipt':
                    return json.loads(row[1])
                # infra or reserved -> re-attempt (same logical key; the outbound request is still
                # counted by the quota each time it is actually sent)
                att = self.db.execute('SELECT attempts FROM calls WHERE id=?', (key,)).fetchone()[0]
            else:
                att = 0
            self.db.execute('INSERT OR REPLACE INTO calls VALUES(?,?,NULL,?,?)', (key, enc, 'reserved', att + 1))
        rec = transport_fn(payload, key)
        with self.lock:
            status = 'receipt' if not (rec or {}).get('infra') else 'infra'
            self.db.execute('UPDATE calls SET response=?, status=? WHERE id=?', (self.canonical(rec), status, key))
        return rec

    def artifact(self, id_, value):
        with self.lock:
            old = self.db.execute('SELECT value FROM artifacts WHERE id=?', (id_,)).fetchone()
            enc = self.canonical(value)
            if old is not None and old[0] != enc:
                raise RuntimeError(f'artifact drift: {id_}')
            self.db.execute('INSERT OR IGNORE INTO artifacts VALUES(?,?)', (id_, enc))

    def get_artifact(self, id_):
        with self.lock:
            r = self.db.execute('SELECT value FROM artifacts WHERE id=?', (id_,)).fetchone()
            return json.loads(r[0]) if r else None

    def kv_set(self, k, v):
        with self.lock:
            self.db.execute('INSERT OR REPLACE INTO kv VALUES(?,?)', (k, self.canonical(v)))

    def kv_get(self, k):
        with self.lock:
            r = self.db.execute('SELECT v FROM kv WHERE k=?', (k,)).fetchone()
            return json.loads(r[0]) if r else None

    def receipts(self, like):
        with self.lock:
            rows = self.db.execute("SELECT id, response FROM calls WHERE status='receipt' AND id LIKE ?", (like,)).fetchall()
            return {r[0]: json.loads(r[1]) for r in rows}

    def all_rows(self, like='%'):
        with self.lock:
            return self.db.execute('SELECT id, status, attempts FROM calls WHERE id LIKE ?', (like,)).fetchall()

    def count(self):
        with self.lock:
            return dict(self.db.execute('SELECT status, count(*) FROM calls GROUP BY status').fetchall())

    def close(self):
        try:
            self.db.close()
        except Exception:
            pass

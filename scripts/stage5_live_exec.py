"""Execute the authorized 22-call GLM small batch (A item authorization, 2026-12-16).

- Reads credentials from configs/models_aimp.local.yaml at run time (memory only).
- Runs stage5_live_run.run_batch with hard caps: 32 attempts / 205,704 output cap / 2,000,000 reserved / 30 min.
- Writes outputs under outputs/stage5_smallbatch_20261216/ (json receipt + journal sqlite + manifest).
No secret is written anywhere.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_live_run as LR  # noqa: E402

OUT = ROOT / 'outputs/stage5_smallbatch_20261216'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Refuse to run if the frozen v1 manifest is not intact.
    import hashlib
    fz = json.loads((ROOT / 'docs/stage5_appsplus_final_prod_20261216/FREEZE_MANIFEST_20261216.json').read_text())
    bad = [f['path'] for f in fz['files']
           if hashlib.sha256((ROOT / f['path']).read_bytes()).hexdigest() != f['sha256']]
    if bad:
        raise SystemExit(f'frozen v1 modified: {bad}')
    prod = P.load_frozen_inputs()
    creds = L.load_credentials()  # memory only; never printed
    intake = OUT / 'intake'
    hashes = LR.build_inputs(intake, prod)
    manifest = L.build_live_manifest(
        inputs_hashes=hashes,
        legacy_sha256=[R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
        round_qids_single=LR.QIDS,
        a1_system={'distill': P.A1_DISTILL_SYSTEM, 'merge': P.A1_MERGE_SYSTEM,
                   'compose': P.A1_COMPOSE_SYSTEM})
    manifest_path = OUT / 'live_manifest.json'
    manifest_path.write_text(R.canonical(manifest) + '\n')
    db_path = OUT / 'journal.sqlite'
    t0 = time.time()
    try:
        receipts, summary = LR.run_batch(intake, db_path, manifest, creds,
                                         log=lambda r: print(f"[{r['role']}] qid={r['qid']} slot={r['slot']} "
                                                             f"model={r['model_echo']} finish={r['finish_reason']} "
                                                             f"usage={r['usage']} thinking_empty={r['thinking_empty']} "
                                                             f"latency={r['latency_s']}", flush=True))
        status = 'completed'
        error = None
    except (LR.BatchStop, L.LiveConfigError, R.StopRun) as e:
        receipts, summary, status, error = [], {}, 'stopped', f'{type(e).__name__}: {e}'
    # Dump journal rows (every call incl. billable infra) and receipts.
    import sqlite3
    rows = []
    if db_path.exists():
        with sqlite3.connect(db_path) as d:
            for cid, req, resp, st, tok in d.execute('SELECT id, request, response, status, reserved_tokens FROM calls ORDER BY id'):
                p = json.loads(req)
                rows.append({'call_id': cid, 'status': st, 'role': p.get('role'), 'round': p.get('round'),
                             'qid': p.get('qid'), 'slot': p.get('slot'),
                             'parent_sha256': p.get('parent_sha256'),
                             'prompt_skill_sha256': p.get('prompt_skill_sha256'),
                             'body_model': p.get('body', {}).get('model'),
                             'max_tokens': p.get('body', {}).get('max_tokens'),
                             'temperature': p.get('body', {}).get('temperature'),
                             'stream': p.get('body', {}).get('stream'),
                             'enable_thinking': p.get('body', {}).get('chat_template_kwargs'),
                             'reserved_tokens': tok,
                             'response': json.loads(resp) if resp else None})
    out = {'status': status, 'error': error, 'finished_at': datetime.now(timezone.utc).isoformat(),
           'wall_s': round(time.time() - t0, 1), 'receipts': receipts, 'summary': summary,
           'calls_journal': rows, 'manifest': manifest}
    (OUT / 'smallbatch_receipt.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({'status': status, 'error': error, 'n_receipts': len(receipts),
                      'summary': summary}, indent=1, ensure_ascii=False)[:3000])


if __name__ == '__main__':
    main()

"""Stage 5 Mini Benchmark — small-subset evaluation entry point for ANY new Skill.

Same solver prompt / model / decoding / OS-sandbox evaluator as the frozen formal Test
protocol (scripts/stage5_test_eval.py), but runs on a frozen Mini Benchmark subset
(see outputs/stage5_mini_benchmark/).  One solver call per item, no retry, journaled so
interrupted runs resume without double billing.

Usage:
  python scripts/stage5_mini_eval.py --skill <path/to/skill.md> \
      [--subset mini_dev.json|mini_verify.json|<qids.json>] \
      [--out-root outputs/stage5_mini_eval_20261223] [--name <arm name>]

Statistics on results are computed offline from result.json files with
  python scripts/stage5_mini_stats.py --results <out-root>/<arm>/result.json [--baseline <...json>]

`--skill` is required; pass an empty file for the no-skill placeholder (S0).
The subset is resolved against <out-root>/ (default: mini_dev.json) or given as a path.
Outputs: <out-root>/<name>/journal.sqlite, result.json, summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import stage5_run as R  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402

DEFAULT_ROOT = ROOT / 'outputs/stage5_mini_eval_20261223'
MAX_TOKENS = 16384
VERSION = 'stage5-mini-eval-v1'
# Frozen protocol invariants copied from TEST_PROTOCOL_FROZEN.md / stage5_test_eval.py
INVARIANTS = {'model': 'glm-5.2', 'max_tokens': MAX_TOKENS, 'temperature': 0.0, 'thinking': False}


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'pass_rate': r.pass_rate,
            'reason': r.fail_reason or r.error_type, 'infra': r.infra, 'agent_ok': r.agent_ok}


def load_subset(arg: str, out_root: Path):
    p = Path(arg)
    if not p.exists():
        p = out_root / arg
    d = json.loads(p.read_text())
    # subset file format: {"name","qids","items_sha256",...} or a plain list of qids
    if isinstance(d, dict):
        qids = [str(q) for q in d['qids']]
        items = None
        from_items = d.get('items_file')
        if from_items:
            items = json.loads((p.parent / from_items).read_text())
            assert [str(it['id']) for it in items] == qids, 'subset items qid order mismatch'
            assert sha_file(p.parent / from_items) == d['items_sha256']
        else:
            allitems = json.loads(Path(d['source_items']).read_text())
            byid = {str(it['id']): it for it in allitems}
            assert all(q in byid for q in qids), 'qid not in source items'
            items = [byid[q] for q in qids]
        name = d.get('name', p.stem)
        return name, qids, items, sha_file(p), d
    qids = [str(q) for q in d]
    allitems = json.loads((ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json').read_text())
    byid = {str(it['id']): it for it in allitems}
    return p.stem, qids, [byid[q] for q in qids], sha_file(p), {'qids': qids}


def run_eval(skill: str, subset: str, out_root: Path, name: str | None):
    subset_name, qids, items, subset_sha, subset_meta = load_subset(subset, out_root)
    skill_path = Path(skill)
    skill_text = skill_path.read_text() if skill_path.exists() else ''
    skill_sha = sha_file(skill_path) if skill_path.exists() else None
    arm = name or (subset_name + '_' + (skill_path.stem if skill_text.strip() else 's0'))
    arm = ''.join(c if c.isalnum() or c in '-_' else '_' for c in arm)
    out = out_root / arm
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        'mode': 'mini-benchmark-eval', 'version': VERSION, 'arm': arm, 'subset': subset_name,
        'subset_file_sha256': subset_sha, 'skill_file': str(skill_path), 'skill_file_sha256': skill_sha,
        'skill_text_sha256': hashlib.sha256(skill_text.encode()).hexdigest(),
        'n_items': len(items), **INVARIANTS,
        'max_attempts': len(items) + 10, 'max_reserved_tokens': 20_000_000, 'framing_reserve': 1000,
    }
    db = out / 'journal.sqlite'
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    section = f'## Skill\n{skill_text.strip()}\n\n' if skill_text.strip() else ''
    system = P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=section)
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            stored = j.db.execute('SELECT value FROM rounds WHERE round=1').fetchone()
            if stored:
                print(f'[{arm}] already done', flush=True)
                return
            scores = {}
            t0 = time.time()
            for i, it in enumerate(items, 1):
                qid = str(it['id'])
                user = P.SOLVER_USER_TEMPLATE.format(question=it['question'])
                body = {'model': INVARIANTS['model'], 'chat_template_kwargs': {'enable_thinking': False},
                        'stream': True, 'temperature': INVARIANTS['temperature'], 'max_tokens': MAX_TOKENS,
                        'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
                key = f'{arm}/{subset_name}/{qid}'
                payload = {'route': L.BASE_URL, 'role': 'mini', 'qid': qid, 'round': 1, 'slot': None,
                           'parent_sha256': manifest['skill_text_sha256'], 'prompt_skill_sha256': R.digest(system),
                           'attempt': 1, 'body': body}
                r = j.call(key, payload, transport)
                if r.get('infra') or not isinstance(r.get('content'), str):
                    res = {'hard': None, 'soft': 0.0, 'pass_rate': -3.0, 'reason': 'infra', 'infra': True, 'agent_ok': False}
                else:
                    res = evaluator(it, r['content'])
                scores[qid] = res
                if i % 25 == 0:
                    print(f'[{arm}] {i}/{len(items)} elapsed={time.time()-t0:.0f}s', flush=True)
                    (out / 'progress.json').write_text(json.dumps({k: v['hard'] for k, v in scores.items()}))
            row = {'arm': arm, 'subset': subset_name, 'n': len(scores), 'scores': scores,
                   'spent': j.spent, 'wall_s': round(time.time() - t0, 1), 'manifest': manifest}
            j.commit(1, row)
            (out / 'result.json').write_text(json.dumps(row, ensure_ascii=False))
            ok = [v for v in scores.values() if v['agent_ok'] and not v['infra']]
            hard = sum(1 for v in ok if v['hard'] == 1)
            print(f'[{arm}] done n={len(scores)} ok={len(ok)} hard={hard} rate={hard/max(1,len(ok)):.4f}', flush=True)
        finally:
            j.db.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skill', help='path to skill.md (empty file for no-skill S0 placeholder)')
    ap.add_argument('--subset', default='mini_dev.json')
    ap.add_argument('--out-root', default=str(DEFAULT_ROOT))
    ap.add_argument('--name', default=None)
    a = ap.parse_args()
    if not a.skill:
        ap.error('--skill is required')
    run_eval(a.skill, a.subset, Path(a.out_root), a.name)


if __name__ == '__main__':
    main()

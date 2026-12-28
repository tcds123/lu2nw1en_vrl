"""Parallel Mini Benchmark evaluator (same protocol as scripts/stage5_mini_eval.py).

Adds: --workers default 8, thread-safe journal (SafeJournal from stage5_a2_run), no Test items
outside the frozen mini subset.  Output layout identical to stage5_mini_eval.py:
<out-root>/<arm>/{journal.sqlite,result.json}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402
import stage5_a2_run as A2  # noqa: E402

MB = ROOT / 'outputs/stage5_mini_benchmark'
MAX_TOKENS = 16384


def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'pass_rate': r.pass_rate,
            'reason': r.fail_reason or r.error_type, 'infra': r.infra, 'agent_ok': r.agent_ok}


def load_subset(subset):
    qp = Path(subset)
    if not qp.exists():
        qp = MB / subset
    d = json.loads(qp.read_text())
    qids = [str(q) for q in d['qids']]
    items = json.loads((MB / d['items_file']).read_text())
    assert [str(it['id']) for it in items] == qids, 'subset qid/items mismatch'
    return qp.stem, qids, items, d, qp


def run_eval(skill_path, subset, out_root, name, workers):
    subset_name, qids, items, d, subset_path = load_subset(subset)
    skill_path = Path(skill_path)
    skill_text = skill_path.read_text() if skill_path.exists() else ''
    skill_sha = hashlib.sha256(skill_path.read_bytes()).hexdigest() if skill_path.exists() else None
    arm = name or (subset_name + '_' + (skill_path.stem if skill_text.strip() else 's0'))
    arm = ''.join(c if c.isalnum() or c in '-_' else '_' for c in arm)
    out = Path(out_root) / arm
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        'mode': 'mini-benchmark-eval', 'version': 'stage5-mini-eval-v1', 'arm': arm,
        'subset': subset_name, 'subset_file_sha256': hashlib.sha256(subset_path.read_bytes()).hexdigest(),
        'skill_file': str(skill_path), 'skill_file_sha256': skill_sha,
        'skill_text_sha256': hashlib.sha256(skill_text.encode()).hexdigest(),
        'n_items': len(items), 'model': 'glm-5.2', 'max_tokens': MAX_TOKENS,
        'temperature': 0.0, 'thinking': False,
        'max_attempts': len(items) + 20, 'max_reserved_tokens': 60_000_000, 'framing_reserve': 1000,
    }
    db = out / 'journal.sqlite'
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    section = f'## Skill\n{skill_text.strip()}\n\n' if skill_text.strip() else ''
    system = P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=section)
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = A2.SafeJournal(db, manifest, lambda *a: None)
        try:
            stored = j.db.execute('SELECT value FROM rounds WHERE round=1').fetchone()
            if stored:
                print(f'[{arm}] already done', flush=True)
                return
            scores = {}
            t0 = time.time()

            def one(it):
                qid = str(it['id'])
                user = P.SOLVER_USER_TEMPLATE.format(question=it['question'])
                body = {'model': 'glm-5.2', 'chat_template_kwargs': {'enable_thinking': False},
                        'stream': True, 'temperature': 0.0, 'max_tokens': MAX_TOKENS,
                        'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
                key = f'{arm}/{subset_name}/{qid}'
                payload = {'route': L.BASE_URL, 'role': 'mini', 'qid': qid, 'round': 1, 'slot': None,
                           'parent_sha256': manifest['skill_text_sha256'],
                           'prompt_skill_sha256': R.digest(system), 'attempt': 1, 'body': body}
                r = j.call(key, payload, transport)
                if r.get('infra') or not isinstance(r.get('content'), str):
                    return qid, {'hard': None, 'soft': 0.0, 'pass_rate': -3.0, 'reason': 'infra',
                                 'infra': True, 'agent_ok': False}
                return qid, evaluator(it, r['content'])

            done = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(one, it): it for it in items}
                for fut in as_completed(futs):
                    qid, res = fut.result()
                    scores[qid] = res
                    done += 1
                    if done % 25 == 0:
                        print(f'[{arm}] {done}/{len(items)} elapsed={time.time()-t0:.0f}s', flush=True)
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
    ap.add_argument('--skill', required=True)
    ap.add_argument('--subset', default='mini_dev.json')
    ap.add_argument('--out-root', default=str(ROOT / 'outputs/stage5_agent_a/mini_eval'))
    ap.add_argument('--name', default=None)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    run_eval(a.skill, a.subset, a.out_root, a.name, a.workers)


if __name__ == '__main__':
    main()

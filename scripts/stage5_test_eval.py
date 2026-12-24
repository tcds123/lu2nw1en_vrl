"""Stage 5 v3 formal Test evaluation (one-shot, frozen protocol).

Evaluates S0 / A0 / A1 / SkillOpt on the boltonsplit Test split (2765 items) with the
exact same solver prompt, model (glm-5.2), temperature 0, thinking off, max_tokens 16384,
and the OS-sandbox evaluator used for training/gating. Sequential single worker, one call
per item, no retries. Separate journal per arm under outputs/stage5_formal_20261219/TEST_EVAL/.

Run: python scripts/stage5_test_eval.py <arm>
  arm in {s0, a0, a1, skillopt}
Protocol: outputs/stage5_formal_20261219/TEST_PROTOCOL_FROZEN.md (sha 6388404f...).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402

OUT = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'
TEST_ITEMS = ROOT / 'data/appsplus_seed42_boltonsplit/test/items.json'
SKILLS = {
    's0': ROOT / 'outputs/stage5_formal_20261219/FINAL_FREEZE/S0.md',
    'a0': ROOT / 'outputs/stage5_formal_20261219/FINAL_FREEZE/A0_final_399d041c.md',
    'a1': ROOT / 'outputs/stage5_formal_20261219/FINAL_FREEZE/A1_final_ccbf651f.md',
    'skillopt': ROOT / 'outputs/skillopt_appsplus_glm-5.2_20261206_202150/best_skill.md',
}
MAX_TOKENS = 16384
PROTOCOL_SHA = '6388404fb910067448bceacce98295434c53a18a971a32d371acc688ebf90ac3'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'pass_rate': r.pass_rate,
            'reason': r.fail_reason or r.error_type, 'infra': r.infra, 'agent_ok': r.agent_ok}


def main():
    arm = sys.argv[1]
    assert arm in SKILLS
    skill_text = SKILLS[arm].read_text()
    prod_meta = P.load_frozen_inputs()  # only to confirm S0 hash (no Test access inside)
    items = json.loads(TEST_ITEMS.read_text())
    assert len(items) == 2765
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        'mode': 'test-eval-once', 'protocol_sha256': PROTOCOL_SHA, 'arm': arm,
        'skill_file': str(SKILLS[arm]), 'skill_file_sha256': sha(SKILLS[arm]),
        'skill_text_sha256': hashlib.sha256(skill_text.encode()).hexdigest(),
        'test_items_sha256': sha(TEST_ITEMS), 'n_items': len(items),
        'model': 'glm-5.2', 'max_tokens': MAX_TOKENS, 'temperature': 0.0, 'thinking': False,
        'max_attempts': 3000, 'max_reserved_tokens': 300_000_000, 'framing_reserve': 1000,
        'version': 'stage5-test-eval-v1',
    }
    db = OUT / f'journal_{arm}.sqlite'
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = R.Journal(db, manifest, lambda *a: None)
        try:
            run(j, transport, manifest, arm, skill_text, items)
        finally:
            j.db.close()


def run(j, transport, m, arm, skill_text, items):
    stored = j.db.execute('SELECT value FROM rounds WHERE round=1').fetchone()
    if stored:
        print(f'[{arm}] already done', flush=True)
        return json.loads(stored[0])
    section = f'## Skill\n{skill_text.strip()}\n\n' if skill_text.strip() else ''
    system = P.SOLVER_SYSTEM_TEMPLATE.format(skill_section=section)
    scores = {}
    t0 = time.time()
    for i, it in enumerate(items, 1):
        qid = str(it['id'])
        user = P.SOLVER_USER_TEMPLATE.format(question=it['question'])
        body = {'model': m['model'], 'chat_template_kwargs': {'enable_thinking': False},
                'stream': True, 'temperature': 0.0, 'max_tokens': MAX_TOKENS,
                'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
        key = f'{arm}/test/{qid}'
        payload = {'route': L.BASE_URL, 'role': 'test', 'qid': qid, 'round': 1, 'slot': None,
                   'parent_sha256': m['skill_text_sha256'], 'prompt_skill_sha256': R.digest(system),
                   'attempt': 1, 'body': body}
        r = j.call(key, payload, transport)
        if r.get('infra') or not isinstance(r.get('content'), str):
            res = {'hard': None, 'soft': 0.0, 'pass_rate': -3.0, 'reason': 'infra', 'infra': True, 'agent_ok': False}
        else:
            res = evaluator(it, r['content'])
        scores[qid] = res
        if i % 50 == 0:
            print(f'[{arm}] {i}/{len(items)} elapsed={time.time()-t0:.0f}s', flush=True)
            (OUT / f'progress_{arm}.json').write_text(json.dumps({k: v['hard'] for k, v in scores.items()}))
    row = {'arm': arm, 'n': len(scores), 'scores': scores, 'spent': j.spent,
           'wall_s': round(time.time() - t0, 1)}
    j.commit(1, row)
    (OUT / f'result_{arm}.json').write_text(json.dumps(row, ensure_ascii=False))
    ok = [v for v in scores.values() if v['agent_ok'] and not v['infra']]
    hard = sum(1 for v in ok if v['hard'] == 1)
    print(f'[{arm}] done n={len(scores)} ok={len(ok)} hard={hard} rate={hard/max(1,len(ok)):.4f}', flush=True)


if __name__ == '__main__':
    main()

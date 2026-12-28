"""Experience-pool + knowledge evolution analysis for A0fix (R1/R2 from main_v1, R3/R4 from ext_v1).

0 API.  Reads:
  outputs/stage5_a2_main_v1/A0fix/journal.sqlite   (rounds 1-2)
  outputs/stage5_a2_ext_v1/A0fix/journal.sqlite    (rounds 3-4, resume of main_v1)
Writes:
  outputs/stage5_agent_a/experience_pool_evolution.csv
  outputs/stage5_agent_a/pool_evolution.json
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/stage5_agent_a'
MAIN = ROOT / 'outputs/stage5_a2_main_v1/A0fix/journal.sqlite'
EXT = ROOT / 'outputs/stage5_a2_ext_v1/A0fix/journal.sqlite'

ITEM_RE = re.compile(r'(?m)^\[G\d+\]\.\s*(.+)$')


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def load_rounds():
    rounds = []
    for path in (MAIN, EXT):
        if not path.exists():
            continue
        d = sqlite3.connect(path)
        for (v,) in d.execute('SELECT value FROM rounds ORDER BY round'):
            r = json.loads(v)
            r['_src'] = str(path)
            rounds.append(r)
        d.close()
    rounds.sort(key=lambda r: r['round'])
    return rounds


def pool_items(pool_str: str):
    """A0fix pool is JSON [{'legacy_text': ...}]."""
    if not pool_str:
        return [], ''
    try:
        arr = json.loads(pool_str)
        if isinstance(arr, list) and arr and isinstance(arr[0], dict) and 'legacy_text' in arr[0]:
            txt = arr[0]['legacy_text']
        else:
            txt = pool_str
    except Exception:
        txt = pool_str
    titles = ITEM_RE.findall(txt)
    return titles, txt


def titleset(txt):
    return set(t.strip() for t in ITEM_RE.findall(txt))


def main():
    rounds = load_rounds()
    prev_titles, prev_txt = set(), ''
    rows = []
    for r in rounds:
        rnd = r['round']
        titles, txt = pool_items(r.get('pool', ''))
        tset = set(t.strip() for t in titles)
        added = sorted(tset - prev_titles)
        removed = sorted(prev_titles - tset)
        # skills: candidate skill text + accepted committed
        cand = r.get('candidate_skill', '')
        committed = ''.join(c['text'] for c in r.get('skill', []))
        items = r.get('items', [])
        n_rescue_q = sum(1 for x in items if x.get('candidate_rescues'))
        n_slots = sum(len(x.get('candidate_rescues', [])) for x in items)
        rows.append({
            'round': rnd, 'source': r['_src'],
            'train_n': len(items),
            'parent_pass': sum(1 for x in items if x.get('parent_hard') == 1),
            'q_with_rescue': n_rescue_q, 'rescue_slots': n_slots,
            'raw_distill_experience_items': None,  # filled below
            'pool_items_titles': len(tset), 'pool_items_G_tags': len(titles),
            'pool_sha256_12': sha(r.get('pool', ''))[:12],
            'pool_text_len': len(txt),
            'pool_added_titles': len(added), 'pool_removed_titles': len(removed),
            'candidate_len': len(cand), 'candidate_sha12': sha(cand)[:12] if cand else '',
            'committed_len': len(committed), 'committed_sha12': r.get('committed_sha256', '')[:12],
            'accepted': r.get('accepted'), 'net': r.get('net'), 'best': r.get('best'),
            'rescues': r.get('rescues'), 'regressions': r.get('true_regressions'),
        })
        rows[-1]['_added'] = added
        rows[-1]['_removed'] = removed
        prev_titles, prev_txt = tset, txt
    # raw distill experience item counts per round from artifacts
    counts = Counter()
    for path in (MAIN, EXT):
        if not path.exists():
            continue
        d = sqlite3.connect(path)
        for aid, v in d.execute("SELECT id, value FROM artifacts WHERE id LIKE '%/distill/%'"):
            rnd = int(aid.split('/')[0])
            a = json.loads(v)
            n = 0
            for o in (a.get('ops') or []):
                t = o.get('legacy_text', '')
                n += len(ITEM_RE.findall(t)) or (1 if t.strip() else 0)
            counts[rnd] += n
        d.close()
    for x in rows:
        x['raw_distill_experience_items'] = counts.get(x['round'], None)
    # write csv
    keys = ['round', 'source', 'train_n', 'parent_pass', 'q_with_rescue', 'rescue_slots',
            'raw_distill_experience_items', 'pool_items_titles', 'pool_items_G_tags',
            'pool_sha256_12', 'pool_text_len', 'pool_added_titles', 'pool_removed_titles',
            'candidate_len', 'candidate_sha12', 'committed_len', 'committed_sha12',
            'accepted', 'net', 'best', 'rescues', 'regressions']
    import csv
    with open(OUT / 'experience_pool_evolution.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for x in rows:
            w.writerow({k: x[k] for k in keys})
    (OUT / 'pool_evolution.json').write_text(json.dumps(
        [{'round': x['round'], 'added': x['_added'], 'removed': x['_removed'],
          **{k: x[k] for k in keys}} for x in rows], ensure_ascii=False, indent=1))
    for x in rows:
        print(f"R{x['round']}: train={x['train_n']} raw_exp={x['raw_distill_experience_items']} "
              f"pool_items={x['pool_items_titles']} added={x['pool_added_titles']} removed={x['pool_removed_titles']} "
              f"cand_len={x['candidate_len']} committed={x['committed_sha12']} accepted={x['accepted']} net={x['net']} best={x['best']}")


if __name__ == '__main__':
    main()

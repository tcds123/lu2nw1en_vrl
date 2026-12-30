#!/usr/bin/env python3
"""Experience-pool & knowledge-lineage extraction for Flash C0 and GLM A0fix (0 API).

Per round (R1, R2) for each model:
  * parent / candidate / committed skill sha (clause sha + file sha), accepted, net/best
  * training items: 70 qids, per item parent_hard, candidate_rescues slots, n_ops
  * distilled experiences: from ledger 'distill' artifacts (Flash) / journal (GLM)
    -> count of ops, distinct titles, top titles
  * pool: entries before (current_pool), merge result pool, compose result skill
    -> entries added / removed / kept between rounds; entry identity via title
  * gate: rescues / regressions / net
  * promotion: accepted and committed

Proof chain per model:
  training trail -> distilled experience -> pool change -> skill clause -> final behaviour
"""
from __future__ import annotations
import json, re, sqlite3, hashlib, collections
from pathlib import Path

LUNWEN = Path('/data/zhuldz/lunwen')
OUT = Path('/data/zhuldz/lunwen/outputs/appsplus_final_20261230')
FLASH = LUNWEN / 'outputs/flash_appsplus_c0_20261227'
GLM_A0FIX = LUNWEN / 'for_review/review_glm52_appsplus_complete_20261229/raw/evolver/stage5_a2_main_v1/A0fix'
GLM_AR1 = LUNWEN / 'for_review/review_glm52_appsplus_complete_20261229/raw/ar1/weekend_20261226_appsplus'


def clause_sha(text):
    """parse_skill-style digest as used inside journals (sha256 of normalized clause tuple).
    Use the same helper the runners used when available; else approximate with raw sha."""
    try:
        import sys
        sys.path.insert(0, str(FLASH / 'code'))
        import fc_engine as E
        return E.R.parse_skill(text).sha256
    except Exception:
        return hashlib.sha256(text.encode()).hexdigest()


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pool_entries(text):
    """Split a pool text into entries keyed by title (first line after [Gn].)."""
    if not text:
        return {}
    parts = re.split(r'(?=\[G\d+\]\.\s)', text)
    out = {}
    for p in parts:
        if not re.match(r'\s*\[G\d+\]\.', p):
            continue
        m = re.match(r'\s*\[G\d+\]\.\s*(.*?)(?:\n|$)', p)
        title = m.group(1).strip() if m else p[:60]
        out[title] = p.strip()
    return out


def pool_entries_long(text):
    """Second pass: entries can start on their own line and have body; capture full block."""
    if not text:
        return {}
    idx = [m.start() for m in re.finditer(r'(?m)^\[G\d+\]\.\s', text)]
    idx.append(len(text))
    out = {}
    for a, b in zip(idx, idx[1:]):
        blk = text[a:b].strip()
        m = re.match(r'\[G\d+\]\.\s*(.*?)(?:\n|$)', blk)
        title = m.group(1).strip() if m else blk[:60]
        out[title] = blk
    return out


def spread(t):
    """Recursive: if pool_ops have no top-level [G..], search inside; else count."""
    return t.count('[G')


# --------------------------------------------------------------------------- Flash
def flash_lineage():
    r = json.loads((FLASH / 'evolve/rounds.json').read_text())
    con = sqlite3.connect(f'file:{FLASH}/state/ledger_EVO.sqlite?mode=ro', uri=True)
    out = {'model': 'DeepSeek-V4-Flash', 'rounds': []}
    prev_pool = None
    for x in r:
        rnd = x['round']
        pool_txt = x['pool_ops'][0]['legacy_text'] if x.get('pool_ops') else (x.get('pool') or '')
        ents = pool_entries_long(pool_txt)
        # distill ops for this round from ledger artifacts
        arts = con.execute("select value from artifacts where id like ?", (f'{rnd}/distill/%',)).fetchall()
        ops = []
        for (v,) in arts:
            d = json.loads(v)
            for o in d.get('ops', []):
                t = o.get('legacy_text', '')
                m = re.match(r'\s*\[G\d+\]\.\s*(.*?)(?:\n|$)', t)
                ops.append((m.group(1).strip() if m else t[:60], t))
        titles = [t for t, _ in ops]
        rec = {
            'round': rnd,
            'parent_sha256': x.get('parent_sha256'), 'candidate_sha256': x.get('candidate_sha256'),
            'committed_sha256': x.get('committed_sha256'),
            'accepted': x.get('accepted'), 'net': x.get('net'), 'best': x.get('best'),
            'rescues': x.get('rescues'), 'true_regressions': x.get('true_regressions'),
            'skill_len': len(x.get('skill', '')), 'candidate_skill_len': len(x.get('candidate_skill', '')),
            'pool_len': len(pool_txt), 'pool_entries': len(ents),
            'merge_meta': x.get('merge_meta'), 'compose_meta': x.get('compose_meta'),
            'n_items': len(x.get('items', [])),
            'n_items_parent_fail': sum(1 for i in x.get('items', []) if i.get('parent_hard') == 0),
            'n_items_with_rescue': sum(1 for i in x.get('items', []) if i.get('candidate_rescues')),
            'distill_ops': len(ops), 'distill_distinct_titles': len(set(titles)),
            'distill_top_titles': collections.Counter(titles).most_common(8),
            'pool_titles': sorted(ents),
        }
        if prev_pool is not None:
            prev = prev_pool; cur = ents
            rec['pool_diff_vs_prev'] = {
                'added': sorted(set(cur) - set(prev)), 'removed': sorted(set(prev) - set(cur)), 'kept': sorted(set(prev) & set(cur)),
                'changed_text': sorted(k for k in (set(prev) & set(cur)) if prev[k] != cur[k]),
            }
        out['rounds'].append(rec)
        prev_pool = ents
    con.close()
    return out


# --------------------------------------------------------------------------- GLM A0fix
def glm_lineage():
    r = json.loads((GLM_A0FIX / 'rounds.json').read_text())
    con = sqlite3.connect(f'file:{GLM_A0FIX}/journal.sqlite?mode=ro', uri=True)
    tabs = [t[0] for t in con.execute("select name from sqlite_master where type='table'")]
    out = {'model': 'GLM-5.2', 'journal_tables': tabs, 'rounds': []}
    print('GLM journal tables:', tabs)
    out['_con_close'] = None
    prev = None
    for x in r:
        rnd = x['round']
        pool_txt = x['pool_ops'][0]['legacy_text'] if x.get('pool_ops') else (x.get('pool') or '')
        ents = pool_entries_long(pool_txt)
        # distill ops for this round from journal artifacts (same layout as Flash)
        ops = []
        try:
            arts = con.execute("select value from artifacts where id like ?", (f'{rnd}/distill/%',)).fetchall()
            for (v,) in arts:
                d = json.loads(v)
                for o in d.get('ops', []):
                    t = o.get('legacy_text', '')
                    m = re.match(r'\s*\[G\d+\]\.\s*(.*?)(?:\n|$)', t)
                    ops.append((m.group(1).strip() if m else t[:60], t))
        except Exception as e:
            out['journal_err'] = repr(e)
        titles = [t for t, _ in ops]
        _sk = x.get('skill', '')
        _sk_txt = ''.join(c.get('text', '') for c in _sk) if isinstance(_sk, list) else _sk
        _cand = x.get('candidate_skill', '')
        _cand_txt = _cand if isinstance(_cand, str) else ''.join(c.get('text', '') for c in _cand)
        rec = {
            'round': rnd, 'parent_sha256': x.get('parent_sha256'),
            'candidate_sha256': x.get('candidate_sha256'), 'committed_sha256': x.get('committed_sha256'),
            'accepted': x.get('accepted'), 'net': x.get('net'), 'best': x.get('best'),
            'rescues': x.get('rescues'), 'true_regressions': x.get('true_regressions'),
            'skill_len': len(_sk_txt), 'candidate_skill_len': len(_cand_txt),
            'skill_clauses': len(_sk) if isinstance(_sk, list) else None,
            'pool_len': len(pool_txt), 'pool_entries': len(ents),
            'merge_meta': x.get('merge_meta'), 'compose_meta': x.get('compose_meta'),
            'n_items': len(x.get('items', [])),
            'n_items_parent_fail': sum(1 for i in x.get('items', []) if i.get('parent_hard') == 0),
            'n_items_with_rescue': sum(1 for i in x.get('items', []) if i.get('candidate_rescues')),
            'distill_ops': len(ops), 'distill_distinct_titles': len(set(titles)),
            'distill_top_titles': collections.Counter(titles).most_common(8),
            'pool_titles': sorted(ents),
        }
        if prev is not None:
            rec['pool_diff_vs_prev'] = {
                'added': sorted(set(ents) - set(prev)), 'removed': sorted(set(prev) - set(ents)),
                'kept': sorted(set(prev) & set(ents)),
                'changed_text': sorted(k for k in (set(prev) & set(ents)) if prev[k] != ents[k]),
            }
        out['rounds'].append(rec)
        prev = ents
    con.close()
    return out


if __name__ == '__main__':
    fl = flash_lineage()
    gl = glm_lineage()
    (OUT / 'lineage_flash.json').write_text(json.dumps(fl, ensure_ascii=False, indent=1))
    (OUT / 'lineage_glm.json').write_text(json.dumps(gl, ensure_ascii=False, indent=1))
    for name, d in (('FLASH', fl), ('GLM', gl)):
        print('===', name)
        for x in d['rounds']:
            print(' round', x['round'], 'acc', x['accepted'], 'net', x['net'], 'pool_entries', x['pool_entries'], 'pool_len', x['pool_len'],
                  'distill_ops' , x.get('distill_ops'), 'items', x['n_items'])
            if x.get('pool_diff_vs_prev'):
                print('   diff: added', len(x['pool_diff_vs_prev']['added']), 'removed', len(x['pool_diff_vs_prev']['removed']),
                      'kept', len(x['pool_diff_vs_prev']['kept']), 'changed', len(x['pool_diff_vs_prev']['changed_text']))

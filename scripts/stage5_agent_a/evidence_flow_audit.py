"""Evidence-flow audit for Stage 5 A0 (GLM-5.2) — 0 API.

Traces every distilled "operation" from a Train qid through:
  distill -> merge input -> merge final pool -> composed candidate -> committed skill
and reports where concrete, executable operations get abstracted away.

Reads:
  outputs/stage5_formal_20261219/A0/journal.sqlite   (calls / artifacts / meta)
  outputs/stage5_formal_20261219/A0/rounds.json      (items, pool, gate, skill)
Writes:
  outputs/stage5_agent_a/evidence_flow_audit.json
  outputs/stage5_agent_a/evidence_flow_audit.md
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A0_DIR = ROOT / 'outputs/stage5_formal_20261219/A0'
OUT_DIR = ROOT / 'outputs/stage5_agent_a'

ITEM_RE = re.compile(r'(?m)^\[G(\d+)\]\.\s*(.*)$')
FIELD_RE = re.compile(r'\*\*(When to apply|What to do|Example|Why it works)\*\*:\s*(.*?)(?=\n\*\*|\n// General:|\n\[G\d+\]\.|\Z)',
                      re.S)


def parse_items(text: str) -> list[dict]:
    """Parse `[G#]. Title ... **field**: ...` blocks into dicts."""
    items = []
    marks = list(ITEM_RE.finditer(text))
    for i, m in enumerate(marks):
        start = m.end()
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        seg = text[start:end]
        fields = {k: v.strip() for k, v in FIELD_RE.findall(seg)}
        gen = re.search(r'//\s*General:\s*(.*)', seg)
        items.append({
            'g': m.group(1),
            'title': m.group(2).strip(),
            'when': fields.get('When to apply', ''),
            'what': fields.get('What to do', ''),
            'example': fields.get('Example', ''),
            'why': fields.get('Why it works', ''),
            'general': gen.group(1).strip() if gen else '',
            'raw': seg[:4000],
        })
    return items


# --- "concrete operation" heuristics -------------------------------------------------
# An item is concrete if it names a concrete code-level construct/instruction that a
# solver can execute: backticked code, a specific operator/symbol, a named data
# structure / algorithm, or an explicit imperative with a condition.
CONCRETE_PATTERNS = [
    r'`[^`]{1,80}`',                      # backticked code / operator / literal
    r'\b(range\(|input\(|print\(|sys\.|len\(|set\(|dict\(|list\(|int\(|str\()',
    r'(<=|>=|<|>|\+|-|\*|%|==|!=)',        # operator mention
    r'\b(stack|queue|heap|deque|dp|prefix|suffix|binary search|two pointer|greedy|monotonic)\b',
    r'\b(exactly|at most|at least|if|when)\b[^.]*\b(must|should|check|verify|apply|use|store|maintain|track)\b',
]


def concreteness(item: dict) -> dict:
    what = item['what'] + ' ' + item['example']
    hits = [p for p in CONCRETE_PATTERNS if re.search(p, what, re.I)]
    # strongest signal: backticked code fragments or explicit operator names
    code_hits = re.findall(r'`[^`]{1,60}`', what)
    return {'has_backtick': bool(code_hits), 'n_backtick': len(code_hits),
            'pattern_hits': len(hits), 'concrete': bool(code_hits or hits)}


def norm(s: str) -> str:
    s = re.sub(r'\s+', ' ', s.lower())
    s = re.sub(r'[^a-z0-9 ]', ' ', s)
    return ' '.join(s.split())


def bigrams(s: str) -> set[str]:
    w = norm(s).split()
    return {' '.join(w[i:i + 2]) for i in range(len(w) - 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(A0_DIR / 'journal.sqlite')
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    rounds = json.loads((A0_DIR / 'rounds.json').read_text())
    manifest = json.loads(cur.execute("select v from meta where k='manifest'").fetchone()[0])
    call_rows = cur.execute("select id, request, response from calls").fetchall()
    calls = {}
    for r in call_rows:
        req = json.loads(r['request'])
        resp = json.loads(r['response'])
        calls[r['id']] = {'req': req, 'resp': resp}

    # --- per-round training outcomes -------------------------------------------------
    # Items in rounds.json carry qid, parent_state, parent_hard, candidate_rescues,
    # n_candidates_real. Slots are 0..3.
    items_by_round = {i: {str(x['qid']): x for x in r['items']} for i, r in enumerate(rounds, 1)}

    # Per-round pool parse
    pool_items = {i: parse_items(r['pool']) for i, r in enumerate(rounds, 1)}
    committed_skill = {i: ''.join(c['text'] for c in r['skill']) for i, r in enumerate(rounds, 1)}

    # distill artifacts: round -> qid -> parsed items
    distill = defaultdict(dict)
    for (aid, val) in cur.execute("select id, value from artifacts where id like '%/distill/%'"):
        parts = aid.split('/')
        rnd, qid = int(parts[0]), parts[1]
        v = json.loads(val)
        t = v.get('legacy_text', '')
        m = re.search(r'<Experiences>(.*?)</Experiences>', t, re.S)
        body = m.group(1) if m else t
        distill[rnd][qid] = parse_items(body)

    # --- step 1: what did distillation actually see? ---------------------------------
    # For each qid in a round, the distill request contains ranked rollouts (4 variants).
    # Check whether the 4 variants were actually different and how many had positive delta.
    distill_stats = {}
    for rnd in (1, 2):
        stats = Counter()
        for qid, its in distill[rnd].items():
            n = len(its)
            conc = sum(1 for it in its if concreteness(it)['concrete'])
            stats['items'] += n
            stats['concrete'] += conc
            stats['qids'] += 1
        # request-level: how many rollouts had delta>0
        dpos = 0; dzero = 0
        for cid, c in calls.items():
            p = cid.split('/')
            if len(p) >= 5 and p[0] == 'A0' and int(p[1]) == rnd and p[2] == 'distill':
                pok = c ['key'] if False else None
        distill_stats[rnd] = stats

    # Better: parse the distill request prompt text for delta values directly
    for rnd in (1, 2):
        vals = []
        for cid, c in calls.items():
            p = cid.split('/')
            if p[0] == 'A0' and int(p[1]) == rnd and p[2] == 'distill':
                u = c['req']['body']['messages'][1]['content']
                ds = re.findall(r'### Rollout \d+ \(delta=([+-]?\d+\.\d+), pass=([\d.]+)\)', u)
                vals.extend([float(a) for a, _ in ds])
        distill_stats[rnd]['rollout_delta_pos'] = sum(1 for v in vals if v > 0)
        distill_stats[rnd]['rollout_delta_zero'] = sum(1 for v in vals if v == 0)
        distill_stats[rnd]['rollout_n'] = len(vals)

    # --- step 2: merge input vs merge output -----------------------------------------
    merge_info = {}
    for rnd in (1, 2):
        # merge calls: base and #c2 (retry)
        mcalls = {cid: c for cid, c in calls.items()
                  if cid.startswith(f'A0/{rnd}/merge/')}
        info = {}
        for cid, c in mcalls.items():
            txt = c['resp'].get('content', '')
            m = re.search(r'<Experiences>(.*?)</Experiences>', txt, re.S)
            extracted = m.group(1) if m else txt
            info[cid.split('/')[-1] if cid.endswith('c2') else 'base'] = {
                'finish': c['resp'].get('finish_reason'),
                'content_len': len(txt),
                'has_close_tag': bool(m),
                'n_tags': len(ITEM_RE.findall(txt)),
                'extracted_len': len(extracted),
                'extracted_items': len(pipe_items) if (pipe_items := parse_items(extracted)) else 0,
            }
        merge_info[rnd] = info

    # pool items after merge: r1 pool (end of round 1) applied to r2
    # Check: does round1 pool == round2 merge output (extracted from #c2)?
    r1_pool_txt = rounds[0]['pool']
    r2_pool_txt = rounds[1]['pool']

    # --- step 3: pool -> composed candidate -------------------------------------------
    composed = {}
    for rnd in (1, 2):
        cands = []
        for cid, c in calls.items():
            p = cid.split('/')
            if p[0] == 'A0' and int(p[1]) == rnd and p[2] == 'compose':
                cands.append({'len': len(c['resp'].get('content', '')),
                              'finish': c['resp'].get('finish_reason')})
        composed[rnd] = cands

    # candidate skill texts from compose
    cand_skill = {}
    for rnd in (1, 2):
        for cid, c in calls.items():
            p = cid.split('/')
            if p[0] == 'A0' and int(p[1]) == rnd and p[2] == 'compose':
                cand_skill[rnd] = c['resp'].get('content', '')

    # --- step 4: which candidate items survive into the composed skill text? ----------
    def coverage(items, skill_text):
        n = norm(skill_text)
        out = []
        for it in items:
            bg = bigrams(it['what'] + ' ' + it['why'])
            hit = sum(1 for b in bg if b in n)
            out.append({'title': it['title'], 'frac_bigrams_in_skill': hit / max(1, len(bg)),
                        'title_in_skill': norm(it['title'])[:20] in n})
        return out

    cov = {}
    for rnd in (1, 2):
        # pool items used in compose of this round: round 1 used '' pool; round 2 used r1 pool
        # Actually round 2 compose used pool after round1 merge = rounds[0]['pool']
        used_pool = '' if rnd == 1 else rounds[0]['pool']
        used_items = parse_items(used_pool)
        skill = cand_skill.get(rnd, '')
        cov[rnd] = {
            'used_pool_items': len(used_items),
            'composed_len': len(skill),
            'coverage': coverage(used_items, skill),
        }

    # --- step 5: abstract vs concrete ratio through stages -----------------------------
    stage_concrete = {}
    for rnd in (1, 2):
        its = [x for q in distill[rnd].values() for x in q]
        stage_concrete[f'r{rnd}_distill'] = {
            'n': len(its), 'concrete': sum(1 for x in its if concreteness(x)['concrete'])}
    for rnd in (1, 2):
        its = pool_items[rnd]
        stage_concrete[f'r{rnd}_pool'] = {
            'n': len(its), 'concrete': sum(1 for x in its if concreteness(x)['concrete'])}
    # committed skill sections
    comm_conc = 0; comm_n = 0
    for rnd in (1, 2):
        secs = re.split(r'(?m)(?=^## )', committed_skill[rnd])
        comm_n = len(secs)
        comm_conc = sum(1 for s in secs if re.search(r'`[^`]{1,60}`', s))

    # --- step 6: the "extraction -> pool" fate of concrete items ----------------------
    # For every distilled item with concrete example/code, check whether its distinctive
    # bigrams appear anywhere in the pool or committed skill.
    fate = []
    pool_all = rounds[0]['pool'] + '\n' + rounds[1]['pool']
    final_skill = committed_skill[1]
    for rnd in (1, 2):
        for qid, its in distill[rnd].items():
            for it in its:
                c = concreteness(it)
                if not c['concrete']:
                    continue
                ex = it['example']
                bg = bigrams(ex[:400])
                in_pool = sum(1 for b in bg if b in norm(pool_all))
                in_skill = sum(1 for b in bg if b in norm(final_skill))
                fate.append({
                    'round': rnd, 'qid': qid, 'title': it['title'],
                    'n_backtick': c['n_backtick'],
                    'example_bigrams_in_pool': in_pool,
                    'example_bigrams_in_skill': in_skill,
                    'example_frac_pool': round(in_pool / max(1, len(bg)), 3),
                    'example_frac_skill': round(in_skill / max(1, len(bg)), 3),
                    'example_head': ex[:160],
                })

    # --- step 7: the "generalization filter" evidence --------------------------------
    # Count items whose title/what explicitly says "general"/"all problems" vs concrete.
    gwords = re.compile(r'\b(general|universal|any (algorithmic )?problem|virtually all|across all)\b', re.I)
    gen_count = 0
    for rnd in (1, 2):
        for q in pool_items[rnd]:
            if gwords.search(q['general'] or '') or gwords.search(q['when'] or ''):
                gen_count += 1

    # --- assemble report --------------------------------------------------------------
    report = {
        'arm': 'A0', 'rounds': len(rounds),
        'round_summary': [
            {'round': i + 1, 'accepted': r['accepted'], 'net': r['net'],
             'rescues': r['rescues'], 'true_regressions': r['true_regressions'],
             'best': r['best'], 'n_items': len(r['items']),
             'parent_states': dict(Counter(x['parent_state'] for x in r['items'])),
             'rescue_slots': sum(len(x['candidate_rescues']) for x in r['items']),
             'q_with_rescue': sum(1 for x in r['items'] if x['candidate_rescues']),
             'committed_sha': r['committed_sha256'][:12]}
            for i, r in enumerate(rounds)],
        'distill': {str(k): v for k, v in distill_stats.items()},
        'merge': {str(k): v for k, v in merge_info.items()},
        'pool_equal_round1_round2': r1_pool_txt == r2_pool_txt,
        'composed': {str(k): v for k, v in composed.items()},
        'coverage': {str(k): v for k, v in cov.items()},
        'stage_concrete': stage_concrete,
        'committed_sections': {'n': comm_n, 'n_with_code': comm_conc},
        'concrete_item_fate': fate,
        'pool_generality_words': gen_count,
    }
    (OUT_DIR / 'evidence_flow_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))

    # compact markdown
    md = ['# A0 evidence-flow audit', '']
    md.append('## Round summary')
    for r in report['round_summary']:
        md.append(f"- R{r['round']}: accepted={r['accepted']} net={r['net']} rescues={r['rescues']} "
                  f"regressions={r['true_regressions']} items={r['n_items']} states={r['parent_states']} "
                  f"rescue_slots={r['rescue_slots']} q_with_rescue={r['q_with_rescue']}")
    md.append('')
    md.append('## Merge call (truncation + extraction)')
    for rnd, info in report['merge'].items():
        for k, v in info.items():
            md.append(f"- R{rnd} {k}: {v}")
    md.append('')
    md.append(f"pool R1 == R2 text: {report['pool_equal_round1_round2']}")
    md.append('')
    md.append('## Stage concrete ratio')
    for k, v in report['stage_concrete'].items():
        md.append(f"- {k}: {v['concrete']}/{v['n']} concrete")
    md.append('')
    md.append('## Composed coverage')
    for rnd, c in report['coverage'].items():
        md.append(f"- R{rnd}: pool_items={c['used_pool_items']} composed_len={c['composed_len']}")
        for cov in c['coverage']:
            md.append(f"   - {cov['title'][:60]}: bigram_frac={cov['frac_bigrams_in_skill']:.2f} title_in_skill={cov['title_in_skill']}")
    md.append('')
    md.append('## Concrete items fate (top examples)')
    sf = sorted(report['concrete_item_fate'], key=lambda x: -x['example_frac_pool'])[:15]
    for f in sf:
        md.append(f"- r{f['round']} q{f['qid']} [{f['title'][:50]}] frac_pool={f['example_frac_pool']} "
                  f"frac_skill={f['example_frac_skill']} ex={f['example_head'][:90]!r}")
    (OUT_DIR / 'evidence_flow_audit.md').write_text('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()

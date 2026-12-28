"""Stage 5 A2: operational-knowledge evolver on the A0 skeleton (GLM-5.2, stdin/stdout).

Inherits the whole A0 self-evolution loop (G=4 rewrites with per-slot temperatures, per-qid
distill, round-level merge, full-text compose, gate-net accept with short-tie rule, pool
carried across rounds, real parent chain).  Exactly ONE thing is switched: the knowledge
selection strategy (distill target + merge/keep standard).  Everything is behind an
explicit switch so later ablations are single-flag toggles:

    --distill {legacy, operational}   legacy = A0's <Experiences> template; operational = A2
    --merge   {legacy, operational}   legacy = A0 CROSS_PROBLEM_MERGE_TEMPLATE; operational = A2
    --pool-max N                      pool capacity (A0 = 12)
    --compose {legacy-v2, operational} full-text composer (default legacy-v2 == A0's composer)
    --rounds N --train-n N --g N      schedule (defaults == A0: 2 rounds x 70 x 4)

A2 'operational' mode: knowledge items keep concrete, reusable operations
(algorithm / data-structure / problem-family / short pseudocode / decision condition),
are allowed to be domain-narrow as long as they are checkable; merge keeps distinct
operations separate (only merge same trigger AND same behaviour); nothing is dropped for
being "problem-specific".

Journal: own output dir (outputs/stage5_a2_<tag>/<arm>), own run_id.  Resumes from the
journal exactly like v3 (round cached in `rounds` table; committed parent chain checked).
Usage: python scripts/stage5_a2_run.py <arm> [options]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, '/data/zhuldz/skillopt')

import stage5_run as R  # noqa: E402
import stage5_prod_v2 as V2  # noqa: E402
import stage5_appsplus_prod as P  # noqa: E402
import stage5_live as L  # noqa: E402
import stage5_os_sandbox as S  # noqa: E402

VERSION = 'stage5-a2-operational-v1'
HIST_TRAIN_CACHE = ROOT / 'outputs/rq3/glm-5.2-s0-thinkingoff_20261206/train_s0_cache.json'
HIST_VAL_RUN = ROOT / 'outputs/rq3/xmodel_evolver_glm_netgate_20261206/run_20261207_012501'

DISTILL_CAP = 2500     # A0 was 1500 (often truncated in structure); operational needs room
MERGE_CAP = 8192       # same as A1 (A0's 2000 truncated the 12-item pool)
COMPOSE_CAP = 8192     # A0 was 4096
DISTILL_TMP, MERGE_TMP, COMPOSE_TMP = 0.3, 0.3, 0.3
ROLE_CAPS = {'rewrite': (4096, None), 'train': (16384, 0.), 'parent': (16384, 0.),
             'gate': (16384, 0.), 'distill': (DISTILL_CAP, DISTILL_TMP),
             'merge': (MERGE_CAP, MERGE_TMP), 'compose': (COMPOSE_CAP, COMPOSE_TMP),
             'select': (1024, 0.3), 'audit': (16384, 0.)}
TEMP = (.7, .8, .9, .7)


# --------------------------------------------------------------------------- A2 prompts
DISTILL_SYSTEM_OP = ('You are an expert competitive-programming coach distilling REUSABLE OPERATIONS '
                     'from a comparison of a parent skill and its variants on the same task.')

DISTILL_USER_OP = """A parent system prompt and several variants were run on the SAME coding task (results below).
Your job: compare the programs/skills produced and write down the OPERATIONAL knowledge that explains
which observable decision changed behaviour.

## Problem
{problem}

## Parent skill result
{parent_summary}

## Variants (same task, ranked best -> worst by pass rate)
{variant_summaries}

## What to write
Return a JSON list of at most 3 operations. Each operation:
  {{"when": "the concrete situation/condition under which this applies",
    "do": "the specific action to take - an algorithm, data structure, problem family, short pseudocode,
           or an explicit decision rule a solver could follow",
    "example": "a short concrete example or snippet of what to write in the system prompt",
    "avoid": "the observed wrong behaviour this replaces (if any)"}}

Rules:
- Keep the concrete decision that made a difference; you may use algorithm names, data structures,
  problem families and short pseudocode.
- A rule that only helps one clearly delimited problem family is fine and worth keeping.
- Only merge two items when they are the same operation under the same condition.
- When a counterexample appears, narrow the rule's scope; if evidence is thin, say so.
- Remove task ids, answer values, accidental constants, and details only true for this task.
- If nothing in the comparison supports a concrete operation, return [].

Variants:
{variant_summaries}
"""

MERGE_SYSTEM_OP = ('You are maintaining a pool of reusable, concrete competitive-programming operations '
                   'extracted from real failed-then-improved attempts.')

MERGE_USER_OP = """## Current pool (keep these unless superseded)
{current_pool}

## New candidate operations (from {num_problems} tasks this round)
{candidate_experiences}

## Task
Produce the merged pool. Rules:
1. KEEP concrete operations with their condition (when/do/example/avoid). Do not rewrite them into
   generic advice. Do not drop an item just because it is narrow or mentions an algorithm/data structure.
2. MERGE only items describing the SAME operation under the SAME trigger condition. Distinct
   operations under the same trigger stay separate.
3. When two items conflict, keep the one supported by the better evidence and record the scope;
   if evidence is insufficient keep both and mark the uncertain one.
4. Remove task ids, answer values, accidental constants, and details only true for the original task.
5. Output at most {max_experiences} operations, most transferable first.

Output a JSON list of objects {{"when","do","example","avoid"}}.
"""

COMPOSE_SYSTEM_OP = ('You are an expert System Prompt Engineer. Rewrite the current system prompt into a '
                     'complete skill that embeds the operational knowledge below.')

COMPOSE_USER_OP = """Rewrite the CURRENT system prompt into a complete, standalone skill that embeds the
reusable operations below. Keep everything that already works; add the operations in the form of concrete,
actionable guidance (algorithm / data structure / condition -> action). Delete or replace statements that
conflict with a better-supported operation. You may modify, replace, add sections or delete conflicting
lines. Output ONLY the complete skill text, no commentary.

## CURRENT SYSTEM PROMPT
{skill}

## REUSABLE OPERATIONS
{operations}

## YOUR OUTPUT
"""


def parse_ops(text: str) -> list[dict]:
    """Parse a JSON list of {when, do|action|what, example, avoid} ops; tolerant of fences."""
    t = V2.strip_json_fence(text)
    try:
        arr = json.loads(t)
    except Exception:
        # find the outermost JSON array
        m = re.search(r'\[.*\]', t, re.S)
        if not m:
            return []
        try:
            arr = json.loads(m.group(0))
        except Exception:
            return []
    if not isinstance(arr, list):
        return []
    out = []
    for x in arr:
        if not isinstance(x, dict):
            continue
        when = str(x.get('when') or x.get('trigger') or '').strip()
        do = str(x.get('do') or x.get('action') or x.get('what') or x.get('recipe') or '').strip()
        if not when or not do:
            continue
        out.append({'when': when, 'do': do,
                    'example': str(x.get('example') or '').strip(),
                    'avoid': str(x.get('avoid') or x.get('replaces') or '').strip()})
    return out


def render_ops(ops: list[dict]) -> str:
    parts = []
    for i, o in enumerate(ops):
        parts.append(f"[G{i}]. {o['when']}\n**Do**: {o['do']}\n"
                     f"**Example**: {o.get('example', '')}\n"
                     f"**Avoid**: {o.get('avoid', '')}")
    return '\n\n'.join(parts)


def serialise_ops(ops: list[dict]) -> str:
    return json.dumps(ops, ensure_ascii=False)


def valid_ops(items) -> list[dict]:
    return [o for o in items if isinstance(o, dict) and str(o.get('when', '')).strip()
            and str(o.get('do', '')).strip()]


def pool_format(pool_text: str) -> str:
    ps = parse_ops(pool_text)
    if ps:
        return 'ops'
    return 'legacy' if pool_text.strip() else 'empty'


def pool_to_prompt_text(pool_text: str) -> str:
    """The experience text handed to the per-qid rewriter prompt (matches A0: pool string)."""
    if not pool_text.strip():
        return ''
    if pool_format(pool_text) == 'legacy':
        return pool_text
    return render_ops(parse_ops(pool_text))


# ------------------------------------------------------------------ legacy (A0) prompts
LEGACY_DISTILL_SYSTEM = 'You are an expert in prompt engineering for code generation.'


def _variants_text(variants, max_each=900):
    ranked = sorted(variants, key=lambda v: v['delta'], reverse=True)
    out = []
    for i, v in enumerate(ranked):
        out.append(f"### Variant {i+1} slot={v['slot']} hard={v['hard']} pass={v['pass']:.2f} "
                   f"delta={v['delta']:+.2f}\nreason: {str(v.get('reason', ''))[:200]}\n"
                   f"<skill>\n{v['skill'][:max_each]}\n</skill>")
    return '\n\n'.join(out)


def _parent_text(p):
    return (f"hard={p.get('hard')} pass={p.get('soft')}\nreason: {str(p.get('reason', ''))[:400]}\n"
            f"<code>\n{str(p.get('code', ''))[:1500]}\n</code>")


# ---------------------------------------------------------------------------- evaluator
def evaluator(item, content):
    r = S.evaluate_isolated(content, item['test_code'])
    return {'hard': None if r.infra else r.hard, 'soft': r.soft, 'reason': r.fail_reason or r.error_type,
            'infra': r.infra}


def training_order(fail_qids, rounds, train_n):
    import random
    rng = random.Random(42)
    pool = sorted(fail_qids, key=int)
    rng.shuffle(pool)
    order = pool * ((rounds * train_n) // len(pool) + 2)
    return [order[i * train_n:(i + 1) * train_n] for i in range(rounds)]


_T = [None]
_JLOCK = threading.Lock()


def call_role(j, transport, m, rnd, role, qid, parent, system, user, slot=None, cap_override=None,
              key_suffix=''):
    cap, temperature = ROLE_CAPS.get(role, (1024, 0.3))
    if cap_override is not None:
        cap = cap_override
    if role == 'rewrite':
        temperature = TEMP[slot]
    body = {'model': m['model'], 'chat_template_kwargs': {'enable_thinking': False},
            'stream': True, 'temperature': temperature, 'max_tokens': cap,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    key = f'{m["arm"]}/{rnd}/{role}/{qid}/{slot if slot is not None else "-"}{key_suffix}'
    payload = {'route': m['route'], 'role': role, 'qid': qid, 'round': rnd, 'slot': slot,
               'parent_sha256': parent, 'prompt_skill_sha256': R.digest(system), 'attempt': 1, 'body': body}
    out = j.call(key, payload, transport)
    if not out.get('infra') and out.get('model') not in m['response_models']:
        raise SystemicStop(f'missing or mismatched model echo: {key}')
    return out


def call_with_retry(j, transport, m, rnd, role, qid, parent, system, user, slot=None, cap_override=None,
                    max_cap=8192, retries=2):
    """Truncation retry: finish_reason=length -> retry once with doubled cap; transient infra -> retry."""
    cap = cap_override if cap_override is not None else ROLE_CAPS[role][0]
    r = call_role(j, transport, m, rnd, role, qid, parent, system, user, slot, None)
    if r.get('infra'):
        return r
    if r.get('finish_reason') == 'length' and cap < max_cap:
        r = call_role(j, transport, m, rnd, role, qid, parent, system, user, slot,
                      min(cap * 2, max_cap), key_suffix='#c2')
    return r


class SystemicStop(RuntimeError):
    pass


class SafeJournal(R.Journal):
    """Journal wrapper: DB accesses serialised on a lock, network transport concurrent.

    R.Journal.call() does (select/insert reserved) -> transport -> (update receipt) on one
    shared sqlite connection.  sqlite3 connections are not thread-safe, so we split the
    same steps across a per-instance lock and only hold it for the DB work.
    """

    def __init__(self, path, manifest, crash):
        import sqlite3 as _sq
        self.crash = crash
        self.db_path = path
        self.db = _sq.connect(path, isolation_level=None, check_same_thread=False)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY, request TEXT NOT NULL,
            response TEXT, status TEXT NOT NULL, reserved_tokens INTEGER NOT NULL);
          CREATE TABLE IF NOT EXISTS rounds(round INTEGER PRIMARY KEY, value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS artifacts(id TEXT PRIMARY KEY, value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS round_stamps(round INTEGER PRIMARY KEY, ts TEXT NOT NULL);
        """)
        old = self.db.execute('SELECT v FROM meta WHERE k="manifest"').fetchone()
        text = R.canonical(manifest)
        if old is None:
            self.db.execute('INSERT INTO meta VALUES(?,?)', ('manifest', text))
        elif old[0] != text:
            self.db.close()
            raise R.StopRun('cannot resume with changed manifest')
        self.manifest = manifest
        self.lock = threading.RLock()

    def _db(self, fn):
        with self.lock:
            return fn()

    def call(self, key, payload, transport):
        encoded = R.canonical(payload)
        with self.lock:
            row = self.db.execute('SELECT request,response,status FROM calls WHERE id=?', (key,)).fetchone()
            if row:
                if row[0] != encoded:
                    raise R.StopRun(f'request identity drift: {key}')
                if row[2] == 'reserved':
                    dec = self._manual_decision(key)
                    if dec is None:
                        raise R.StopRun(f'ambiguous request {key}: charged once, no automatic replay')
                    if dec['decision'] == 'abort':
                        raise R.StopRun(f'manual abort for {key}')
                    if dec['decision'] == 'replay' and dec.get('status') == 'voided':
                        row = (encoded, None, 'voided')
                    elif dec['decision'] == 'accept_infra':
                        r = self.db.execute('SELECT response FROM calls WHERE id=?', (key,)).fetchone()
                        return json.loads(r[0])
                    else:
                        raise R.StopRun('manual decision state invalid for {key}')
                if row[2] == 'voided':
                    return self._reissue(key, payload, transport)
                return json.loads(row[1])
            if self.spent >= self.manifest['max_attempts']:
                raise R.StopRun('attempt cap reached')
            reserved = len(encoded.encode()) + self.manifest['framing_reserve'] + payload['body']['max_tokens']
            total = self.db.execute('SELECT coalesce(sum(reserved_tokens),0) FROM calls').fetchone()[0]
            if total + reserved > self.manifest['max_reserved_tokens']:
                raise R.StopRun('reserved-token cap reached')
            self.db.execute('INSERT INTO calls VALUES(?,?,NULL,?,?)', (key, encoded, 'reserved', reserved))
        try:
            response = transport(key, json.loads(encoded))
        except R.RemoteFailure as e:
            response = {'infra': str(e), 'model': None, 'finish_reason': None, 'usage': None}
        if not isinstance(response, dict):
            raise R.StopRun('invalid transport receipt')
        recorded = R.canonical(response)
        with self.lock:
            self.db.execute('UPDATE calls SET response=?,status=? WHERE id=?', (recorded, 'receipt', key))
        return json.loads(recorded)


def solve(j, transport, evaluator_fn, m, rnd, role, item, text, parent_hash, slot=None):
    section = f'## Skill\n{text.strip()}\n\n' if text.strip() else ''
    response = call_role(j, transport, m, rnd, role, str(item['id']), parent_hash,
                         m['solver_system_template'].format(skill_section=section), item['solver_user'], slot)
    if not isinstance(response.get('content'), str) or response.get('infra'):
        return {'hard': None, 'soft': 0., 'reason': 'infra', 'response': response}
    result = evaluator_fn(item, response['content'])
    if (result['hard'] not in (0, 1, None) or not 0 <= result['soft'] <= 1 or
            not isinstance(result['reason'], str)):
        raise SystemicStop('invalid judge status')
    return {**result, 'code': response['content'], 'response': response}


# ------------------------------------------------------------------------------- runner
def run_arm(arm, opts):
    OUT_ROOT = ROOT / f'outputs/stage5_a2_{opts.tag}'
    out = OUT_ROOT / arm
    out.mkdir(parents=True, exist_ok=True)
    prod = P.load_frozen_inputs()
    s0 = R.parse_skill(prod['s0'])
    train = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                            'test_repr': 'stdin/stdout', 's0_soft': 0.0} for x in prod['train']}
    hist = json.loads(HIST_TRAIN_CACHE.read_text())
    fail_pool = [q for q, v in hist.items() if q in train and v.get('agent_ok') is True and v.get('hard') == 0]
    order = training_order(fail_pool, opts.rounds, opts.train_n)
    resume_state = None
    prior_n = 0
    if opts.resume_from:
        # strict continuation: the source journal must be complete for all its rounds, and its
        # last committed skill / pool / best become our starting state.  The training order for
        # the existing prefix must be byte-identical (same seed/order function).
        src = Path(opts.resume_from) / 'journal.sqlite'
        if not src.exists():
            raise SystemicStop(f'resume source missing: {src}')
        sd = sqlite3.connect(src)
        sman = json.loads(sd.execute('select v from meta where k=?', ('manifest',)).fetchone()[0])
        srounds = [json.loads(v) for (v,) in sd.execute('select value from rounds order by round')]
        if not srounds:
            raise SystemicStop('resume source has no committed rounds')
        if sman.get('round_qids') != order[:len(srounds)]:
            raise SystemicStop('resume source training order differs from the new schedule prefix')
        last = srounds[-1]
        # incumbent = last committed skill (after its accept/reject decision)
        resume_state = {
            'from_dir': str(Path(opts.resume_from)), 'prior_rounds': len(srounds),
            'parent_sha256': last['committed_sha256'],
            'skill': last['skill'],
            'pool': last['pool'],
            'best': last['best'],
            'last_round_sha': last['round'],
            'prior_round_sha256s': [r['committed_sha256'] for r in srounds],
            'prior_candidate_sha256s': [r['candidate_sha256'] for r in srounds],
        }
        prior_n = len(srounds)
        sd.close()
    gate_rows = P.gate_rows_with_s0(prod, HIST_VAL_RUN)
    if opts.max_gate:
        gate_rows = gate_rows[:opts.max_gate]
    gate = {str(x['id']): {**x, 'solver_user': P.SOLVER_USER_TEMPLATE.format(question=x['question']),
                           'test_repr': 'stdin/stdout'} for x in gate_rows}
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    manifest = {
        'mode': 'live-glm-a2', 'paid_authorized': True, 'run_id': f'stage5-a2-{opts.tag}-{arm}',
        'arm': arm, 'model': 'glm-5.2', 'route': L.BASE_URL, 'response_models': ['glm-5.2'],
        'inputs': {'train.json': 'n/a', 'gate.json': 'n/a', 's0.md': R.hashed(prod['s0'].encode())},
        'round_qids': order, 'max_attempts': 8000, 'max_reserved_tokens': 1_500_000_000,
        'output_cap_tokens': 120_000_000, 'wall_seconds': 48 * 3600, 'framing_reserve': 1000,
        'hint_mode': 'generic', 'solver_system_template': P.SOLVER_SYSTEM_TEMPLATE,
        'role_caps': {k: v[0] for k, v in ROLE_CAPS.items()},
        'training_order': order, 'fail_pool': fail_pool, 'version': VERSION,
        'a2_opts': {'tag': opts.tag, 'distill': opts.distill, 'merge': opts.merge, 'compose': opts.compose,
                    'pool_max': opts.pool_max, 'rounds': opts.rounds, 'train_n': opts.train_n, 'g': opts.g,
                    'gate_tie_rule': 'shorter', 'gate': 'net = rescues - true_regressions'},
        'legacy_sha256': [R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
    }
    if resume_state is not None:
        manifest['resume_from'] = {k: resume_state[k] for k in
            ('from_dir', 'prior_rounds', 'parent_sha256', 'last_round_sha',
             'prior_round_sha256s', 'prior_candidate_sha256s')}
        manifest['resume_pool_sha256'] = R.hashed(resume_state['pool'].encode())
    db = out / 'journal.sqlite'
    with R.locked(db):
        fd = os.open(db, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600); os.close(fd)
        j = SafeJournal(db, manifest, lambda *a: None)
        try:
            return _run_arm(j, arm, transport, manifest, s0, train, gate, out, opts, resume_state)
        finally:
            j.db.close()


def _legacy_llm(j, transport, m, rnd_box, qid_box, parent_box):
    """A callable mirroring v3's _legacy_llm so the legacy A0 templates can run unchanged."""
    def llm(system, user, *, max_tokens, temperature, stage):
        role = stage.removeprefix('tf_')
        p = parent_box[0] if parent_box else '-'
        r = call_role(j, transport, m, rnd_box[0], role, qid_box[0], p, system, user, None,
                      cap_override=max_tokens)
        if not r.get('infra') and r.get('finish_reason') == 'length':
            r = call_role(j, transport, m, rnd_box[0], role, qid_box[0], p, system, user, None,
                          cap_override=min(max_tokens * 2, 8192), key_suffix='#c2')
        return R.get_text(r)
    return llm


A0FIX_DISTILL_TEMPLATE = """You are an expert in prompt engineering for code generation.

For the SAME coding problem, {num_rollouts} system prompts were generated and tested.
Below are the results, ranked from BEST to WORST by unit-test pass rate.

## Problem
{problem}

## Tests and failure evidence
Parent (current system prompt) on this problem: {parent_summary}

## Rollouts (sorted by quality)
{rollout_summaries}

## Task: Extract Structured Skills

Analyze the differences between HIGH-scoring and LOW-scoring prompts.
What specific prompt-writing techniques caused the score difference?

For EACH skill you extract, provide a STRUCTURED format (not a one-liner):

```
[G#]. <Title (5-10 words summarizing the tactic)>

**When to apply**: <What task characteristics trigger this skill? What signals indicate it's needed?>
**What to do**: <The specific technique — be concrete and actionable, 2-4 sentences>
**Example**: <A concrete example of what the system prompt should say or avoid saying>
**Why it works**: <What failure mode does this prevent? What does the B model tend to get wrong without this instruction?>
```

## CRITICAL: Generalization Check
For EACH skill you propose, apply this test:
- Would this skill be useful for a DIFFERENT type of coding problem (e.g., string processing vs. graph algorithms vs. class design)?
- If the skill mentions specific data structures, algorithm names, or this problem's domain — REJECT it as overfitting.
- Only keep skills about PROMPT WRITING TECHNIQUE (structure, clarity, constraint specification, error handling, output format), NOT about solving specific problems.

A good skill looks like:
```
[G0]. Explicit Function Signature Requirements

**When to apply**: When the task involves implementing a specific function whose signature (parameter names, types, return type) is given in the problem description.
**What to do**: In the system prompt, explicitly instruct the B model to match the exact function signature including parameter names, types, and return annotation. List the required signature verbatim as a constraint.
**Example**: "You MUST implement the function exactly as specified: `def process_data(items: List[int], threshold: float) -> Dict[str, List[int]]`. Do not rename parameters or change types."
**Why it works**: Without explicit signature constraints, code generation models often rename parameters (e.g., `items` → `arr`) or omit type annotations, causing unit tests that use keyword arguments or type checking to fail.
```

A bad (overfitted) skill looks like:
```
[G#]. Use binary search on the sorted array  ← Problem-specific, not general!
```

Extract exactly {num_experiences} structured skills. Wrap ALL in <Experiences>...</Experiences> tags.

Your analysis and structured skills:"""

A0FIX_MERGE_TEMPLATE = """You are managing a pool of prompt engineering best practices for code generation.

Below are candidate skills from analyzing rollouts of MULTIPLE DIFFERENT coding problems.
Some may be General (keep and enrich), Redundant (merge), Problem-specific (reject), or Too thin (deepen).

## Candidate Skills (from {num_problems} problems)
{candidate_experiences}

## Current Experience Pool (for dedup reference)
{current_pool}

## Task: Merge, Deepen, and Generalize
1. **Reject** problem-specific skills that don't generalize across problem types.
2. **Merge** semantically identical skills into the best single version.
3. **Deepen** thin or vague skills by adding specific WHEN conditions and concrete EXAMPLE text.
4. **Resolve contradictions** between skills.
5. **Keep the pool concise** - output at most {max_experiences} skills.

For each skill you KEEP, use this STRUCTURED format:
```
[G#]. <Title (5-10 words)>

**When to apply**: <specific triggering conditions>
**What to do**: <concrete, actionable instructions>
**Example**: <concrete example prompt text>
**Why it works**: <what failure mode this prevents>
```

Output format:
<Experiences>
[G0]. <Title>
...
</Experiences>

Your merged, generalized, deepened skills:"""


def _a0fix_distill_user(question, parent, variants, num_exp=3):
    ranked = sorted(variants, key=lambda v: v['delta'], reverse=True)
    parts = []
    for idx, v in enumerate(ranked):
        parts.append(f"### Rollout {idx+1} (delta={v['delta']:+.3f}, pass={v['pass']:.3f}, hard={v['hard']})\n"
                     f"fail_reason={str(v.get('reason', ''))[:300]}\n"
                     f"<program>\n{str(v.get('code', ''))[:1200]}\n</program>\n"
                     f"<system_prompt>\n{v['skill'][:2200]}\n</system_prompt>")
    psum = f"hard={parent.get('hard')} pass={parent.get('soft', 0):.2f}; reason={str(parent.get('reason', ''))[:300]}"
    return A0FIX_DISTILL_TEMPLATE.format(num_rollouts=len(ranked), problem=question[:2500],
                                         parent_summary=psum, rollout_summaries="\n\n".join(parts),
                                         num_experiences=num_exp)


def _distill(j, transport, m, rnd, qid, parent, variants, opts):
    """Distill one Train task.

    Modes: 'operational' (A2), 'a0fix' (A0 legacy template + common fixes), 'legacy' (exact A0).
    Returns (items, meta); operational items are dicts, legacy/a0fix items are [{'legacy_text':...}].
    """
    if opts.distill in ('legacy', 'a0fix'):
        rbox, qbox = [rnd], [qid]
        llm = _legacy_llm(j, transport, m, rbox, qbox, [parent.get('sha', '-')])
        env = R.legacy_functions(R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes(), llm)
        if opts.distill == 'a0fix':
            # Legacy CROSS template body but built with fixed evidence (full text + test reason + code)
            # Reuse GROUP_ADVANTAGE_TEMPLATE string from templates for the system, but build user via our prompt.
            user = _a0fix_distill_user(opts._questions[qid], parent, variants, num_exp=3)
            r = call_with_retry(j, transport, m, rnd, 'distill', qid, parent.get('sha', '-'),
                                'You are an expert in prompt engineering for code generation.', user)
            if r.get('infra') or not isinstance(r.get('content'), str):
                return [], {'error': 'infra'}
            txt = r['content']
            mm = re.search(r'<Experiences>(.*?)</Experiences>', txt, re.S)
            body = mm.group(1).strip() if mm else txt.strip()
            return [{'legacy_text': body}], {'mode': 'a0fix', 'finish': r.get('finish_reason'),
                                             'raw_len': len(txt)}
        exp = env['distill_experiences'](opts._questions[qid], variants, num_exp=3, v2=False)
        return [{'legacy_text': exp}], {'mode': 'legacy', 'len': len(exp)}
    question = opts._questions[qid]
    ranked = sorted(variants, key=lambda v: v['delta'], reverse=True)
    vtext = _variants_text(ranked)
    psum = _parent_text(parent) if parent.get('hard') is not None else 'infra'
    user = DISTILL_USER_OP.format(problem=question[:2500], parent_summary=psum, variant_summaries=vtext)
    r = call_with_retry(j, transport, m, rnd, 'distill', qid, parent.get('sha', '-'),
                        DISTILL_SYSTEM_OP, user)
    if r.get('infra') or not isinstance(r.get('content'), str):
        return [], {'error': 'infra'}
    ops = parse_ops(r['content'])
    return ops, {'n': len(ops), 'finish': r.get('finish_reason'), 'raw_len': len(r['content'])}


def _merge(j, transport, m, rnd, parent, all_ops, prev_pool, opts):
    """Round-level merge. Returns (pool_ops, meta).  In legacy mode all_ops are raw
    legacy text blocks ({'legacy_text': ...}) and A0's CROSS_PROBLEM_MERGE_TEMPLATE is used."""
    if opts.merge == 'legacy':
        rbox, qbox = [rnd], ['-']
        llm = _legacy_llm(j, transport, m, rbox, qbox, [parent])
        env = R.legacy_functions(R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes(), llm)
        blocks = [o['legacy_text'] for o in all_ops if 'legacy_text' in o]
        text = env['merge_experiences'](blocks, prev_pool, max_exp=opts.pool_max, v2=False)
        return [{'legacy_text': text}], {'mode': 'legacy', 'len': len(text)}
    if opts.merge == 'a0fix':
        # A0's CROSS_PROBLEM_MERGE_TEMPLATE (keeps the generalization filter) but with the common
        # fixes: cap 8192 (A0 used 2000 -> truncated) and distinct blocks preserved verbatim.
        blocks = [o['legacy_text'] for o in all_ops if 'legacy_text' in o]
        import importlib.util as _iu
        spec = _iu.spec_from_file_location('templates_mod', str(R.TEMPLATES))
        tm = _iu.module_from_spec(spec); spec.loader.exec_module(tm)
        prompt = tm.CROSS_PROBLEM_MERGE_TEMPLATE.format(
            num_problems=len(blocks), candidate_experiences="\n\n---\n\n".join(blocks),
            current_pool=prev_pool, max_experiences=opts.pool_max)
        r = call_with_retry(j, transport, m, rnd, 'merge', '-', parent,
                            'You are managing a pool of prompt engineering best practices for code generation.',
                            prompt, cap_override=MERGE_CAP)
        if r.get('infra') or not isinstance(r.get('content'), str):
            return [{'legacy_text': prev_pool}], {'error': 'infra'}
        txt = r['content']
        mm = re.search(r'<Experiences>(.*?)</Experiences>', txt, re.S)
        body = mm.group(1).strip() if mm else txt.strip()
        return [{'legacy_text': body}], {'mode': 'a0fix', 'len': len(body), 'finish': r.get('finish_reason')}
    cur = parse_ops(prev_pool) if prev_pool else []
    cand = render_ops(all_ops)
    user = MERGE_USER_OP.format(current_pool=render_ops(cur) if cur else '(empty)',
                                num_problems=opts.train_n, candidate_experiences=cand,
                                max_experiences=opts.pool_max)
    r = call_with_retry(j, transport, m, rnd, 'merge', '-', parent,
                        MERGE_SYSTEM_OP, user, cap_override=MERGE_CAP)
    if r.get('infra') or not isinstance(r.get('content'), str):
        return cur, {'error': 'infra'}
    merged = parse_ops(r['content'])
    if len(merged) > opts.pool_max:
        merged = merged[:opts.pool_max]
    if not merged:
        return cur, {'error': 'empty_merge', 'finish': r.get('finish_reason')}
    return merged, {'n_in': len(all_ops), 'n_out': len(merged), 'finish': r.get('finish_reason')}


def _compose(j, transport, m, rnd, parent_text, pool_ops, opts):
    if opts.compose == 'legacy-v2':
        rbox, qbox = [rnd], ['-']
        llm = _legacy_llm(j, transport, m, rbox, qbox, [R.hashed(parent_text.encode())])
        env = R.legacy_functions(R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes(), llm)
        pool_text = ''.join(o.get('legacy_text', '') for o in pool_ops)
        txt = env['compose_global_skill'](parent_text, pool_text, v2=False)
        return (txt if txt.strip() else parent_text), {'mode': 'legacy-v2', 'len': len(txt)}
    user = COMPOSE_USER_OP.format(skill=parent_text, operations=render_ops(pool_ops))
    r = call_with_retry(j, transport, m, rnd, 'compose', '-', R.hashed(parent_text.encode()),
                        COMPOSE_SYSTEM_OP, user, cap_override=COMPOSE_CAP)
    if r.get('infra') or not isinstance(r.get('content'), str):
        return parent_text, {'error': 'infra'}
    txt = r['content']
    txt = re.sub(r'<!--.*?-->', '', txt, flags=re.DOTALL).strip()
    txt = re.sub(r' thinking.*?</think>', '', txt, flags=re.DOTALL).strip()
    mh = re.search(r'(?m)^#', txt)
    if mh and mh.start() > 0 and '\n' in txt[:mh.start()]:
        txt = txt[mh.start():]
    return (txt if txt.strip() else parent_text), {'len': len(txt), 'finish': r.get('finish_reason')}


def _run_arm(j, arm, transport, m, parent, train, gate, out, opts, resume_state=None):
    opts._questions = {q: train[q]['question'] for q in train}
    best, pool, results = 0, '', []
    start_round = 1
    if resume_state is not None:
        parent = R.skill_from(resume_state['skill'])
        if parent.sha256 != resume_state['parent_sha256']:
            raise SystemicStop('resume incumbent hash mismatch')
        pool = resume_state['pool']
        best = resume_state['best']
        start_round = resume_state['prior_rounds'] + 1
        print(f'[RESUME] from {resume_state["from_dir"]}: prior_rounds={resume_state["prior_rounds"]} '
              f'parent={parent.sha256[:12]} best={best} pool_sha={R.hashed(pool.encode())[:12]}', flush=True)
        # persist the carried state in our own journal for auditability (round 0 record)
        j.artifact('resume_state', {'parent_sha256': parent.sha256, 'best': best,
                                    'pool_sha256': R.hashed(pool.encode()), 'pool': pool,
                                    'from_dir': resume_state['from_dir'],
                                    'prior_rounds': resume_state['prior_rounds']})
    for rnd, qids in enumerate(m['round_qids'], 1):
        if rnd < start_round:
            continue
        stored = j.db.execute('SELECT value FROM rounds WHERE round=?', (rnd,)).fetchone()
        if stored:
            row = json.loads(stored[0])
            if row['parent_sha256'] != parent.sha256:
                raise SystemicStop('broken committed parent chain')
            R.check_skill_hash(R.skill_from(row['skill']), row['committed_sha256'], 'resumed parent')
            if opts.merge == 'operational' and pool_format(row.get('pool', '')) != 'ops':
                raise SystemicStop('operational arm with a non-operational pool')
        else:
            row = _one_round(j, rnd, qids, arm, transport, m, parent, train, gate, pool, best, opts)
            j.commit(rnd, row)
        parent = R.skill_from(row['skill'])
        if parent.sha256 != row['committed_sha256']:
            raise SystemicStop('invalid committed snapshot')
        pool, best = row['pool'], row['best']
        results.append(row)
        (out / 'rounds.json').write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print(f"[{arm}] round {rnd} accepted={row['accepted']} net={row['best']} "
              f"rescue={row['rescues']} regress={row['true_regressions']} "
              f"committed={row['committed_sha256'][:12]} pool={len(row.get('pool_ops', []))} "
              f"spent={j.spent}", flush=True)
    return results


def _process_qid(j, rnd, qid, arm, transport, m, parent, it, pool, opts):
    """One Train task: parent solve -> 4 rewrite variants -> 4 variant solves -> distill. Thread-safe."""
    ev = evaluator
    pr = parent.render()
    p = solve(j, transport, ev, m, rnd, 'parent', it, pr, parent.sha256)
    variants = []
    for slot in range(opts.g):
        hint = f'Produce variation #{slot+1}: take a slightly different angle on the failure modes.'
        ptxt = pool_to_prompt_text(pool) if pool else ''
        user = _refit_variant_prompt(opts, pr, it['question'], ptxt, hint)
        res = call_role(j, transport, m, rnd, 'rewrite', qid, parent.sha256,
                        opts._legacy['REWRITER_SYSTEM'], user, slot)
        c = (opts._legacy['clean_skill_text'](res['content'], pr)
             if isinstance(res.get('content'), str) and not res.get('infra') else pr)
        v = solve(j, transport, ev, m, rnd, 'train', it, c, parent.sha256, slot)
        variants.append({'slot': slot, 'skill': c, 'hard': v['hard'], 'pass': v['soft'],
                         'delta': v['soft'] - 0.0, 'real': c.strip() != pr.strip(),
                         'reason': v['reason'], 'code': v.get('code', '')})
    pfull = {'hard': p['hard'], 'soft': p['soft'], 'reason': p['reason'],
             'code': p.get('code', ''), 'sha': parent.sha256}
    ops, dmeta = _distill(j, transport, m, rnd, qid, pfull, variants, opts)
    for o in ops:
        o['qid'] = qid
    rescues = [v['slot'] for v in variants if v['hard'] == 1 and v['real']]
    obs = {'qid': qid, 'parent_hard': p['hard'], 'parent_soft': p['soft'],
           'candidate_rescues': rescues, 'n_candidates_real': sum(v['real'] for v in variants),
           'n_ops': len(ops)}
    return {'qid': qid, 'ops': ops, 'meta': dmeta, 'obs': obs,
            'variants': [{'slot': v['slot'], 'hard': v['hard'], 'pass': v['pass'],
                          'delta': v['delta']} for v in variants],
            'parent_hard': p['hard'], 'parent_soft': p['soft']}


def _one_round(j, rnd, qids, arm, transport, m, parent, train, gate, pool, best, opts):
    workers = max(1, int(getattr(opts, 'workers', 8)))
    results_by_q = {}
    if workers > 1 and len(qids) > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_process_qid, j, rnd, qid, arm, transport, m, parent, train[qid], pool, opts): qid
                    for qid in qids}
            for fut in as_completed(futs):
                qq = futs[fut]
                res = fut.result()
                results_by_q[qq] = res
                print(f"[{arm}] r{rnd} {qq} parent={res['parent_hard']} "
                      f"rescues={res['obs']['candidate_rescues']} ops={res['obs']['n_ops']}", flush=True)
    else:
        for qid in qids:
            res = _process_qid(j, rnd, qid, arm, transport, m, parent, train[qid], pool, opts)
            results_by_q[qid] = res
            print(f"[{arm}] r{rnd} {qid} parent={res['parent_hard']} "
                  f"rescues={res['obs']['candidate_rescues']} ops={res['obs']['n_ops']}", flush=True)
    all_ops, item_obs = [], []
    for qid in qids:  # keep the original deterministic order
        res = results_by_q[qid]
        all_ops.extend(res['ops'])
        item_obs.append(res['obs'])
        j.artifact(f'{rnd}/distill/{qid}', {'ops': res['ops'], 'meta': res['meta'],
                                            'parent_hard': res['parent_hard'], 'parent_soft': res['parent_soft'],
                                            'variants': res['variants']})
    # merge
    pool_ops, mmeta = _merge(j, transport, m, rnd, parent.sha256, all_ops, pool, opts)
    pool_json = serialise_ops(pool_ops)
    j.artifact(f'{rnd}/merge', {'meta': mmeta, 'pool_ops': pool_ops})
    candidate_txt, cmeta = _compose(j, transport, m, rnd, parent.render(), pool_ops, opts)
    j.artifact(f'{rnd}/compose', {'meta': cmeta, 'len': len(candidate_txt)})
    candidate = R.parse_skill(candidate_txt)
    scores = {}
    if candidate.sha256 != parent.sha256:
        gitems = list(gate.items())
        if workers > 1 and len(gitems) > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(solve, j, transport, evaluator, m, rnd, 'gate', it, candidate.render(),
                                  parent.sha256): q for q, it in gitems}
                for fut in as_completed(futs):
                    scores[futs[fut]] = fut.result()['hard']
        else:
            for qid, it in gitems:
                scores[qid] = solve(j, transport, evaluator, m, rnd, 'gate', it, candidate.render(),
                                    parent.sha256)['hard']
    rescue = sum(gate[q]['s0_hard'] == 0 and v == 1 for q, v in scores.items())
    regress = sum(gate[q]['s0_hard'] == 1 and v == 0 for q, v in scores.items())
    uncertain = sum(gate[q]['s0_hard'] == 1 and v is None for q, v in scores.items())
    net = rescue - regress - uncertain
    accepted = bool(scores) and (net > best or (net == best and len(candidate.render()) < len(parent.render())))
    committed = candidate if accepted else parent
    return {'round': rnd, 'parent_sha256': parent.sha256, 'candidate_sha256': candidate.sha256,
            'committed_sha256': committed.sha256, 'skill': [asdict(c) for c in committed.clauses],
            'candidate_skill': candidate_txt, 'accepted': accepted,
            'pool': pool_json, 'pool_ops': pool_ops, 'best': net if accepted else best,
            'gate': scores, 'true_regressions': regress, 'rescues': rescue,
            'candidate_infra': sum(v is None for v in scores.values()), 'spent': j.spent,
            'items': item_obs, 'net': net if scores else None,
            'gate_executed': bool(scores),
            'merge_meta': mmeta, 'compose_meta': cmeta}


def _refit_variant_prompt(opts, s0, question, experiences, hint):
    """Reuse legacy make_rewriter_user if options proven identical, else the same text."""
    return opts._legacy['make_rewriter_user'](s0, question, 'stdin/stdout', experiences, hint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('--tag', default='op_v1')
    ap.add_argument('--distill', default='operational', choices=['operational', 'a0fix', 'legacy'])
    ap.add_argument('--merge', default='operational', choices=['operational', 'a0fix', 'legacy'])
    ap.add_argument('--compose', default='operational', choices=['operational', 'legacy-v2'])
    ap.add_argument('--pool-max', type=int, default=24)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--train-n', type=int, default=70)
    ap.add_argument('--g', type=int, default=4)
    ap.add_argument('--max-gate', type=int, default=0, help='cap number of gate items (0=all 337)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--resume-from', default=None,
                    help='directory of a completed journal to continue from (round count+1..)')
    opts = ap.parse_args()
    # load legacy functions lazily (they are only needed for the rewriter prompt builder)
    _T[0] = None
    print(f'[a2] arm={opts.arm} tag={opts.tag} options={vars(opts)}', flush=True)
    creds = L.load_credentials()
    transport = L.make_transport(creds)
    _T[0] = transport
    # legacy env for rewriter helpers
    def _llm(*a, **k):
        raise RuntimeError('legacy llm not used in A2')
    opts._legacy = R.legacy_functions(R.LEGACY.read_bytes(), R.TEMPLATES.read_bytes(), _llm)
    run_arm(opts.arm, opts)


if __name__ == '__main__':
    main()

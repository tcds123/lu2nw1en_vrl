"""Stage 5 production runner v2 — fence-tolerant A1 parsing on the production path.

Why: the live small batch and knowledge validation showed GLM wraps merge/compose JSON in a
```json fence; frozen v1 (`stage5_run.py`) uses strict json.loads and would turn every
merge/compose into `unknown` / `patch_error`. v2 keeps ALL v1 legality checks and only
relaxes the top-level JSON envelope (one Markdown fence, or pure JSON).

Inheritance: `from stage5_run import *` so every symbol (Evidence/Decision/check_decisions/
accepted_patch/apply_patches/Journal/solve/request/...) is the FROZEN v1 implementation.
Only the two parse points and `a1_distill`/`a1_merge`/`accepted_patch` wrappers differ.

v1 file is NOT modified (hash checked against FREEZE_MANIFEST_20261216.json at import).
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stage5_run as _v1  # noqa: E402
from stage5_run import *  # noqa: F401,F403  (frozen v1 symbols)
from stage5_run import (StopRun, RemoteFailure, Journal, ROLE, TEMP, LEGACY, TEMPLATES,  # noqa: E402
                        canonical, hashed, digest, get_text, request, solve, parse_skill, skill_from,
                        check_skill_hash, read_inputs, locked, _run, legacy_functions, INPUTS)
from stage5_knowledge_mock import Clause, Decision, Evidence, Patch, apply_patches, check_decisions  # noqa: E402

VERSION = 'stage5-prod-v2-fence'
V1_SHA = '3a0b859e6420e59be0bde2b4245aa0effba9222538d0e79afe39742752d52759'

if sha256(Path(_v1.__file__).read_bytes()).hexdigest() != V1_SHA:
    raise RuntimeError('frozen stage5_run.py v1 changed; refuse to run v2 against an unknown base')

FENCE = re.compile(r'^\s*```[A-Za-z0-9_-]*\s*\n(.*?)\n?\s*```\s*$', re.S)


def strip_json_fence(text):
    """Accept pure JSON or one standard Markdown ```json fence; anything else is returned as-is."""
    if not isinstance(text, str):
        return text
    t = text.strip()
    if t.startswith('```'):
        m = FENCE.match(t)
        if m:
            return m.group(1).strip()
    return t


def parse_json_lenient(text):
    return json.loads(strip_json_fence(text))


def a1_distill(m, rnd, qid, parent, variants, call):
    """Identical to v1 a1_distill; only the JSON envelope is relaxed."""
    if parent['hard'] != 0 or not parent['reason'].strip() or not isinstance(parent['response'].get('content'), str):
        anchored = []
    else:
        anchored = [v['slot'] for v in variants if v['hard'] == 1 and v['real']]
    prompt = canonical({'task': 'Return a JSON list, at most 3 records with slot, trigger, scope, recipe. '
                                'Return [] if no supported new knowledge. Use only allowed rescue slots.',
                        'qid': qid, 'parent_failure': parent['reason'], 'allowed_slots': anchored,
                        'rollouts': [{k: v[k] for k in ('slot', 'skill', 'hard', 'delta')} for v in variants]})
    try:
        raw = parse_json_lenient(get_text(call('distill', prompt)))
        if not isinstance(raw, list) or len(raw) > 3:
            raise ValueError('invalid distill shape')
        result = []
        for row in raw:
            if set(row) != {'slot', 'trigger', 'scope', 'recipe'} or row['slot'] not in anchored:
                raise ValueError('unanchored proposed experience')
            slot = row['slot']
            result.append(Evidence(m['run_id'], rnd, qid, f'A1/{rnd}/train/{qid}/{slot}', parent['reason'],
                                   digest(parent['response']['content']), f'A1/{rnd}/parent/{qid}/-',
                                   row['trigger'], row['scope'], row['recipe']))
        if len({e.evidence_id for e in result}) != len(result):
            raise ValueError('duplicate occurrence')
        return tuple(result), None
    except (RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
        return (), type(e).__name__


def a1_merge(evidence, old, call):
    """Identical to v1 a1_merge; only the JSON envelope is relaxed."""
    prompt = canonical({'task': 'Return one decision per occurrence as JSON list with evidence_id, disposition, '
                                'reason, optional knowledge_id/representative_id. Deduplicate only equivalent '
                                'trigger, scope and behavior; mark uncertain cases unknown.',
                        'evidence': [asdict(e) | {'evidence_id': e.evidence_id} for e in evidence],
                        'prior': old})
    known = {d['evidence_id']: Decision(**d) for d in old}
    try:
        raw = parse_json_lenient(get_text(call('merge', prompt)))
        if not isinstance(raw, list):
            raise ValueError('invalid merge shape')
        decisions = tuple(Decision(**row) for row in raw)
        all_decisions = check_decisions(evidence, decisions, known)
        keep = [d for d in all_decisions.values() if d.disposition == 'retained']
        if len(keep) > 12 or len({d.knowledge_id for d in keep}) != len(keep):
            raise ValueError('duplicate IDs or pool cap exceeded')
        return all_decisions, None
    except (RemoteFailure, TypeError, KeyError, ValueError, AttributeError) as e:
        return check_decisions(evidence, tuple(Decision(x.evidence_id, 'unknown', 'invalid merge output')
                                               for x in evidence), known), type(e).__name__


_v1_accepted_patch = _v1.accepted_patch


def accepted_patch(parent, text, decisions, protected):
    """Same as v1 accepted_patch, with the JSON envelope relaxed. All legality checks unchanged."""
    return _v1_accepted_patch(parent, strip_json_fence(text), decisions, protected)


# ---------------------------------------------------------------------------
# Simplified Compose: the model proposes only clause text + intent + target;
# all IDs/hashes/operands are built deterministically by stage5_patch_builder.
# ---------------------------------------------------------------------------
COMPOSE_INTENT_SYSTEM = (
    'You are an APPS-Plus skill curator. You do NOT write patch JSON. Return a JSON list of INTENTS, '
    'at most 2, each: {"intent": "add"|"modify"|"delete"|"merge", "text" (full "## Title\\n..." section, '
    '<=1600 bytes, required for add/modify/merge), "target" (clause_id, modify/delete), "targets" ([2 ids], '
    'merge), "after_clause_id" (optional, add only), "evidence_ids" ([ids from retained], required), '
    '"knowledge_id", "reason"}. Use ONLY clause_ids listed in "clauses". Never invent ids, hashes or '
    'positions — the program builds them. Return [] if no safe edit. Do not rename a clause in place; '
    'use add + delete when a heading must change.')


def build_compose_prompt(parent, decisions, records, protected):
    retained = [dict(asdict(d)) | {'evidence': records.get(d.evidence_id)}
                for d in decisions.values() if d.disposition == 'retained']
    return canonical({
        'task': 'Propose at most 2 intents (add/modify/delete/merge) backed by retained evidence.',
        'clauses': [dict(asdict(c)) | {'sha256': digest(c.text)} for c in parent.clauses],
        'protected': sorted(protected),
        'retained': retained,
    })


def compose_from_intents(parent, text, decisions, protected):
    """Parse model intents (fence-tolerant) and build+apply the patch deterministically."""
    from stage5_patch_builder import PatchIntentError, build_operations
    intents = parse_json_lenient(text)
    if not isinstance(intents, list):
        raise ValueError('compose intents must be a JSON list')
    if not intents:
        raise PatchIntentError('no intents proposed')
    ops, created = build_operations(parent, intents, decisions, protected)
    doc = {'parent_sha256': parent.sha256, 'operations': [
        {'action': o.action, 'sources': list(o.sources), 'before_hashes': list(o.before_hashes),
         'outputs': [{'clause_id': c.clause_id, 'text': c.text} for c in o.outputs],
         'evidence_ids': list(o.evidence_ids), 'reason': o.reason, 'after_id': o.after_id} for o in ops]}
    skill, applied = _v1_accepted_patch(parent, canonical(doc), decisions, protected)
    return skill, applied, created


# ---------------------------------------------------------------------------
# Failure classification: historical S0-fail / current-parent-pass / infra.
# A1 may only anchor on CURRENT failure; never on historical labels alone.
# ---------------------------------------------------------------------------
FAIL_HISTORICAL = 'historical_fail'
FAIL_CURRENT = 'current_fail'
FAIL_CURRENT_PASS = 'current_pass'
FAIL_INFRA = 'infra'


def classify_parent(current_eval, historical_hard):
    """current_eval: {'hard': 0|1|None, 'infra': bool}. historical_hard: 0|1|None from cache."""
    if current_eval.get('infra') or current_eval.get('hard') is None:
        return FAIL_INFRA
    if current_eval['hard'] == 1:
        return FAIL_CURRENT_PASS
    if historical_hard == 0:
        return FAIL_CURRENT
    return FAIL_HISTORICAL  # current fail but history said pass: anomaly, do not anchor


def may_anchor(status):
    return status == FAIL_CURRENT

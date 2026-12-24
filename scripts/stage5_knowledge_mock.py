"""Isolated Stage 5.1 reference contract. No network, production imports, or Test reader.

Callbacks are for synthetic fixtures only. This is not a paid-run entry point.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import comb
from random import Random
from typing import Callable, Literal


def digest(text: str) -> str:
    return sha256(text.encode('utf-8')).hexdigest()


def stable_id(kind: str, *parts: str) -> str:
    return f'{kind}:' + digest(json.dumps(parts, ensure_ascii=False))


@dataclass(frozen=True)
class Evidence:
    run_id: str
    round_no: int
    qid: str
    rollout_id: str
    failure_reason: str
    failing_response_sha256: str
    response_ref: str
    trigger: str
    scope: str
    recipe: str

    def __post_init__(self):
        for value in (self.run_id, self.qid, self.rollout_id, self.failure_reason,
                      self.response_ref, self.trigger, self.scope, self.recipe):
            if not value.strip():
                raise ValueError('missing evidence, trigger, scope, or recipe')
        if self.round_no < 1:
            raise ValueError('invalid round')
        if len(self.failing_response_sha256) != 64 or any(
            c not in '0123456789abcdef' for c in self.failing_response_sha256
        ):
            raise ValueError('invalid response sha256')

    @property
    def evidence_id(self) -> str:
        # An occurrence ID, not a semantic-equivalence decision or a validity label.
        return stable_id('exp', self.run_id, str(self.round_no), self.qid,
                         self.rollout_id, self.failing_response_sha256, self.trigger,
                         self.scope, self.recipe)


Disposition = Literal['retained', 'deduplicated', 'conflict', 'rejected', 'dropped', 'unknown']


@dataclass(frozen=True)
class Decision:
    evidence_id: str
    disposition: Disposition
    reason: str
    knowledge_id: str | None = None
    representative_id: str | None = None


def check_decisions(evidence: tuple[Evidence, ...], decisions: tuple[Decision, ...],
                    known: dict[str, Decision] | None = None) -> dict[str, Decision]:
    """Validate accounting, not the truth of semantic labels. Unknown is explicit."""
    expected = {e.evidence_id for e in evidence}
    by_id = {d.evidence_id: d for d in decisions}
    if (len(expected) != len(evidence) or len(by_id) != len(decisions) or
            expected != by_id.keys() or expected & (known or {}).keys()):
        raise ValueError('every experience occurrence needs one disposition')
    all_decisions = {**(known or {}), **by_id}
    for d in decisions:
        if d.disposition not in {'retained', 'deduplicated', 'conflict', 'rejected', 'dropped', 'unknown'}:
            raise ValueError('invalid disposition')
        if not d.reason.strip():
            raise ValueError('missing decision rationale')
        if d.disposition == 'retained' and not d.knowledge_id:
            raise ValueError('missing stable knowledge ID')
        if d.disposition == 'deduplicated':
            target = all_decisions.get(d.representative_id)
            if target is None or target.disposition != 'retained' or target.knowledge_id != d.knowledge_id:
                raise ValueError('dedup must preserve lineage to a retained representative')
    return all_decisions


@dataclass(frozen=True)
class Clause:
    clause_id: str
    text: str


@dataclass(frozen=True)
class Skill:
    clauses: tuple[Clause, ...]

    def __post_init__(self):
        ids = {c.clause_id for c in self.clauses}
        if (not ids or len(ids) != len(self.clauses) or
                any(not c.clause_id.strip() or not c.text.strip() for c in self.clauses)):
            raise ValueError('clause IDs and texts must be nonempty, IDs unique')

    @property
    def sha256(self) -> str:
        return digest(json.dumps([(c.clause_id, c.text) for c in self.clauses], ensure_ascii=False))

    def render(self) -> str:
        return ''.join(c.text for c in self.clauses)


@dataclass(frozen=True)
class Patch:
    action: Literal['add', 'modify', 'delete', 'merge']
    sources: tuple[str, ...]        # Existing clause IDs, in parent order.
    before_hashes: tuple[str, ...]
    outputs: tuple[Clause, ...]    # Single clause for add/modify/merge, none for delete.
    evidence_ids: tuple[str, ...]
    reason: str
    after_id: str | None = None  # Insert after an untouched parent clause, or append.


def apply_patches(parent: Skill, parent_hash: str, patches: tuple[Patch, ...],
                  decisions: dict[str, Decision], protected_ids: frozenset[str],
                  max_touched: int = 2) -> Skill:
    """Atomic, anchored operations; untouched parent bytes and ordering are preserved."""
    if parent_hash != parent.sha256:
        raise ValueError('stale parent')
    base = {c.clause_id: c for c in parent.clauses}
    position = {key: i for i, key in enumerate(base)}
    touched, new_ids = set(), set()
    replace: dict[str, tuple[Clause, ...]] = {}
    insert: dict[str | None, list[Clause]] = {}
    limits = {'add': (0, 1), 'modify': (1, 1), 'delete': (1, 0), 'merge': (2, 1)}
    for op in patches:
        if (op.action not in limits or (len(op.sources), len(op.outputs)) != limits[op.action] or
                len(set(op.sources)) != len(op.sources) or not op.reason.strip() or
                not op.evidence_ids or not all(eid in decisions and decisions[eid].disposition == 'retained'
                                               for eid in op.evidence_ids)):
            raise ValueError('invalid operation or missing retained evidence')
        if any(c not in base or c in protected_ids or c in touched for c in op.sources):
            raise ValueError('missing, protected, or overlapping source')
        if list(op.sources) != sorted(op.sources, key=position.__getitem__):
            raise ValueError('merge sources must follow parent order')
        if op.before_hashes != tuple(digest(base[c].text) for c in op.sources):
            raise ValueError('stale clause precondition')
        if op.action == 'add':
            out = op.outputs[0]
            if out.clause_id in base or out.clause_id in new_ids:
                raise ValueError('duplicate added clause ID')
            new_ids.add(out.clause_id)
            insert.setdefault(op.after_id, []).append(out)
        else:
            if op.after_id is not None or (op.outputs and op.outputs[0].clause_id != op.sources[0]):
                raise ValueError('modify/merge must keep first source ID and location')
            if op.action == 'modify' and op.outputs[0] == base[op.sources[0]]:
                raise ValueError('noop modification')
            replace[op.sources[0]] = op.outputs
            for key in op.sources[1:]:
                replace[key] = ()
            touched.update(op.sources)
    if len(touched | new_ids) > max_touched or (touched and touched == base.keys()):
        raise ValueError('patch is not local')
    if any(key is not None and (key not in base or key in touched) for key in insert):
        raise ValueError('invalid insertion anchor')
    result = []
    for clause in parent.clauses:
        result.extend(replace.get(clause.clause_id, (clause,)))
        result.extend(insert.get(clause.clause_id, ()))
    result.extend(insert.get(None, ()))
    return Skill(tuple(result))


def compare(reference: dict[str, int | None], candidate: dict[str, int | None]) -> dict:
    if reference.keys() != candidate.keys():
        raise ValueError('incomplete or wrong evaluation ID set')
    if any(s not in {0, 1, None} for s in (*reference.values(), *candidate.values())):
        raise ValueError('only hard pass, hard fail, or infra are permitted')
    pairs = [(s, candidate[qid]) for qid, s in reference.items()
             if s is not None and candidate[qid] is not None]
    b = pairs.count((0, 1))
    c = pairs.count((1, 0))
    return {'n': len(pairs), 'rescue': b, 'regression': c, 'net': b - c,
            'n_ref_fail': sum(s == 0 for s, _ in pairs), 'n_ref_pass': sum(s == 1 for s, _ in pairs),
            'reference_infra': sum(s is None for s in reference.values()),
            'candidate_infra': sum(s is not None and candidate[qid] is None for qid, s in reference.items())}


def paired_inference(reference: dict[str, int | None], candidate: dict[str, int | None],
                     draws: int = 20_000, seed: int = 20261216) -> dict:
    """Pure-Python reference for exact two-sided McNemar and qid paired percentile CI."""
    stats = compare(reference, candidate)
    diffs = [candidate[q] - reference[q] for q in sorted(reference)
             if candidate[q] is not None and reference[q] is not None]
    if not diffs or draws < 2:
        raise ValueError('need valid pairs and bootstrap replicates')
    b, c, n = stats['rescue'], stats['regression'], stats['n']
    discordant = b + c
    tail = sum(comb(discordant, k) for k in range(min(b, c) + 1))
    p = min(1., (2 * tail) / (1 << discordant))
    rng = Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(draws))

    def percentile(frac):
        rank = (draws - 1) * frac
        lo = int(rank)
        return means[lo] + (means[min(lo + 1, draws - 1)] - means[lo]) * (rank - lo)

    return {**stats, 'delta': (b - c) / n, 'mcnemar_p': p,
            'bootstrap_ci95': (percentile(.025), percentile(.975))}


@dataclass(frozen=True)
class MockPlan:
    train_by_round: tuple[tuple[str, ...], ...]
    gate_ids: tuple[str, ...]
    audit_ids: tuple[str, ...]
    g: int = 4

    def __post_init__(self):
        train = {qid for row in self.train_by_round for qid in row}
        gate, audit = set(self.gate_ids), set(self.audit_ids)
        if (self.g != 4 or len(self.train_by_round) < 2 or not self.train_by_round[0] or
                not gate or not audit or len(gate) != len(self.gate_ids) or len(audit) != len(self.audit_ids) or
                any(len(row) != len(set(row)) or len(row) != len(self.train_by_round[0])
                    for row in self.train_by_round) or train & (gate | audit) or gate & audit):
            raise ValueError('invalid or overlapping mock split')


@dataclass(frozen=True)
class RoundTrace:
    parent: Skill
    candidate: Skill
    committed: Skill
    accepted: bool
    metrics: dict
    patches: tuple[Patch, ...]
    evidence: tuple[Evidence, ...]
    decisions: tuple[Decision, ...]


def run_mock(plan: MockPlan, arm: Literal['A0', 'A1'], s0: Skill,
             generate: Callable, compose: Callable, gate_eval: Callable,
             s0_gate: dict[str, int], protected_ids: frozenset[str] = frozenset()) -> tuple[RoundTrace, ...]:
    """Same generator, count and Net gate for both arms; Audit isn't passed to callbacks."""
    if arm not in {'A0', 'A1'} or set(s0_gate) != set(plan.gate_ids) or None in s0_gate.values():
        raise ValueError('need exact legal S0 Gate reference and arm')
    parent, best, traces, known = s0, 0, [], {}
    for rnd, qids in enumerate(plan.train_by_round, 1):
        rollouts = {qid: tuple(generate(parent, qid, rnd, slot) for slot in range(plan.g)) for qid in qids}
        proposal, evidence, decisions = compose(arm, parent, rollouts, rnd)
        if any(e.qid not in rollouts or e.round_no != rnd or e.rollout_id not in rollouts[e.qid]
               for e in evidence):
            raise ValueError('experience is not from a logged rollout in this training round')
        if len({rid for group in rollouts.values() for rid in group}) != len(qids) * plan.g:
            raise ValueError('rollout IDs must be unique within a round')
        known = check_decisions(evidence, decisions, known)
        if arm == 'A1':
            parent_hash, patches = proposal
            candidate = apply_patches(parent, parent_hash, patches, known, protected_ids)
        else:
            if not isinstance(proposal, Skill):
                raise ValueError('A0 expects full rewrite')
            candidate, patches = proposal, ()
        scores = gate_eval(candidate, plan.gate_ids)
        stats = compare(s0_gate, scores)
        # Historical conservative Net scoring; infra is NOT reported as true regression.
        operational_net = stats['net'] - sum(s0_gate[qid] == 1 and scores[qid] is None for qid in plan.gate_ids)
        stats['operational_net'] = operational_net
        accepted = operational_net > best or (operational_net == best and
                                               len(candidate.render()) < len(parent.render()))
        committed = candidate if accepted else parent
        if accepted:
            best = operational_net
        traces.append(RoundTrace(parent, candidate, committed, accepted, stats, patches, evidence, decisions))
        parent = committed
    return tuple(traces)


def ablate_committed_bundle(traces: tuple[RoundTrace, ...]) -> Skill:
    """Reverse every accepted A1 edit; preserve rejected rounds and check the hash chain."""
    if not traces:
        raise ValueError('empty trace')
    current = traces[-1].committed
    for trace in reversed(traces):
        if current.sha256 != trace.committed.sha256:
            raise ValueError('discontinuous committed history')
        if trace.accepted:
            if not trace.patches or current.sha256 != trace.candidate.sha256:
                raise ValueError('need an accepted A1 patch and its exact snapshots')
            # The immutable before-snapshot includes original text, IDs and order for
            # modify/delete/merge. All accepted edits are in this one bundle.
            current = trace.parent
        elif current.sha256 != trace.parent.sha256:
            raise ValueError('rejection changed the committed skill')
    return current


def audit_frozen(plan: MockPlan, frozen: Skill, ablated: Skill, evaluate: Callable,
                 s0_audit: dict[str, int | None]) -> dict:
    """Post-freeze synthetic counterfactual. No path from results to gate/optimizer."""
    if set(s0_audit) != set(plan.audit_ids):
        raise ValueError('wrong Audit IDs')
    full, minus = (evaluate(skill, plan.audit_ids) for skill in (frozen, ablated))
    compare(s0_audit, full)
    compare(s0_audit, minus)
    valid = [q for q in plan.audit_ids if None not in (s0_audit[q], full[q], minus[q])]
    effect = compare({q: minus[q] for q in valid}, {q: full[q] for q in valid})
    return {'effect': effect, 'excluded_infra': len(plan.audit_ids) - len(valid),
            'unique_rescue_ids': [q for q in valid if (s0_audit[q], minus[q], full[q]) == (0, 0, 1)],
            'regression_ids': [q for q in valid if (s0_audit[q], minus[q], full[q]) == (1, 1, 0)]}

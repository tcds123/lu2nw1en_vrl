"""Stage 5 deterministic patch construction (Simplification of A1 Compose).

Division of labour:
  model  -> clause TEXT, intent (add / modify / delete / merge), target clause(s)
            (or insertion anchor), evidence_ids, reason.
  program-> clause_id, before_hashes, sources/before_hashes for add (always empty),
            after_id validation, parent_sha256, and all operand legality.

Order of operations is inverted vs. the old design: the model no longer emits operand
parameters at all, so "add with non-empty sources" cannot happen. The program never
repairs semantic errors: if the model's intent cannot be realised legally (unknown or
protected target, >2 touched clauses, ambiguous merge, unsupported intent, empty text,
text not a single rendered section), it raises and nothing is committed.
"""
from __future__ import annotations

import re
from hashlib import sha256

IN_NEW_ID = re.compile(r'[^a-z0-9-]+')
INTENTS = ('add', 'modify', 'delete', 'merge')


class PatchIntentError(ValueError):
    """Model intent cannot be realised legally; nothing will be committed."""


def digest(text):
    return sha256(text.encode('utf-8')).hexdigest()


def new_clause_id(knowledge_id, title, taken=()):
    """Deterministic, collision-free ID derived from the knowledge ID + title."""
    slug = IN_NEW_ID.sub('-', str(title).strip().lower()).strip('-')[:40] or 'clause'
    kid = IN_NEW_ID.sub('-', str(knowledge_id).lower()).replace('knw-', '')[:24] or 'k'
    cid, n = f'new/{kid}-{slug}', 2
    taken = set(taken)
    while cid in taken:
        cid, n = f'new/{kid}-{slug}-{n}', n + 1
    return cid


def validate_clause_text(text):
    """One rendered '## Title\\n...' section, non-empty, <=1600 bytes, ends with newline."""
    if not isinstance(text, str) or not text.strip():
        raise PatchIntentError('empty clause text')
    if not text.startswith('## '):
        raise PatchIntentError('clause text must start with "## "')
    if not text.endswith('\n'):
        text = text.rstrip('\n') + '\n'
    if len(text.encode()) > 1600:
        raise PatchIntentError('clause text over 1600 bytes')
    if len(re.findall(r'(?m)^#{1,6} ', text)) != 1:
        raise PatchIntentError('clause text must be exactly one rendered section')
    return text


def build_operations(parent, intents, decisions, protected_ids, *, max_touched=2):
    """Turn model intents into fully-specified patch operations.

    parent: stage5_knowledge_mock.Skill
    intents: list of dicts:
        {'intent': 'add',   'text', 'after_clause_id'|None, 'evidence_ids', 'reason', 'title'}
        {'intent': 'modify','target', 'text', 'evidence_ids', 'reason'}
        {'intent': 'delete','target', 'evidence_ids', 'reason'}
        {'intent': 'merge', 'targets': [a, b] (parent order irrelevant), 'text', 'evidence_ids', 'reason'}
    decisions: {evidence_id: Decision} — only retained evidence may be cited.
    Returns (operations, clause_ids_created): operations use the frozen Patch dataclass.
    Raises PatchIntentError on any illegal/ambiguous intent; never silently repairs.
    """
    from stage5_knowledge_mock import Clause, Patch

    base = {c.clause_id: c for c in parent.clauses}
    order = list(base)
    if not isinstance(intents, list) or not intents:
        raise PatchIntentError('no intents')
    touched, created = set(), []
    ops = []
    for it in intents:
        if not isinstance(it, dict) or it.get('intent') not in INTENTS:
            raise PatchIntentError(f'unsupported intent: {it!r:.80}')
        kind = it['intent']
        ev = it.get('evidence_ids') or []
        if not ev or not all(isinstance(e, str) for e in ev):
            raise PatchIntentError('missing evidence_ids')
        if not all(e in decisions and decisions[e].disposition == 'retained' for e in ev):
            raise PatchIntentError('cites evidence that is not retained')
        reason = it.get('reason')
        if not isinstance(reason, str) or not reason.strip():
            raise PatchIntentError('missing reason')

        if kind == 'add':
            text = validate_clause_text(it.get('text'))
            anchor = it.get('after_clause_id')
            if anchor is not None and anchor not in base:
                raise PatchIntentError(f'unknown insertion anchor {anchor!r}')
            if anchor is not None and anchor in touched:
                raise PatchIntentError('insertion anchor touched by another op')
            title = text.split('\n', 1)[0][3:].strip()
            cid = new_clause_id(it.get('knowledge_id') or ev[0], title, taken=set(base) | set(created))
            created.append(cid)
            ops.append(Patch('add', (), (), (Clause(cid, text),), tuple(ev), reason, anchor))
        elif kind in ('modify', 'delete', 'merge'):
            targets = it.get('targets') if kind == 'merge' else [it.get('target')]
            if not isinstance(targets, list) or not targets or any(t not in base for t in targets):
                raise PatchIntentError(f'unknown target {targets!r}')
            if len(set(targets)) != len(targets):
                raise PatchIntentError('duplicate target')
            if any(t in protected_ids for t in targets):
                raise PatchIntentError('target is protected')
            if any(t in touched for t in targets):
                raise PatchIntentError('targets overlap with another operation')
            if kind == 'merge' and len(targets) != 2:
                raise PatchIntentError('merge must name exactly two clauses')
            ordered = sorted(targets, key=order.index)
            before = tuple(digest(base[t].text) for t in ordered)
            if kind == 'delete':
                if it.get('text'):
                    raise PatchIntentError('delete intent must not carry text')
                ops.append(Patch('delete', tuple(ordered), before, (), tuple(ev), reason, None))
            else:
                text = validate_clause_text(it.get('text'))
                first = base[ordered[0]]
                if not text.startswith(first.text.split('\n', 1)[0] + '\n'):
                    raise PatchIntentError(
                        f'{kind} must keep the first source heading {first.text.splitlines()[0]!r}; '
                        f'got {text.splitlines()[0]!r} (model must not rename a clause in place '
                        f'— use add + delete instead)')
                if kind == 'modify' and text == first.text:
                    raise PatchIntentError('noop modification')
                ops.append(Patch(kind, tuple(ordered), before, (Clause(ordered[0], text),),
                                 tuple(ev), reason, None))
            touched.update(ordered)

    if len(touched | set(created)) > max_touched:
        raise PatchIntentError(f'patch touches {len(touched | set(created))} clauses > {max_touched}')
    if touched and touched == set(base):
        raise PatchIntentError('patch rewrites the whole skill')
    return ops, created

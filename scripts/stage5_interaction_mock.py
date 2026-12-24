"""Stage 5 targeted four-cell knowledge ablation; synthetic/offline only."""
from itertools import combinations
from random import Random
from stage5_knowledge_mock import apply_patches, compare


def interaction_skills(base, full, a, b, decisions, protected):
    """Exact operations only. Caller freezes the full skill minus these two edits.

    Fail closed when dependent edits cannot replay independently on that base.
    The committed full skill hash (not a recreated rewrite) is mandatory.
    """
    cells = {'00': base}
    for key, ops in [('10', (a,)), ('01', (b,)), ('11', (a, b))]:
        cells[key] = apply_patches(base, base.sha256, ops, decisions, protected)
    if len({s.sha256 for s in cells.values()}) != 4 or cells['11'].sha256 != full.sha256:
        raise ValueError('non-identifiable or not the actual frozen skill')
    return cells


def conflict_signals(a, b, *, trigger_overlap, scope_overlap, incompatible_rules):
    """Structural conflicts are checked; semantic labels are explicit reviewer inputs."""
    written_a = set(a.sources) | {x.clause_id for x in a.outputs}
    written_b = set(b.sources) | {x.clause_id for x in b.outputs}
    return {'shared_clause_ids': sorted(written_a & written_b),
            'touched_anchor': a.after_id in written_b or b.after_id in written_a,
            'semantic_conflict_review': (None if None in (trigger_overlap, scope_overlap, incompatible_rules)
                                         else all((trigger_overlap, scope_overlap, incompatible_rules)))}


def score_interaction(cells, s0, draws=20_000, seed=20261216):
    """Same complete cases for every contrast; distinct infra coverage counts."""
    if set(cells) != {'00', '01', '10', '11'} or draws < 2:
        raise ValueError('need four cells and bootstrap replicates')
    for values in cells.values():
        compare(s0, values)
    valid = sorted(q for q, s in s0.items() if s is not None and all(v[q] is not None for v in cells.values()))
    if not valid:
        raise ValueError('no common valid pair')
    wins = {k: {q: v[q] for q in valid} for k, v in cells.items()}
    contrasts = {}
    for u, v in combinations(sorted(wins), 2):
        contrasts[f'{v}-{u}'] = compare(wins[u], wins[v])
    diff = [wins['11'][q] - wins['10'][q] - wins['01'][q] + wins['00'][q] for q in valid]
    rng = Random(seed)
    boot = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(draws))

    def percentile(f):
        index = f * (draws - 1)
        lo = int(index)
        return boot[lo] + (boot[min(lo + 1, draws - 1)] - boot[lo]) * (index - lo)

    return {'n': len(valid), 'excluded': len(s0) - len(valid), 'common_ids': valid,
            'infra_by_cell': {k: sum(s is None for s in v.values()) for k, v in cells.items()},
            'interaction': sum(diff) / len(diff), 'ci95': [percentile(.025), percentile(.975)],
            'interaction_by_qid': dict(zip(valid, diff)), 'contrasts': contrasts,
            'only_both_rescue_ids': [q for q in valid if s0[q] == 0 and
                                     tuple(wins[k][q] for k in ('00','10','01','11')) == (0,0,0,1)],
            'both_regress_ids': [q for q in valid if s0[q] == 1 and
                                 tuple(wins[k][q] for k in ('00','10','01','11')) == (1,1,1,0)]}

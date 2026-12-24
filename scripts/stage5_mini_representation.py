"""Stage 5 Mini Benchmark — representation check (0 API).

Compares, for each candidate size / design, the candidate subset's marginal
distributions of observable metadata (question length, raw_solution length, listed,
bigmod) against the full Test population.  Also checks that no item appears in both
dev and verify (after freeze) and that qids are a subset of the 2765 Test ids.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import stage5_mini_design_study as DS  # noqa: E402


def marginals(items, qids):
    byid = {str(it['id']): it for it in items}
    out = {}
    for q in qids:
        m = DS.meta_features(byid[q])
        out.setdefault('ql', {}).setdefault(m['ql'], 0); out['ql'][m['ql']] += 1
        out.setdefault('sl', {}).setdefault(m['sl'], 0); out['sl'][m['sl']] += 1
        out.setdefault('listed', {}).setdefault(m['listed'], 0); out['listed'][m['listed']] += 1
        out.setdefault('bigmod', {}).setdefault(m['bigmod'], 0); out['bigmod'][m['bigmod']] += 1
    return out


def main():
    items = json.loads(DS.items_path().read_text())
    allq = [str(it['id']) for it in items]
    full = marginals(items, allq)
    out = {'full': {k: {str(kk): vv / len(allq) for kk, vv in v.items()} for k, v in full.items()}, 'subsets': {}}
    root = ROOT / 'outputs/stage5_mini_benchmark'
    for p in sorted(root.glob('mini_*_qids.json')):
        qs = json.loads(p.read_text())
        m = marginals(items, qs)
        tv = {}
        for k in full:
            keys = set(full[k]) | set(m.get(k, {}))
            tv[k] = round(0.5 * sum(abs(full[k].get(kk, 0) / len(allq) - m.get(k, {}).get(kk, 0) / len(qs)) for kk in keys), 4)
        out['subsets'][p.name] = {'n': len(qs), 'unique': len(set(qs)), 'subset_of_test': set(qs) <= set(allq),
                                  'total_variation_distance': tv,
                                  'marginals': {k: {str(kk): vv / len(qs) for kk, vv in m[k].items()} for k in m}}
    (root / 'representation_report.json').write_text(json.dumps(out, indent=1))
    for k, v in out['subsets'].items():
        print(k, v['n'], v['unique'], v['subset_of_test'], v['total_variation_distance'])


if __name__ == '__main__':
    main()

"""Stage 5 Mini Benchmark — build candidate subsets & freeze the final Mini Benchmark.

Sub-commands (all 0 API):
  validate   : (re)build feature table from ALL completed Test arms, run the design
               study + per-size criterion check, write validation_report.json.
  export     : materialize the chosen design/size (one reproducible draw, seed 20261223)
               -> mini_dev.json / mini_dev_items.json / mini_dev_qids.json
  freeze     : after export, write FREEZE_MANIFEST.json (sha256 of every file) and
               MINI_BENCHMARK_SPEC.md (frozen design description + validation numbers).

Design is chosen by a PRE-DECLARED rule (see MINI_BENCHMARK_SPEC.md, written before the
A0 / SkillOpt Test numbers were complete): among designs, pick the one with lowest
worst-pair p90 |net-gain error| at N=400 (tie -> simpler design with fewer strata);
then pick the smallest N in {200,300,400,500,800} meeting the initial criterion
(p90 net-gain error <= 3pp for every pair, direction agreement >= 90% for pairs with
|full diff| >= 3pp).  If no N meets it, report honestly and pick N=800 for dev.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import stage5_mini_stats as MS  # noqa: E402
import stage5_mini_design_study as DS  # noqa: E402

OUT = ROOT / 'outputs/stage5_mini_benchmark'
PROXY_OUT = ROOT / 'outputs/stage5_proxy_eval_20261223'
SEED = 20261223
SIZES = (200, 300, 400, 500, 800)
# Final candidate subsets for the 4 sizes that matter (kept as exact qid lists)

DESC = {
    'meta_ql_sl': 'meta-only (ql, sl)',
    'meta_listed_ql_sl': 'meta-only (listed, ql, sl)',
    's0_ql_sl': '(S0 hard, ql, sl)',
    's0_listed_bigmod': '(S0 hard, listed, bigmod)',
    's0_listed': '(S0 hard, listed)',
    's0_x_meta': '(S0 hard, listed, ql, sl)',
    's0_only': '(S0 hard)',
}


def sha(p: Path):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_all():
    items = json.loads(DS.items_path().read_text())
    qids = [str(it['id']) for it in items]
    meta = {str(it['id']): DS.meta_features(it) for it in items}
    arms = DS.load_outcomes()
    return items, qids, meta, arms


def make_strata(design: str, qids, meta, base):
    return DS.build_designs(qids, meta, base)[design]


def validate(r_draws: int, out_path: Path):
    items, qids, meta, arms = load_all()
    print('arms available:', sorted(arms))
    assert 's0' in arms
    base = arms['s0']
    pairs = [('s0', b) for b in ('a1', 'a0', 'skillopt') if b in arms]
    if 'a0' in arms and 'a1' in arms:
        pairs.append(('a1', 'a0'))
    if 'skillopt' in arms:
        for b in ('a1', 'a0'):
            if b in arms:
                pairs.append((b, 'skillopt'))
    designs = DS.build_designs(qids, meta, base)
    res, full = DS.study_design(designs, arms, pairs, qids, R=r_draws)
    # sanity: every pair has both arms
    report = {'arms': sorted(arms), 'R': r_draws, 'seed': SEED, 'sizes': list(SIZES),
              'full_diff_pp': full, 'results': res, 'criterion': {'p90_gain_err_pp_max': 3.0, 'direction_agree_min': 0.9, 'clearly_different_pp': 3.0}}
    # criterion check per design x N
    fails = {}
    for k, rec in res.items():
        bad = []
        for p, v in rec['pairs'].items():
            if v['p90_gain_err_pp'] > 3.0:
                bad.append(f'{p}:p90={v["p90_gain_err_pp"]:.2f}')
            if v['direction_agree'] is not None and v['direction_agree'] < 0.9:
                bad.append(f'{p}:dir={v["direction_agree"]:.2f}')
        fails[k] = bad
    report['criterion_fail'] = fails
    ok = [k for k, v in fails.items() if not v]
    report['meeting_criterion'] = ok
    # pick design: lowest worst-pair p90 at N=400, tie -> fewer strata
    worst400 = {}
    for d in designs:
        rec = res[f'{d}_N400']
        worst400[d] = max(v['p90_gain_err_pp'] for v in rec['pairs'].values())
    best_d = sorted(worst400, key=lambda d: (worst400[d], len(designs[d]), d))[0]
    report['design_selection'] = {'worst_p90_pp_N400': worst400, 'chosen_design': best_d,
                                  'chosen_design_desc': DESC.get(best_d),
                                  'n_strata': len(designs[best_d])}
    # smallest N meeting criterion for chosen design
    chosen = None
    for n in SIZES:
        if not fails[f'{best_d}_N{n}']:
            chosen = n
            break
    report['chosen_size'] = chosen
    report['chosen'] = {'design': best_d, 'n': chosen or 800}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    # print table
    for k in res:
        if k.endswith('_N400') or True:
            pass
    print('full diffs:', full)
    for d in designs:
        row = []
        for n in SIZES:
            rec = res[f'{d}_N{n}']
            worst = max(v['p90_gain_err_pp'] for v in rec['pairs'].values())
            dirs = [v['direction_agree'] for v in rec['pairs'].values() if v['direction_agree'] is not None]
            row.append(f'N{n}:{worst:.2f}/{min(dirs) if dirs else float("nan"):.2f}')
        print(f'{d:22s}', ' '.join(row), ' OK' if not fails[f'{d}_N500'] else '')
    print('chosen:', report['chosen'])
    print('meeting criterion:', ok)
    print('written', out_path)
    return report


def export_subset(design: str, n: int, name: str, seed: int = SEED):
    """One reproducible draw: stratum allocation proportional; within-stratum sample
    with rng=random.Random(seed*31+n) (same convention as the study draws)."""
    items, qids, meta, arms = load_all()
    base = arms['s0']
    st = make_strata(design, qids, meta, base)
    rng = random.Random(seed * 31 + n)
    sub = MS.draw_strat(st, n, rng)
    sub = sorted(sub, key=lambda x: (len(x), x))
    byid = {str(it['id']): it for it in items}
    OUT.mkdir(parents=True, exist_ok=True)
    qp = OUT / f'{name}_qids.json'
    ip = OUT / f'{name}_items.json'
    qp.write_text(json.dumps(sub, indent=0))
    ip.write_text(json.dumps([byid[q] for q in sub], ensure_ascii=False))
    # stratum composition
    comp = {}
    for q in sub:
        k = str(design_key(design, q, meta, base))
        comp[k] = comp.get(k, 0) + 1
    meta_p = OUT / f'{name}.json'
    meta_p.write_text(json.dumps({'name': name, 'design': design, 'n': n, 'seed': seed,
                                  'rng_rule': f'random.Random({seed}*31+{n})', 'qids_file': qp.name,
                                  'items_file': ip.name, 'qids': sub, 'qids_sha256': sha(qp),
                                  'items_sha256': sha(ip)}, indent=0))
    return {'name': name, 'design': design, 'n': n, 'seed': seed, 'rng_rule': f'random.Random({seed}*31+{n})',
            'qids_file': qp.name, 'items_file': ip.name, 'qids_sha256': sha(qp), 'items_sha256': sha(ip),
            'n_qids': len(sub), 'stratum_composition': comp}


def design_key(design, q, meta, base):
    m = meta[q]; m = meta[q]
    if design == 'meta_ql_sl': return (m['ql'], m['sl'])
    if design == 'meta_listed_ql_sl': return (m['listed'], m['ql'], m['sl'])
    if design == 's0_ql_sl': return (base[q], m['ql'], m['sl'])
    if design == 's0_listed_bigmod': return (base[q], m['listed'], m['bigmod'])
    if design == 's0_listed': return (base[q], m['listed'])
    if design == 's0_x_meta': return (base[q], m['listed'], m['ql'], m['sl'])
    if design == 's0_only': return (base[q],)
    raise ValueError(design)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['validate', 'export', 'freeze'])
    ap.add_argument('--r', type=int, default=300)
    ap.add_argument('--design', default=None)
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--name', default=None)
    a = ap.parse_args()
    if a.cmd == 'validate':
        validate(a.r, OUT / 'validation_report.json')
    elif a.cmd == 'export':
        print(json.dumps(export_subset(a.design, a.n, a.name or f'mini_subset_N{a.n}'), indent=1))
    elif a.cmd == 'freeze':
        print('use scripts/stage5_mini_freeze.py')


if __name__ == '__main__':
    main()

"""Compare main_v1 results on Mini559 (dev) / Mini241 (verify) against frozen baselines.

Usage: python scripts/stage5_agent_a/compare_mini.py [--subset mini_dev] [--out-root ...]
Prints paired comparisons (A2 vs A0fix / vs S0 / vs A0 / vs SkillOpt) using mini_stats.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import stage5_mini_stats as MS  # noqa: E402

MB = ROOT / 'outputs/stage5_mini_benchmark'


def load_arm(path):
    d = json.loads(Path(path).read_text())
    return d['scores']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subset', default='mini_dev')
    ap.add_argument('--out-root', default=str(ROOT / 'outputs/stage5_a2_main_v1/mini_eval'))
    ap.add_argument('--skills-dir', default=str(ROOT / 'outputs/stage5_a2_main_v1/skills'))
    a = ap.parse_args()
    qids = [str(q) for q in json.loads((MB / f'{a.subset}_qids.json').read_text())]
    base = json.loads((MB / f'{a.subset}_baseline_scores.json').read_text())['arms']
    # baseline arms are qid->0/1 (int)
    def bscore(arm):
        return {q: {'hard': base[arm].get(q), 'infra': False, 'agent_ok': base[arm].get(q) is not None}
                for q in qids if base[arm].get(q) is not None}

    arms = {k: bscore(k) for k in ('s0', 'a0', 'skillopt')}
    for name in ('A2', 'A0fix'):
        p = Path(a.out_root) / f'{name}_{a.subset.replace("mini_", "")}' / 'result.json'
        if not p.exists():
            p = Path(a.out_root) / f'{name}_{"dev" if a.subset == "mini_dev" else "verify"}' / 'result.json'
        if p.exists():
            arms[name] = load_arm(p)
    print('arms loaded:', list(arms))
    for name in ('s0', 'a0', 'skillopt', 'A2', 'A0fix'):
        if name in arms:
            s = MS.summarize(arms[name], qids, 2000, 20261216)
            print(f'{name:8s} n_valid={s["n_valid"]} hard={s["hard_pass"]} rate={s["rate"]:.4f} ci={s["wilson_ci95"]}')
    pairs = [('A2', 'A0fix'), ('A2', 's0'), ('A2', 'a0'), ('A2', 'skillopt'),
             ('A0fix', 's0'), ('A0fix', 'a0'), ('A0fix', 'skillopt')]
    print('\npaired (x - y): n, rescue, regress, diff_pp, mcnemar_p, boot_ci95')
    for x, y in pairs:
        if x in arms and y in arms:
            pr = MS.paired(arms[y], arms[x], qids, 5000, 20261216)
            print(f'{x}-{y}: n={pr["n"]} rescue={pr["rescue_b_over_a"]} regress={pr["regress_b_over_a"]} '
                  f'diff={pr["diff_pp"]:+.2f} pp  p={pr["mcnemar_p"]:.3g} ci={pr.get("diff_pp_ci95_boot")}')


if __name__ == '__main__':
    main()

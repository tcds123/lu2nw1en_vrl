"""Stage 5 Mini Benchmark — freeze step (0 API).

Run AFTER `stage5_mini_benchmark.py validate` (4 arms complete).  Reads
outputs/stage5_mini_benchmark/validation_report.json, and:
  1. computes the chosen design / size per the pre-declared rule (already in report);
  2. exports the chosen subset as mini_dev_N<size>_{qids,items}.json (one reproducible
     draw, seed 20261223); also exports the sub-sizes 200/300/400/500/800 for reference
     (mini_cand_N<size>_{qids,items}.json) — only ONE of them is frozen as the Mini
     Benchmark, the others are NOT used for evaluation.
  3. optionally splits the chosen subset into disjoint dev (70%) / verify (30%) by a
     stratified deterministic split (seed 20261223) -> mini_dev / mini_verify files;
  4. writes FREEZE_MANIFEST.json (sha256 of everything) and MINI_BENCHMARK_SPEC.md.

Usage: python scripts/stage5_mini_freeze.py [--split-dev-frac 0.7]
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
import stage5_mini_benchmark as MB  # noqa: E402
import stage5_mini_stats as MS  # noqa: E402

OUT = MB.OUT
SEED = 20261223


def sha(p: Path):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split-dev-frac', type=float, default=0.7)
    ap.add_argument('--no-split', action='store_true')
    a = ap.parse_args()
    rep_p = OUT / 'validation_report.json'
    rep = json.loads(rep_p.read_text())
    design = rep['design_selection']['chosen_design']
    n = rep['chosen']['n']
    items, qids, meta, arms = MB.load_all()
    base = arms['s0']
    print(f'chosen design={design} N={n}; arms={rep["arms"]}')
    # export chosen subset (same rng convention as study draws)
    chosen = MB.export_subset(design, n, f'mini_final_N{n}', seed=SEED)
    # also reference candidates at all sizes (not frozen as eval set; exported for transparency)
    cands = {}
    for sz in MB.SIZES:
        cands[sz] = MB.export_subset(design, sz, f'mini_cand_N{sz}', seed=SEED)
    # dev/verify split of the chosen subset, stratified by stratum key (proportional)
    split = None
    if not a.no_split:
        st = MB.make_strata(design, qids, meta, base)
        sk = {}
        for k, pool in st.items():
            for q in pool:
                sk[q] = k
        from collections import defaultdict
        groups = defaultdict(list)
        for q in chosen['qids'] if isinstance(chosen, dict) and 'qids' in chosen else json.loads((OUT / chosen['qids_file']).read_text()):
            groups[str(sk[q])].append(q)
        rng = random.Random(SEED * 7 + n)
        verify = []
        dev = []
        for k in sorted(groups, key=str):
            pool = sorted(groups[k], key=lambda x: (len(x), x))
            rng.shuffle(pool)
            nv = int(round((1 - a.split_dev_frac) * len(pool)))
            verify.extend(pool[:nv]); dev.extend(pool[nv:])
        dev.sort(key=lambda x: (len(x), x)); verify.sort(key=lambda x: (len(x), x))
        byid = {str(it['id']): it for it in items}
        for name, qs in (('mini_dev', dev), ('mini_verify', verify)):
            (OUT / f'{name}_qids.json').write_text(json.dumps(qs, indent=0))
            (OUT / f'{name}_items.json').write_text(json.dumps([byid[q] for q in qs], ensure_ascii=False))
            (OUT / f'{name}.json').write_text(json.dumps({
                'name': name, 'design': design, 'seed': SEED, 'qids': qs, 'items_file': f'{name}_items.json',
                'items_sha256': sha(OUT / f'{name}_items.json'), 'source': f'mini_final_N{n}_qids.json',
                'split_rule': f'per-stratum shuffle random.Random({SEED}*7+{n}), first {1-a.split_dev_frac:.0%} -> verify',
            }, indent=0))
        split = {'dev': len(dev), 'verify': len(verify), 'dev_verify_overlap': len(set(dev) & set(verify)),
                 'dev_sha256': sha(OUT / 'mini_dev_qids.json'), 'verify_sha256': sha(OUT / 'mini_verify_qids.json')}
    # manifest
    files = sorted(p.name for p in OUT.iterdir() if p.is_file() and p.name not in ('FREEZE_MANIFEST.json', 'all4_run.log'))
    manifest = {
        'frozen_at': '2026-12-23', 'design': design, 'design_desc': MB.DESC.get(design, design), 'n': n,
        'seed': SEED, 'arms_used_for_validation': rep['arms'], 'split': split,
        'files': {f: sha(OUT / f) for f in files},
        'rule': 'p90 |net-gain error| <= 3pp for all available pairs; direction agreement >= 90% for pairs with |full diff| >= 3pp',
    }
    (OUT / 'FREEZE_MANIFEST.json').write_text(json.dumps(manifest, indent=1))
    # spec md
    lines = [f'# Mini Benchmark — 冻结规格 (2026-12-23)', '',
             f'- **设计**: `{design}` — {MB.DESC.get(design, design)}; **N = {n}**',
             f'- **种子**: {SEED}; **用于验证的四臂**: {", ".join(rep["arms"])}',
             f'- **判据**: {manifest["rule"]}', '',
             '## 全量配对差 (pp)', '',
             '| 配对 | 全量差 |', '|---|---|']
    for k, v in rep['full_diff_pp'].items():
        lines.append(f'| {k} | {v:+.2f} |')
    lines += ['', '## 验证结果（p90 净收益误差 / 方向一致率；方向一致率仅对 |差|≥3pp 的配对定义）', '',
              '| 设计 | N200 | N300 | N400 | N500 | N800 |', '|---|---|---|---|---|---|']
    for d in [k for k in {r['design'] for r in rep['results'].values()}]:
        cells = []
        for sz in MB.SIZES:
            rec = rep['results'][f'{d}_N{sz}']
            worst = max(v['p90_gain_err_pp'] for v in rec['pairs'].values())
            dirs = [v['direction_agree'] for v in rec['pairs'].values() if v['direction_agree'] is not None]
            ds = f'{min(dirs):.2f}' if dirs else 'NA'
            cells.append(f'{worst:.2f}pp / {ds}')
        lines.append(f'| {d} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## 冻结文件', '', f'- `mini_final_N{n}_qids.json` / `mini_final_N{n}_items.json` (qids + 完整题目数据)',
              f'- `mini_dev_qids.json` / `mini_dev_items.json` (dev, {split["dev"] if split else "-"} 题) 与 `mini_verify_qids.json` / `mini_verify_items.json` (verify, {split["verify"] if split else "-"} 题)，两者不相交',
              '- `mini_cand_N*_qids.json` / `mini_cand_N*_items.json`：同设计其它规模的参考候选（不用于评测）',
              '- `validation_report.json`：完整数字；`FREEZE_MANIFEST.json`：全部 sha256', '',
              '## 使用入口', '', '```bash',
              'python scripts/stage5_mini_eval.py --skill <new_skill.md> --subset mini_dev.json --out-root outputs/stage5_mini_eval_XXXX',
              'python scripts/stage5_mini_stats.py --results <arm>/result.json --baseline <s0_arm>/result.json',
              '```', '',
              '规则：每日迭代只看 dev；只有明显可靠的候选才在 verify 上确认；最终公平比较以全量 Test（或冻结的正式评测）为准。']
    (OUT / 'MINI_BENCHMARK_SPEC.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'design': design, 'n': n, 'split': split, 'files': len(manifest['files'])}, indent=1))


if __name__ == '__main__':
    main()

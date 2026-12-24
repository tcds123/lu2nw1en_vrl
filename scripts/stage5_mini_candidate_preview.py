"""Stage 5 Mini Benchmark — preliminary report (0 API, S0 + A1 only).

Writes outputs/stage5_proxy_eval_20261223/PRELIM_REPORT.md summarizing the phase-1 /
phase-2 design study and synthetic-power results obtained while A0 and SkillOpt Test
evaluations are still running.  The FINAL report is docs/mini_benchmark_report.md,
written after the 4-arm validation.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/stage5_proxy_eval_20261223'


def main():
    p1 = json.loads((OUT / 'phase1_results.json').read_text())
    p2 = json.loads((OUT / 'phase2_results.json').read_text())
    sim = json.loads((OUT / 'phase2_sim.json').read_text())
    L = ['# Mini Benchmark 预研报告 (S0 + A1, 0 API, 2026-12-23)', '',
         '全量 Test: S0 = 1607/2765 = 0.5812, A1 = 1591/2765 = 0.5754, 差 −0.58pp (McNemar 不显著). '
         'S0/A1 逐题不一致 522 题 (18.9%). 全量差 <3pp, 方向一致率对这对无意义, 只报告 p90 误差。', '',
         '## 设计 × 规模: p90 |配对净收益误差| (pp) 与方向一致率', '',
         '| 设计 | N | p90 gain err | p90 (post-stratified) | 方向一致率 |', '|---|---|---|---|---|']
    for k in ('meta_ql_sl', 's0_ql', 's0_ql_sl'):
        for n in (200, 300, 400, 500, 800):
            v = p2[f'{k}_N{n}']
            L.append(f"| {k} | {n} | {v['gain_p90']*100:.2f} | {v['gain_p90_ps']*100:.2f} | {v['sign']:.2f} |")
    L += ['', '## 合成「明确不同」配对 (假设 +delta pp; 只翻 S0-fail → pass)', '',
          '| 设计 | N | delta 3pp: p90/方向 | delta 5pp | delta 10pp |', '|---|---|---|---|---|']
    for k in ('meta_ql_sl', 's0_ql', 's0_ql_sl'):
        for n in (200, 300, 400, 500, 800):
            cells = []
            for d in (3, 5, 10):
                v = sim[f'{k}_N{n}_delta{d}pp']
                cells.append(f"{v['p90']*100:.2f}pp / {v['sign']:.2f}")
            L.append(f'| {k} | {n} | ' + ' | '.join(cells) + ' |')
    L += ['', '## 初步结论',
          '- 现有两臂差太小 (−0.58pp), 所有规模的「方向一致率」都低 (0.55~0.76), 不能用来选规模; 需等 A0 / SkillOpt 提供「明确不同」的配对后再判据。',
          '- 合成 +3pp 效应下, N=200 的 p90 误差 ~2.0pp (已 ≤3pp), N=400 ~1.25pp; +10pp 下 N=200 ~3.0pp。按 p90 ≤3pp 判据, N=200 在「大差异」配对下可达标, 中等差异 (3pp) 需要 N≥300~400。',
          '- 以 S0 结果分层的设计 (s0_ql_sl / s0_ql) 使 S0 自身的准确率误差几乎为 0 (任意 N), 对「相对 S0 的增益」的估计也更稳 (gain err: s0_ql_sl 400 = 2.92pp vs meta 3.33pp)。',
          '- 抽样分层的「s0」键是 S0 参照臂结果 (协议可见), 不是被评 skill 的信息; 对任何新 skill 的评测保持固定。']
    (OUT / 'PRELIM_REPORT.md').write_text('\n'.join(L) + '\n')
    print('written', OUT / 'PRELIM_REPORT.md')


if __name__ == '__main__':
    main()

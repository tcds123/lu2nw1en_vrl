"""Stage 5 Mini Benchmark — final report (0 API).  Run after stage5_mini_freeze.py.

Reads outputs/stage5_mini_benchmark/validation_report.json, FREEZE_MANIFEST.json,
MINI_BENCHMARK_SPEC.md, representation_report.json and the Test analysis, and writes
docs/mini_benchmark_report.md.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MB = ROOT / 'outputs/stage5_mini_benchmark'
TEST = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'


def main():
    rep = json.loads((MB / 'validation_report.json').read_text())
    man = json.loads((MB / 'FREEZE_MANIFEST.json').read_text())
    rep_rep = json.loads((MB / 'representation_report.json').read_text()) if (MB / 'representation_report.json').exists() else {}
    ta = json.loads((TEST / 'test_analysis.json').read_text()) if (TEST / 'test_analysis.json').exists() else {}
    sizes = rep['sizes']
    designs = sorted({r['design'] for r in rep['results'].values()})
    L = ['# Mini Benchmark 构建报告 (Stage 5 APPS-Plus, 2026-12-23, 全程 0 API)', '',
         '## 1. 全量 Test 四臂结果 (正式协议，已冻结)', '']
    if ta:
        L += ['| arm | n | hard pass | rate | 95% Wilson CI |', '|---|---|---|---|---|']
        for a, v in ta.get('arms', {}).items():
            L.append(f"| {a} | {v.get('n')} | {v.get('hard_pass')} | {v.get('rate',0):.4f} | [{v.get('wilson_lo',0):.4f}, {v.get('wilson_hi',0):.4f}] |")
        L += ['', '### 配对对比 (全量 2765, 20k bootstrap + exact McNemar)', '',
              '| 配对 | rescue | regress | diff (pp) | 95% CI | McNemar p |', '|---|---|---|---|---|---|']
        for k, v in ta.get('pairs', {}).items():
            a, _, b = k.partition('_vs_')
            # b_only_x = x pass & y fail = rescue of x over y
            L.append(f"| {k} | {v.get('b_only_x')} | {v.get('c_only_y')} | {v.get('diff_pp'):+.2f} | [{v.get('ci95_lo_pp'):+.2f}, {v.get('ci95_hi_pp'):+.2f}] | {v.get('mcnemar_p')} |")
        L += ['', '说明: `x_vs_y` 的 diff = mean(x) − mean(y); `b_only_x` 为仅 x 通过 (对 x 的救回 / 对 y 的回归)。', '']
    L += ['## 2. 设计选择 (按预先写死的判据)', '',
          f"- 判据: p90 |配对净收益误差| ≤ 3pp (所有可用配对), 方向一致率 ≥ 90% (仅 |全量差| ≥ 3pp 的配对)",
          f"- 全量差 (pp): {json.dumps(rep['full_diff_pp'])}",
          f"- N=400 时各设计 worst-pair p90 (pp): {json.dumps({k: round(v,2) for k,v in rep['design_selection']['worst_p90_pp_N400'].items()})}",
          f"- 选中设计: `{man['design']}` — {man.get('design_desc','')}; 选中规模: **N = {man['n']}**",
          f"- 满足判据的设计×规模: {rep.get('meeting_criterion')}", '',
          '## 3. 设计 × 规模 验证表 (p90 净收益误差 pp / 方向一致率)', '']
    # build compact table per design and pair
    for d in designs:
        L += [f'### {d}', '', '| N | ' + ' | '.join(sorted(rep['results'][f'{d}_N{sizes[0]}']['pairs'].keys())) + ' |', '|---|' + '---|' * len(rep['results'][f'{d}_N{sizes[0]}']['pairs'])]
        for n in sizes:
            rec = rep['results'][f'{d}_N{n}']
            cells = []
            for p in sorted(rec['pairs']):
                v = rec['pairs'][p]
                ds = 'NA' if v['direction_agree'] is None else f"{v['direction_agree']:.2f}"
                cells.append(f"{v['p90_gain_err_pp']:.2f} / {ds}")
            L.append(f'| {n} | ' + ' | '.join(cells) + ' |')
        L.append('')
    if rep_rep.get('subsets'):
        L += ['## 4. 代表性检查 (与全量 Test 的边缘分布 TV 距离)', '', '| 子集 | n | TV(ql) | TV(sl) | TV(listed) | TV(bigmod) |', '|---|---|---|---|---|---|']
        for k, v in rep_rep['subsets'].items():
            tv = v['total_variation_distance']
            L.append(f"| {k} | {v['n']} | {tv.get('ql')} | {tv.get('sl')} | {tv.get('listed')} | {tv.get('bigmod')} |")
        L.append('')
    L += ['## 5. 冻结产物与使用方式', '',
          f"- 设计 `{man['design']}` (层 = {man.get('design_desc','')}), N = {man['n']}; dev/verify 切分: {json.dumps(man.get('split'))}",
          '- 文件: `outputs/stage5_mini_benchmark/` 下 `mini_final_N*.json`, `mini_dev*`, `mini_verify*`, `mini_cand_N*`, `validation_report.json`, `FREEZE_MANIFEST.json`, `MINI_BENCHMARK_SPEC.md`。',
          '- 基线: `mini_dev_baseline_scores.json` / `mini_verify_baseline_scores.json` 附上 S0 (及 A1/A0/SkillOpt) 在相同 qid 上的正式 Test 逐题 hard 结果，新 Skill 评测可直接配对比较无需重跑 S0。',
          '- 任意新 Skill 的小型评测入口: `python scripts/stage5_mini_eval.py --skill <skill.md> --subset outputs/stage5_mini_benchmark/mini_dev.json --out-root <dir>`; 统计: `python scripts/stage5_mini_stats.py --results <arm>/result.json --baseline <s0>/result.json`。',
          '- 每日迭代只看 dev；只有明显可靠候选才看 verify；最终确认用全量 Test (或冻结的正式评测)。',
          '- 抽样/判据/统计脚本: `scripts/stage5_mini_{stats,design_study,benchmark,freeze,eval,representation}.py`; 预研脚本 `stage5_proxy_build_phase{1,2}.py`。',
          '- 数据边界: 未根据任何子集是否有利于 Evolver 挑题; 分层变量只用题目元特征 (ql/sl/listed/bigmod) 与协议可见的 S0 参照臂; 未访问任何新 API。', '']
    (ROOT / 'docs/mini_benchmark_report.md').write_text('\n'.join(L) + '\n')
    print('written docs/mini_benchmark_report.md')


if __name__ == '__main__':
    main()

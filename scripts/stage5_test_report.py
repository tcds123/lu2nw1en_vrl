"""Generate final Test report markdown from TEST_EVAL/test_analysis.json (0 API)."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'


def main():
    a = json.loads((OUT / 'test_analysis.json').read_text())
    lines = ['# Stage 5 v3 正式 Test 评测报告（2765 题，冻结协议）', '',
             f"- 协议：`outputs/stage5_formal_20261219/TEST_PROTOCOL_FROZEN.md` SHA `{a.get('protocol_sha256')}`",
             f"- 共同有效题集 n={a['common_valid_n']}；bootstrap 20,000（种子 20261216）", '',
             '## 1. 各臂准确率', '', '| 臂 | n | 有效 ok | infra | hard 通过 | 准确率 | Wilson 95% CI | 调用 |', '|---|---|---|---|---|---|---|---|']
    for arm, s in a['arms'].items():
        lines.append(f"| {arm} | {s['n']} | {s['n_ok']} | {s['n_infra']} | {s.get('n_hard', s.get('hard_pass'))} | "
                     f"{s['rate']*100:.2f}% | [{s['wilson_lo']*100:.2f}, {s['wilson_hi']*100:.2f}] | {s['calls']} |")
    if a.get('paired_common'):
        lines += ['', f"### 共同有效集（n={a['common_valid_n']}，四臂同口径）", '',
                  '| 臂 | hard 通过 | 准确率 | Wilson 95% CI |', '|---|---|---|---|']
        for arm, s in a['paired_common'].items():
            lines.append(f"| {arm} | {s['hard_pass_common']} | {s['rate_common']*100:.2f}% | "
                         f"[{s['wilson_lo_common']*100:.2f}, {s['wilson_hi_common']*100:.2f}] |")
        lines += ['', '> 各臂 n 均为 2765（infra 0），仅 skillopt 有 1 题 infra（qid 6627）→ 共同有效集 2764。',
                  '> 上表「各臂准确率」为各臂自身有效集（n_ok）口径；配对比较与本节为共同有效集口径。']
    def fmt_p(v):
        try:
            return format(v['mcnemar_p'], '.2e')
        except (TypeError, ValueError):
            return str(v['mcnemar_p'])

    lines += ['', '## 2. 配对比较（逐题 hard，共同有效集）', '',
              '| 对比 | b (仅前者过) | c (仅后者过) | diff (pp) | 95% CI (pp) | McNemar p |', '|---|---|---|---|---|---|']
    for k, v in a['pairs'].items():
        lines.append(f"| {k} | {v['b_only_x']} | {v['c_only_y']} | {v['diff_pp']} | "
                     f"[{v['ci95_lo_pp']}, {v['ci95_hi_pp']}] | {fmt_p(v)} |")
    lines += ['', '## 3. 相对 S₀ 分层', '']
    for arm, v in a['layered_vs_s0'].items():
        lines.append(f"- {arm}: S₀-pass 保持 {v['s0_pass_kept']}；S₀-fail 救回 {v['s0_fail_rescued']}")
    lines += ['', '## 4. 推理成本', '', '| 臂 | 调用 | 输入 tokens | 输出 tokens | 平均每题 tokens |', '|---|---|---|---|---|']
    for arm, c in a['cost'].items():
        lines.append(f"| {arm} | {c['calls']} | {c['in_tokens']} | {c['out_tokens']} | {c['avg_total_per_item']} |")
    lines += ['', '## 5. 预注册验收判据核对', '']
    p10 = a['pairs'].get('a1_vs_a0')
    if p10:
        lines.append(f"- A1−A0: {p10['diff_pp']}pp, CI [{p10['ci95_lo_pp']}, {p10['ci95_hi_pp']}], p={p10['mcnemar_p']} → "
                     + ('满足' if (p10['diff_pp'] >= 3 and p10['ci95_lo_pp'] > 0 and p10['mcnemar_p'] < 0.05) else '不满足') + ' ①≥+3pp/CI>0/p<.05')
    for k in ('a1_vs_skillopt', 'a0_vs_skillopt'):
        if k in a['pairs']:
            v = a['pairs'][k]
            lines.append(f"- {k}: {v['diff_pp']}pp, CI [{v['ci95_lo_pp']}, {v['ci95_hi_pp']}], p={fmt_p(v)}")
    (OUT / 'TEST_REPORT.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

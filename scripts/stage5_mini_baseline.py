"""Stage 5 Mini Benchmark — baseline (S0) score attachment (0 API).

After the Mini Benchmark is frozen, attach the already-computed formal Test scores of
S0 (protocol reference arm) to the mini_dev / mini_verify qid lists, so a new skill's
mini evaluation can be compared pairwise against S0 without re-running S0.
Also attaches A1 / A0 / SkillOpt Test scores on the same qids for reference (validation).
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MB = ROOT / 'outputs/stage5_mini_benchmark'
T = ROOT / 'outputs/stage5_formal_20261219/TEST_EVAL'
ARMS = ('s0', 'a1', 'a0', 'skillopt')


def main():
    for name in ('mini_dev', 'mini_verify'):
        qp = MB / f'{name}_qids.json'
        if not qp.exists():
            continue
        qs = [str(q) for q in json.loads(qp.read_text())]
        out = {'subset': name, 'n': len(qs), 'arms': {}}
        for a in ARMS:
            p = T / f'result_{a}.json'
            if not p.exists():
                continue
            sc = json.loads(p.read_text())['scores']
            out['arms'][a] = {q: {'hard': sc[q]['hard'], 'agent_ok': sc[q]['agent_ok'], 'infra': sc[q]['infra']}
                              for q in qs if q in sc}
        (MB / f'{name}_baseline_scores.json').write_text(json.dumps({'subset': name, 'qids': qs,
            'source': 'formal Test result_<arm>.json (same qid, same protocol)',
            'arms': {a: {q: int(v['hard'] == 1) if (v['agent_ok'] and not v['infra'] and v['hard'] is not None) else None
                         for q, v in out['arms'].get(a, {}).items()} for a in out['arms']}}))
        print(name, {a: sum(1 for v in out['arms'][a].values() if v['hard'] == 1) for a in out['arms']})


if __name__ == '__main__':
    main()

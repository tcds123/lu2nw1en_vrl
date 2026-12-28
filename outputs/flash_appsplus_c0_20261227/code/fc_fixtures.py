#!/usr/bin/env python3
"""Offline synthetic fixture suite for the C0 judge (0 API, chroot jail).

Covers: stdin, class method, top-level function, argument unpacking (quoted strings, nested lists,
single-element list expected), bool strict comparison, code-extraction failure (empty output),
timeout, crash / syntax error, extra output (prose around code block).
"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, '/data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227/code')
import fc_contract as C  # noqa: E402

ITEMS = {str(x['id']): x for x in json.load(open('/data/zhuldz/lunwen/data/appsplus_seed42_boltonsplit/test/items.json'))}

CASES = [
    # (name, qid, response text, expect hard)
    ('class_correct', '6809', "```python\nclass Solution:\n    def divide(self, dividend, divisor):\n        return 3\n```", 1),
    ('class_wrong_value', '6809', "```python\nclass Solution:\n    def divide(self, dividend, divisor):\n        return 4\n```", 0),
    ('class_stdin_style', '6809', "```python\nprint(3)\n```", 0),
    ('class_quoted_args', '1626', "```python\nclass Solution:\n    def shortestPathAllKeys(self, grid):\n        return 8\n```", 1),
    ('class_bool_strict', '2126', "```python\nclass Solution:\n    def isMatch(self, s, p):\n        return False\n```", 1),
    ('class_bool_int_not_bool', '2126', "```python\nclass Solution:\n    def isMatch(self, s, p):\n        return 0\n```", 0),
    ('fn_correct', '954', "```python\ndef exp_sum(n):\n    dp = [0] * (n + 1); dp[0] = 1\n    for k in range(1, n + 1):\n        for s in range(k, n + 1):\n            dp[s] += dp[s - k]\n    return dp[n]\n```", 1),
    ('fn_wrong', '954', "```python\ndef exp_sum(n):\n    return 0\n```", 0),
    ('fn_extract_failure_empty', '954', "", 0),
    ('fn_syntax_error', '954', "```python\ndef exp_sum(n):\n    return ((\n```", 0),
    ('fn_timeout', '954', "```python\ndef exp_sum(n):\n    while True:\n        pass\n```", 0),
    ('fn_prose_around_code', '954', "Here is my solution:\n\n```python\ndef exp_sum(n):\n    dp = [0] * (n + 1); dp[0] = 1\n    for k in range(1, n + 1):\n        for s in range(k, n + 1):\n            dp[s] += dp[s - k]\n    return dp[n]\n```\n\nHope this helps.\n", 1),
    ('stdin_wrong', '2801', "```python\nprint(0)\n```", 0),
    ('stdin_extra_output', '2801', "```python\nprint(2)\nprint(1)\nprint('extra')\n```", 0),
    ('stdin_empty', '2801', "", None),  # extraction failure -> infra=True -> hard=None
]


def main():
    out = []
    for name, qid, text, expect in CASES:
        it = ITEMS[qid]
        r = C.judge_c0(it, text)
        ok = (r['hard'] == expect)
        out.append({'name': name, 'qid': qid, 'shape': C.item_shape(it), 'expect_hard': expect,
                    'hard': r['hard'], 'ok': ok, 'reason': r['reason'][:120], 'route': r['route']})
        print(('PASS ' if ok else 'FAIL ') + name, r['hard'], r['reason'][:80])
    summ = {'n': len(out), 'all_ok': all(o['ok'] for o in out), 'cases': out}
    json.dump(summ, open('/data/zhuldz/lunwen/outputs/flash_appsplus_c0_20261227/state/fixtures.json', 'w'), indent=1)
    print(json.dumps({k: summ[k] for k in ('n', 'all_ok')}))
    return 0 if summ['all_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())

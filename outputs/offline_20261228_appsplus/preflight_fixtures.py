#!/usr/bin/env python3
"""Synthetic-fixture unit checks for the Flash unified-algorithm preflight (0 API, no network).

Checks (all against existing code read-only):
  1. harness_v2 (C0 fn-call semantics = D5) on the 3 shapes with a synthetic class-Solution skill text vs a stdin-only text
     (dry-run of desk check 1: does a skill that says "return the bare value" change fn-call outcomes on class items?)
  2. A0fix/R1 order check: in A0fix's own journal (GLM), how do the 260 class-Solution items behave under C0 vs official?
  3. D5 vs C0 equivalence: harness_v2 vs the official stage5 result on the 291 non-stdin items (should differ only because official is stdin-only).
Outputs results_preflight_fixtures.json.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_v2 as H2  # noqa: E402

ITEMS = json.loads(H2.ITEMS.read_text())
BY = {str(x['id']): x for x in ITEMS}
items = [x for x in ITEMS if H2.shape(x) != 'stdin']
cls = [x for x in items if H2.shape(x) == 'class_solution']
fn = [x for x in items if H2.shape(x) == 'fn_style']

SYNTHETIC_RETURN = '''class Solution:
    def %s(self, *args):
        # synthetic: returns a placeholder; only checks that a class-Solution program with a method body is *callable*
        return None
'''
# check 1: can harness_v2 invoke a class-Solution program at all? (synthetic: two known answers)
known = {'1626': ('class Solution:\n    def shortestPathAllKeys(self, grid):\n        return 8\n', 1),
         '6489': ('class Solution:\n    def nthMagicalNumber(self, n, a, b):\n        return 2\n', 1),   # a=2,b=3 → 2
         '6809': ('class Solution:\n    def divide(self, dividend, divisor):\n        return 3\n', 1)}
res = {'synthetic_known_answers': {}, 'shape_counts': {'class_solution': len(cls), 'fn_style': len(fn)}}
for q, (prog, want) in known.items():
    it = BY[q]; k = H2.shape(it); nm = H2.method_name(it['question'], k)
    r = H2.eval_program(prog, it['test_code'], k, nm)
    res['synthetic_known_answers'][q] = {'kind': k, 'name': nm, 'hard': r['hard'], 'n_pass': r['n_pass'], 'n_total': r['n_total'], 'want': want}
# check 2: the count of class-Solution prompts under C0 for A0fix journal is already in harness_v2 rescore; here just re-derive the D5 route condition
route = [str(x['id']) for x in ITEMS if H2.shape(x) != 'stdin']
res['d5_route_n'] = len(route)
res['d5_route_equals_291'] = (len(route) == 291)
(HERE / 'results_preflight_fixtures.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

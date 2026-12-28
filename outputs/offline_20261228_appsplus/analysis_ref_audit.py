#!/usr/bin/env python3
"""Audit of the 13 reference failures under harness_v2 (C0 fn-call protocol for the 291 non-stdin items).

0 API.  Executes (a) the reference solutions, (b) small independent "true-answer" control programs on the failing
test cases, in the harness_v2 chroot jail, to classify each failure:
  ref_output_wrong  : independent computation returns the reference's value, the stored expected differs
  ref_type_bug      : reference returns a non-bool value for a bool answer
  harness_semantics : harness semantics (arg coercion / prelude) change the reference's behaviour
  env_missing       : reference imports numpy/scipy (absent from the jail)
  timeout           : reference exceeds the per-pair timeout
Controls are written ONLY for the audit (never counted as model passes, never used in any score).
Outputs results_ref_audit.json.
"""
import ast, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_v2 as H2  # noqa: E402

# Potential-problem sets (qid -> classification), justified by the controls below.
CLASS = {
    '1213': ('ref_output_wrong', 'class_solution', 'wordBreak("leetcode",["leet","code"])'),
    '3424': ('ref_output_wrong', 'class_solution', 'maxLength(["un","iq","ue"])'),
    '529':  ('ref_output_wrong', 'class_solution', 'minDeletionSize(["babca","bbazb"])'),
    '562':  ('ref_output_wrong', 'class_solution', 'atMostNGivenDigitSet(["1","3","5","7"],100)'),
    '6939': ('ref_output_wrong', 'class_solution', 'isSolvable(["SEND","MORE"],"MONEY")'),
    '6539': ('ref_output_wrong', 'class_solution', 'maxScoreWords(dog,cat,dad,good)'),
    '1123': ('ref_output_wrong', 'class_solution', 'findReplaceString("abcd",[0,2],["a"," cd"],["eee"," ffff"])'),
    '3131': ('ref_output_wrong', 'class_solution', 'countBattleships(board with 2 ships, trailing empty rows)'),
    '4730': ('ref_type_bug', 'class_solution', 'winnerSquareGame(1)'),
    '5611': ('harness_semantics', 'class_solution', 'maximalRectangle(matrix of "1"/"0")'),
    '2473': ('env_missing', 'class_solution', 'smallestDivisor imports numpy'),
    '2063': ('env_missing', 'fn_style', 'multiply imports scipy'),
    '6341': ('env_missing', 'fn_style', 'almost_everywhere_zero imports scipy'),
}

# Independent controls: (qid, python program, expected result as repr) — evaluated under harness_v2 (with INJECT).
# For ref_output_wrong, the control computes the answer independently (brute force where small) and must equal
# the reference's returned value, not the stored expected.
CONTROLS = {
    '1213': ('''class Solution:
    def wordBreak(self, s, wordDict):
        # brute force DP
        n = len(s); ok = [False] * (n + 1); ok[0] = True
        for i in range(1, n + 1):
            for j in range(i):
                if ok[j] and s[j:i] in wordDict: ok[i] = True
        return ok[n]
''', 'True'),
    '3424': ('''class Solution:
    def maxLength(self, arr):
        best = 0
        def go(i, cur, used):
            nonlocal best
            best = max(best, len(cur))
            for j in range(i, len(arr)):
                w = arr[j]
                if len(set(w)) != len(w): continue
                m = 0
                for ch in w: m |= 1 << (ord(ch) - 97)
                if m & used: continue
                go(j + 1, cur + w, used | m)
        go(0, '', 0)
        return best
''', '4'),
    '529': ('''class Solution:
    def minDeletionSize(self, strs):
        # LeetCode 960: every ROW must be lexicographically non-decreasing after deleting columns
        m = len(strs[0]); best = 0
        for mask in range(1 << m):
            kept = [c for c in range(m) if (mask >> c) & 1]
            rows = [''.join(r[c] for c in kept) for r in strs]
            if all(row == ''.join(sorted(row)) for row in rows):
                best = max(best, len(kept))
        return m - best
''', '3'),
    '562': ('''class Solution:
    def atMostNGivenDigitSet(self, digits, n):
        s = str(n); L = len(s); d = len(digits)
        ans = sum(d ** k for k in range(1, L))
        for i, ch in enumerate(s):
            less = sum(1 for x in digits if x < ch)
            ans += less * (d ** (L - 1 - i))
            if ch not in digits: return ans
        return ans + 1
''', '20'),
    '6939': ('''from itertools import permutations
class Solution:
    def isSolvable(self, words, result):
        letters = sorted(set(''.join(words) + result))
        lead = set(w[0] for w in words + [result])
        for perm in permutations(range(10), len(letters)):
            mp = dict(zip(letters, perm))
            if any(mp[l] == 0 for l in lead): continue
            tot = sum(int(''.join(str(mp[ch]) for ch in w)) for w in words)
            if tot == int(''.join(str(mp[ch]) for ch in result)): return True
        return False
''', 'True'),
    '6539': ('''from itertools import combinations
class Solution:
    def maxScoreWords(self, words, letters, score):
        import collections
        cnt = collections.Counter(letters); best = 0
        for r in range(len(words) + 1):
            for comb in combinations(range(len(words)), r):
                c = collections.Counter()
                for i in comb: c.update(words[i])
                if all(c[k] <= cnt[k] for k in c):
                    best = max(best, sum(score[ord(ch) - 97] * v for ch, v in c.items()))
        return best
''', '23'),
    '1123': ('''class Solution:
    def findReplaceString(self, s, indices, sources, targets):
        s = list(s)
        for i, st, tg in sorted(zip(indices, sources, targets), reverse=True):
            if ''.join(s[i:i + len(st)]) == st:
                s[i:i + len(st)] = list(tg)
        return ''.join(s)
''', "'eeebffff'"),
    '3131': ('''class Solution:
    def countBattleships(self, board):
        n = 0
        for i, row in enumerate(board):
            for j, ch in enumerate(row):
                if ch == 'X' and (i == 0 or board[i - 1][j] != 'X') and (j == 0 or row[j - 1] != 'X'):
                    n += 1
        return n
''', '2'),
    '5611': ('''class Solution:
    def maximalRectangle(self, matrix):
        # same algorithm as the reference but treats cells via str(row[i]) so it is robust to D5 str->int coercion
        n = len(matrix[0]); h = [0] * (n + 1); ans = 0
        for row in matrix:
            for i in range(n):
                h[i] = h[i] + 1 if str(row[i]) == '1' else 0
            st = [-1]
            for i in range(n + 1):
                while h[i] < h[st[-1]]:
                    hh = h[st.pop()]; ans = max(ans, hh * (i - 1 - st[-1]))
                st.append(i)
        return ans
''', '6'),
    '113':  ('', ''),
}
CONTROLS.pop('113', None)
# 4730: logic returns True; independent check = simple DP returning bool
CONTROLS['4730'] = ('''class Solution:
    def winnerSquareGame(self, n):
        w = [False] * (n + 1)
        for i in range(1, n + 1):
            k = 1
            while k * k <= i:
                if not w[i - k * k]: w[i] = True; break
                k += 1
        return w[n]
''', 'True')


def main():
    items = json.loads(H2.ITEMS.read_text())
    by = {str(x['id']): x for x in items}
    out = {'items': {}, 'controls': {}, 'sets': {}}
    bound = {str(x['id']) for x in items if H2.shape(x) != 'stdin'}
    for qid, (cls, k, note) in CLASS.items():
        it = by[qid]
        nm = H2.method_name(it['question'], k)
        ref = H2.eval_program(it['raw_solution'], it['test_code'], k, nm)
        rec = {'qid': qid, 'kind': k, 'name': nm, 'classification': cls, 'note': note,
               'ref_hard': ref['hard'], 'ref_n_pass': ref['n_pass'], 'ref_n_total': ref['n_total'], 'ref_err': ref['err'][:200],
               'test_code': it['test_code'][:400]}
        if qid in CONTROLS:
            prog, want = CONTROLS[qid]
            c = H2.eval_program(prog, it['test_code'], k, nm)
            rec['control'] = {'want_repr': want, 'hard': c['hard'], 'n_pass': c['n_pass'], 'n_total': c['n_total'], 'err': c['err'][:200]}
            out['controls'][qid] = rec['control']
        out['items'][qid] = rec
        print(qid, k, cls, '| ref', ref['hard'], f"{ref['n_pass']}/{ref['n_total']}", ref['err'][:80], '| control', rec.get('control'))

    out['sets'] = {
        'all_291': [],
        'protocol_problem_13': sorted(CLASS),
        'ref_output_wrong_8': sorted(q for q, v in CLASS.items() if v[0] == 'ref_output_wrong'),
        'harness_semantics_1': sorted(q for q, v in CLASS.items() if v[0] == 'harness_semantics'),
        'env_missing_3': sorted(q for q, v in CLASS.items() if v[0] == 'env_missing'),
        'ref_type_bug_1': sorted(q for q, v in CLASS.items() if v[0] == 'ref_type_bug'),
        'excluding_env_missing_3': sorted(bound - {q for q, v in CLASS.items() if v[0] == 'env_missing'}),
    }
    # sets in terms of the 291 non-stdin qids
    nonstdin = [str(x['id']) for x in items if H2.shape(x) != 'stdin']
    out['sets']['nonstdin_n'] = len(nonstdin)
    out['sets']['protocol_problem_13_ref_fail'] = sorted(q for q in nonstdin if q in CLASS)
    out['sets']['protocol_problem_12_excl_env?'] = sorted(q for q, v in CLASS.items() if v[0] != 'env_missing')
    (HERE / 'results_ref_audit.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()

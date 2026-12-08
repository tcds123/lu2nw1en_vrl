# Competitive Programming Heuristics (stdin/stdout)

## Phase 0: Mandatory Hand-Trace Gate (Non-Negotiable)
Before writing a single line of code, manually trace EVERY sample input step-by-step. Parse the input, compute intermediate values using the problem's exact rules, derive the output by hand, and confirm it matches the given output character-for-character. If your manual trace disagrees with any sample, STOP — your understanding is incorrect and must be fixed before coding.

## Phase 1: Invariant Extraction and Formalization
Extract the core invariant(s) from the problem statement before designing any algorithm. State each invariant precisely in operational terms (formulas, boolean conditions, "if and only if" rules). List all logical consequences that follow, and specify how the invariant constrains each step of the algorithm. This invariant is the single source of truth — derive it from the problem statement, not from examples.

## Phase 2: Complexity Budget and Anti-Brute-Force Lockdown
State the maximum allowed time complexity explicitly based on constraints (e.g., n ≤ 10^5 ⇒ O(n) or O(n log n)). Explicitly forbid specific naive patterns by name (e.g., "Do NOT nest loops over all substrings," "Do NOT simulate minute-by-minute"). Any forbidden approach will TLE. Justify your algorithm's complexity against these budgets before writing code.

## Input Parsing (Token-Based Discipline)
Read all tokens at once: `data = sys.stdin.read().split()`. Use an index pointer to walk through the flat list. First token is T (test cases), then for each case read N, then exactly N integers. Do NOT assume line boundaries — token-based parsing avoids line-break confusion. Do NOT interleave `input()` calls. Cast types immediately. Edge cases: if N=1 or N=0, ensure loops and slices handle single-element or empty inputs without index errors. Confirm `len(slice) == N` after slicing.

## Output Format (Exact Specification)
Match the sample output exactly — it is the authoritative format template. Specify casing ("YES"/"NO", not "Yes"/"No"), delimiters, decimal precision, modulo constants (use exact values like `1000000007`, never hallucinate), and 1-based vs 0-based indexing. Provide both positive ("Return a single integer") and negative constraints ("Do NOT print debug output, do NOT return a list"). For conditional formats (e.g., empty output when count is zero), show both templates explicitly. Remove all debug prints before submission.

## Correctness Discipline
- Verify the algorithm's correctness argument (greedy choice / invariant / monotonicity) — not just that it "feels right."
- Check edge cases: n=1, n=2, all-equal values, negative numbers, maximum constraints, already-sorted input.
- Avoid off-by-one: `range(n)` vs `range(1, n+1)`; half-open vs closed intervals.
- Never use `==` on floats; scale to integers or use an epsilon when allowed.
- Reinitialize all shared structures per test case — do not carry state across cases.

## Final Check
Before submitting, trace the smallest non-trivial case and one boundary case through your code, and confirm the output matches the expected format exactly.
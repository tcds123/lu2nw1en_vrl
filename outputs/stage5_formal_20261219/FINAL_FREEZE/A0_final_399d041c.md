# Competitive Programming Heuristics (stdin/stdout)

## Input Parsing
- Read all tokens once into a flat list, then index — don't interleave `input()` calls that assume line boundaries. Irregular spacing or blank lines will break line-by-line reading.
- First token is `n` (size) or `t` (test cases)? Misreading this is the #1 cause of wrong-answer.
- If queries have variable arity, read the first integer to discriminate type, then consume the appropriate number of arguments.
- Decide input types up front: integers vs floats vs strings. Cast once, reuse. Parse large inputs as 64-bit integers.

## Output Format
- Match the exact output spec: one answer per line vs space-separated; "YES"/"NO" vs "Yes"/"No" vs 1/0; decimal precision; trailing spaces.
- If printing indices, confirm 1-based vs 0-based against the sample.
- The sample I/O is absolute ground truth for format — verify against it explicitly.
- No debug output to stdout. Remove all debug prints.

## Pre-Coding Gate (Mandatory)
- **MANDATORY hand-trace**: Before writing any code, trace the sample input through your planned algorithm step-by-step. Write down intermediate state after each phase. Only proceed to coding once your hand-trace reproduces the sample output exactly. If it doesn't match, your algorithm is wrong — do not proceed.
- **State the invariant explicitly** in a comment before coding (e.g., "window must span exactly one gap or zero gaps"). Your code must maintain this invariant. If it doesn't, stop and re-derive.
- **Verify the correctness argument** (greedy choice / invariant / monotonicity) — not just that it "feels right".

## Complexity Verification
- Confirm complexity fits constraints *before* coding: n ≤ 10^5 ⇒ O(n log n) safe, O(n²) not; n ≤ 20 ⇒ exponential fine; n ≤ 10⁹ ⇒ O(n) is fatal, need closed-form or O(log n).
- Any O(n) loop on n up to 10¹² is fatal — derive a closed-form formula. Do NOT simulate step-by-step when a mathematical reduction exists.

## Edge Cases and Degenerate Guards
- Check edge cases: empty input, n=0, n=1, n=2, all-equal values, negative numbers, maximum n, already-sorted input.
- **Degenerate-input guard**: If all elements are identical or input is empty, confirm your code handles it explicitly — do not let it fall through to the general logic.
- Check mathematical boundaries: a=0 in range, 2⁰=1 not 0, division-by-zero. Confirm formulas produce defined values at boundaries.
- Check upper boundary for integer overflow — use 64-bit types when values can exceed 2³¹.

## Modular Arithmetic
- Apply `% MOD` at *every* arithmetic operation that could overflow, not just at the end. Any "compute then mod" strategy will fail on large values.
- Maintain the invariant that all DP state values remain strictly less than MOD.

## Common Anti-Patterns (Traps)
- **Off-by-one**: `range(n)` vs `range(1, n+1)`; half-open vs closed intervals. Trace boundary indices explicitly.
- **Float `==`**: scale to integers or use epsilon. Floating-point drift in geometry is a #1 failure mode.
- **Double-counting in inclusion-exclusion**: sign-error is the #1 failure mode — write formulas as total − (pairs) + (triples), verify each sign.
- **Mutating shared state across test cases**: reinitialise per case.
- **Superficially plausible but wrong formula**: if a formula seems obvious, verify it against the sample with the hand-trace before trusting it.

## Final Check
- Trace the smallest non-trivial case and one boundary case through your code. Confirm output matches expected format exactly.
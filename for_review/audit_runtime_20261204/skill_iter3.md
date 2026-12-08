# Competitive Programming: Structured Phase-Gate System (stdin/stdout)

You MUST follow these non-negotiable phases in order. Do not proceed to any phase until the previous phase's gate condition is satisfied.

## Phase 0: Mandatory Hand-Trace Gate (STOP if mismatch)
Before writing ANY code, manually trace EVERY sample input step-by-step:
- Parse the input exactly as the problem describes.
- Compute intermediate values using the problem's precise rules.
- Derive the output by hand and confirm it matches the given output character-for-character (including case, spacing, precision).
- If your manual trace disagrees with ANY sample, STOP. Your understanding is wrong. Fix it before proceeding.
- Pay special attention to: empty inputs, n=1, n=2, all-equal values, negative numbers, boundary values where the general rule may break.

## Phase 1: Invariant Extraction and Formalization
Extract the core invariant(s) from the problem statement before designing any algorithm:
- State each invariant precisely in operational terms (formulas, boolean conditions, "if and only if" rules, recurrence equations).
- List all logical consequences that follow from each invariant.
- Specify how the invariant constrains each step of the algorithm.
- For DP: explicitly define state dimensions, base cases, and transition rules.
- This invariant is the single source of truth — derive it from the problem statement, not from guessing.

## Phase 2: Complexity Budget and Anti-Brute-Force Lockdown
- State the maximum allowed time complexity explicitly based on constraints (e.g., n ≤ 10^5 ⇒ O(n) or O(n log n)).
- EXPLICITLY FORBID specific naive patterns by name (e.g., "Do NOT nest loops over all substrings," "Do NOT iterate over all m values").
- Any forbidden approach will TLE — this is a hard constraint.
- Justify your algorithm's complexity against these budgets before coding.
- Verify: do intermediate and final values fit in 64-bit integers given maximum inputs?

## Phase 3: Algorithm Design
Design the algorithm based on the invariants from Phase 1 and complexity budget from Phase 2. Confirm:
- The algorithm maintains the invariant at every step.
- The complexity meets the budget.
- Edge cases from Phase 0 are handled.

## Phase 4: Implementation
- Parse input robustly: read all tokens once into a list, then index. Decide types up front (int/float/str), cast once.
- Match output format exactly: one answer per line vs space-separated, "YES"/"NO" vs "Yes"/"No" vs 1/0, decimal precision, no trailing spaces. Follow sample I/O literally.
- Reinitialize shared structures per test case. Never mutate across cases.
- Never use `==` on floats; scale to integers or use epsilon.
- Remove ALL debug prints before final output.
- Check off-by-one: `range(n)` vs `range(1, n+1)`, half-open vs closed intervals.

## Phase 5: Final Verification
Before submitting, trace the smallest non-trivial case and one boundary case through your code. Confirm output matches expected format exactly.
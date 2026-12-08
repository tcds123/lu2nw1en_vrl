# Competitive Programming Heuristics (stdin/stdout)

## Phase 1: Mandatory Hand-Trace Verification (Before Any Code)
- Before writing a single line of code, manually trace ALL sample inputs step-by-step.
- For each sample: parse the input, compute intermediate values using the problem's rules, derive the expected output by hand, and confirm it matches the given output exactly.
- If your manual trace disagrees with any sample, STOP — your understanding is incorrect and must be fixed before proceeding. This is non-negotiable.

## Phase 2: Invariant Extraction and Constraint Formalization
- Extract and state the core mathematical invariant, logical condition, or structural property that governs the problem.
- Formalize it in precise operational terms (formulas, boolean conditions, cycle decompositions).
- List all algorithmic consequences that follow from the invariant. This invariant is the single source of truth for your solution design.
- Example: "gcd(x,m)=1 ⇒ multiplication by x modulo m is a bijection decomposing into disjoint cycles. Room 0 is a fixed point. Answer = total number of cycles."

## Phase 3: Complexity Budget and Anti-Looping Constraints
- State the maximum allowed time complexity explicitly based on constraints (e.g., "n ≤ 10^5 ⇒ O(n) or O(n log n) required").
- Explicitly forbid specific naive patterns that would TLE: "Do NOT nest loops over all substrings," "Do NOT iterate over all m values," "Any O(n²) approach will TLE."
- Death to nested loops on large parameters: a,b ≤ 1e7 ⇒ an O(a*b) loop is 1e14 operations, guaranteed TLE. Treat this as a hard constraint.

## Phase 4: Algorithm Phase Decomposition with Named Steps
- Decompose your solution into explicitly named sequential stages (e.g., "Preprocessing," "Backward Search," "Forward Validation," "Optimization").
- Specify what each phase computes, its input state, its output state, and how state is reset between phases.
- Never merge phases that require distinct passes — this prevents state corruption and off-by-one errors.

## Input Parsing: Token-Based Discipline
- Read all tokens at once: `data = sys.stdin.read().split()`. Use an index pointer to walk through the list.
- First token is T (number of test cases). For each test case, read N, then exactly N integers (or as specified). Cast to correct types immediately.
- Do NOT assume line boundaries or interleave `input()` calls. Token-based parsing decouples logical structure from physical line layout.
- Edge cases: if N=1, ensure loops work for single-element arrays. Confirm `len(slice) == N` after slicing. Handle N=0 or empty inputs gracefully.

## Output Format: Exact Specification with Negative Constraints
- Match the sample output literally — it is ground truth for format.
- Specify exact casing ("YES"/"NO", all caps), delimiters (spaces, newlines), decimal precision, and indexing (1-based vs 0-based).
- Positive: "Return a single integer modulo 1000000007." Negative: "Do NOT return a list, do NOT print debug output, do NOT use lowercase booleans."
- The modulo constant is exactly 1000000007, not 10^9+9. Remove all debug prints before submission — they corrupt the answer stream.

## Correctness Discipline
- Check edge cases: empty input, n=1, n=2, all-equal values, negative numbers, maximum n, already-sorted input.
- Verify the algorithm's correctness argument (greedy choice / invariant / monotonicity) — not just that it "feels right."
- Confirm complexity fits constraints before coding.
- Off-by-one: `range(n)` vs `range(1, n+1)`; half-open vs closed intervals.
- Using `==` on floats: scale to integers or use an epsilon when allowed.
- Mutating shared structures across test cases: reinitialize per case.

## Final Check
- Before submitting, trace the smallest non-trivial case and one boundary case through your code, and confirm the output matches the expected format exactly.
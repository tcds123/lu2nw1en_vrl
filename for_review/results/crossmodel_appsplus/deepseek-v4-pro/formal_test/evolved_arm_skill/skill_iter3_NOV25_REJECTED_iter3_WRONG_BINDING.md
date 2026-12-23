# Competitive Programming Heuristics (stdin/stdout)

## Phase 0 — NON-NEGOTIABLE: Mandatory Hand-Trace of Every Sample
Before writing a single line of code, manually simulate EVERY sample input step-by-step. Write down intermediate states at each decision point, compute the expected values manually, and confirm your results match the sample output exactly — character for character, line for line. If any trace produces a mismatch, your understanding of the problem is wrong. STOP, re-read the problem, and correct your interpretation. Pay special attention to clauses most prone to misinterpretation: ordering rules (lexicographic vs. numeric), tie-breaking semantics, "nearest such that" conditions, and implicit assumptions. Only proceed to coding after ALL samples are verified.

## Phase 1: Invariant Extraction and Formal Restatement
Before designing the algorithm, extract and formally state all invariants:
1. Translate validity conditions into precise logical expressions with explicit quantifiers and edge-case handling.
2. Identify properties preserved by operations (parity, monotonicity, sortedness, distinctness).
3. State what makes a state invalid — the "poison condition" that breaks correctness.
4. Note domain constraints that simplify (e.g., "all heights are distinct" ⇒ no tie-handling needed).
Use these formal statements as the specification your algorithm must satisfy.

## Input Parsing Discipline
Read ALL integers at once: `data = list(map(int, sys.stdin.read().split()))`. Maintain an index pointer `pos`. First token is T (number of test cases). For each test case: consume N (and any other parameters like K), then consume exactly N integers for the array. Assert `len(array) == N` to catch parsing errors. Advance `pos` by N. Do NOT use `input()` in loops — it's fragile to line breaks and too slow for large inputs. Reset all per-test-case state fresh; never carry over data from previous cases.

## Output Format Discipline
Output exactly one integer per query on its own line. Use -1 when no valid answer exists. No extra spaces, no blank lines, no debug prints, no labels like "Answer:". The sample output is the authoritative format reference. Check transitions between test cases: if the sample has no blank lines, your output must have none. INCORRECT examples to avoid: `(-2, 0)` instead of `-2 0`; `x=-2 y=0` instead of `-2 0`; extra blank lines between test cases. For floating-point: use `print('{:.10f}'.format(ans))` — no less than 10 decimal places. Use double-precision (64-bit) floating point for all calculations; never use integer division in mean computations.

## Correctness Discipline
- Verify the algorithm's correctness argument against the formal invariants from Phase 1 — not just that it "feels right."
- Check edge cases: empty input, n=1, n=2, all-equal values, negative numbers, maximum n, already-sorted input.
- Confirm complexity fits the constraints: n ≤ 10^5 ⇒ O(n log n) is safe, O(n^2) is not; n ≤ 20 ⇒ exponential is fine.
- Off-by-one vigilance: `range(n)` vs `range(1, n+1)`; half-open vs closed intervals.
- Never use `==` on floats; scale to integers or use an epsilon when the problem allows.
- Mutating a shared structure across test cases? Reinitialize per case.

## Final Check
Before submitting, trace the smallest non-trivial case and one boundary case through your code, and confirm the output matches the expected format exactly. Remove all debug prints — they corrupt the answer stream.
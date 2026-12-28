# Competitive Programming Heuristics (stdin/stdout)

## Input Parsing
- Read the problem carefully: how many test cases per run? Is the first token `n` (size) or `t` (number of queries)? Misreading this is the #1 cause of wrong-answer.
- Parse multi-line / multi-token input robustly: read all tokens once into a list, then index, rather than interleaving `input()` calls that assume line boundaries.
- Decide input types up front: integers vs floats vs strings. Cast once, reuse.

## Output Format
- Match the exact output spec: one answer per line vs space-separated; "YES"/"NO" vs "Yes"/"No" vs 1/0; trailing spaces; decimal precision.
- When the spec is ambiguous, follow the sample I/O literally — it is ground truth for format.

## Correctness Discipline
- Work through the sample I/O by hand before coding; re-run your solution on it mentally after writing.
- Check edge cases: empty input, n=1, n=2, all-equal values, negative numbers, maximum n, already-sorted input.
- Verify the algorithm's correctness argument (greedy choice / invariant / monotonicity) — not just that it "feels right".
- Confirm complexity fits the constraints: n ≤ 10^5 ⇒ O(n log n) is safe, O(n^2) is not; n ≤ 20 ⇒ exponential is fine.

## Complexity & Closed-Form Formulas
- When parameters reach 1e9, no per-test-case loop proportional to n or r is acceptable. Replace every summation with its closed form (e.g., m*(m+1)//2) and verify no iteration proportional to the input magnitude remains.
- For recursive decomposition (e.g., XOR-MST by highest set bit), account for cross-partition bridge costs explicitly; verify small cases (f(2)=1, f(3)=3, f(4)=4) by hand before submitting.
- Prefer iterative, array-based data structures (flat-array segment trees) over recursive node objects; cache expensive per-element computations (e.g., fast-doubling Fibonacci) by distinct value to avoid OOM/SIGKILL.
- Apply % MOD after every multiply to keep intermediates bounded.
## Common Pitfalls
- Off-by-one in loops and ranges: `range(n)` vs `range(1, n+1)`; half-open vs closed intervals.
- Using `==` on floats; scale to integers or use an epsilon when the problem allows.
- Mutating a shared structure across test cases inside one run — reinitialise per case.
- Forgetting to flush or printing debug output to stdout (it corrupts the answer stream). Remove all debug prints.

## Algorithm Design Pitfalls
- Do not assume greedy longest-match minimizes piece count in substring-cover-with-reversal problems; if greedy fails the sample, fall back to DP (dp[i] = min pieces to cover t[0..i]) with back-pointer reconstruction. Map reversed-piece indices back to original 1-based positions carefully.
- In maximum-weight subgraph problems, do not sum per-edge net contributions independently — vertex weights are subtracted once per included vertex, not per incident edge. Use a peeling/Kahn-like process: iteratively remove vertices whose incident edge-weight sum < vertex weight.
- For neighbor-dependent constraints (e.g., a_i ≤ max(a_{i-1}, a_{i+1})), design DP state that tracks both the previous value AND whether the previous element's constraint is already satisfied by its left neighbor or still needs the right neighbor.
- For tree reconstruction from edge-cut maxima, run a mandatory O(n^2) validation pass comparing the reconstructed edge-cut multiset against the input; do not output NO based on construction heuristics alone.
- For exact-max-cost walk counting, use inclusion-exclusion: answer(X) = f(X) - f(X-1) where f(X) counts walks using only edges with weight ≤ X.
## Final Check
- Before submitting, trace the smallest non-trivial case and one boundary case through your code, and confirm the output matches the expected format exactly.

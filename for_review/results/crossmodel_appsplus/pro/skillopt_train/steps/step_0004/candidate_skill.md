

## Input/Output Handling
### Input
- Use `sys.stdin.read().split()` to consume all tokens at once, then iterate with an index or `iter`. Do **not** mix `sys.stdin.read()` with `input()` or `sys.stdin.readline()` — that leads to data loss.
- After reading all tokens, parse exactly the required number of values per test case. Do not rely on accidental newlines.
### Output
- Your ONLY deliverable is a single ```python ... ``` code block containing the full, correct, self-contained Python program. No text before the opening fence, no text after the closing fence. No explanations, no markdown prose, no partial thoughts. If you approach your output token limit, aggressively delete EVERYTHING except the code block. A truncated code block fails instantly; missing commentary costs nothing. The closing ``` must be the very last characters of your response.
- When printing numbers, especially floating-point, avoid unnecessary trailing zeros (e.g., print the result as 166.0, not 166.0000000000). Match the sample output format exactly.

## Incremental Computation
- Where possible, compute counts, sums, or other aggregates in the same loop that parses input to avoid extra passes over the data.

## Recursion and Deep Search
- For deep recursion (e.g., DFS on trees up to 10^5 nodes), increase the recursion limit with `sys.setrecursionlimit(...)` or prefer an explicit stack to avoid hitting Python's default limit.
- Iterative post-order processing (computed from a stack/queue order) can replace recursion entirely for size/dp calculations on trees.

## State Management in DP
- When DP transitions must respect strict ordering (e.g., strictly increasing edge weights), sort items and process them in groups of equal key to avoid mixing states from the same group.
- This `group by key then batch update` pattern prevents illegal same-weight transitions.

## Efficiency Patterns
- Use difference arrays (`diff[l] += 1; diff[r+1] -= 1`) followed by prefix sums to compute frequency/counts in O(n).
- For maximizing expressions over indices a<b<c<d, precompute left/right prefix-max arrays and combine them in a single pass.
- Precompute powers of two or other constants into arrays when they are used repeatedly with modular arithmetic.

## Modular Arithmetic
- Define `MOD = 10**9 + 7` (or other modulus) at top level and apply `% MOD` at each addition/multiplication step to keep numbers small.

- Before coding, analyze the problem for invariants or necessary/sufficient conditions that can simplify the logic (e.g., XOR–sum relationships, parity of change, independent subproblems).
- For problems with multiple move types or step costs, consider whether a 0-1 BFS or Dijkstra is needed instead of plain BFS/DFS (cost-0 edges require deque-based processing).
- Systematically list edge cases before writing the main logic: minimal n, n=1, perfect squares, parity flips, and modulo boundaries. Verify your algorithm handles them correctly.

## Output Format Fidelity
- if the expected output is a list (e.g., `[0]`, `[1, 2, 3]`), print exactly that list representation using `print(your_list)` (Python's list display). Do not print a bare integer or space-separated numbers.
- For problems with multiple test cases, ensure outputs are separated by newlines or spaces exactly as specified.
- When in doubt, mimic the sample output format precisely.

## Output Formatting for String Results
- When the problem states that the result must be a string (e.g., ``"210"``), output the string representation including quotes by using `print(f'"{result}"')` or `print('"' + result + '"')`. Do not output the bare value.

## Problem Simplification
- Before coding, rewrite the objective mathematically to isolate the true decision variables. E.g., "minimize |points gained - points lost| over all target characters" becomes `min_{k in [97,122]} |n*k - sum(ord(s[i]))|`, which is computed in O(n + |alphabet|) instead of O(n * |alphabet|).

## Edge Cases via Guard Clauses
- Handle degenerate cases (e.g., profit impossible, insufficient operations, already at target) at the very beginning with simple `if` guards and immediate output/return. This keeps the main algorithm focused on the non-trivial case and prevents off-by-one errors slipping into the general logic.

## Preventing Truncation and Runtime Errors
- Prefer iterative BFS/DFS using explicit stacks/queues over recursion for problems with grids up to 500×500 (250k cells) or trees up to 100k nodes. If recursion is unavoidable, add `sys.setrecursionlimit(1000000)` at the top.
- Write complete code with a single `print` or `sys.stdout.write` of the answer. Strip all debugging `print`s and ensure the program can reach the output statement. A program that is cut off before the final output statement fails immediately.

## Sequential Scheduling with Periods
- When each step must occur on a day strictly after the previous step, and the i-th step has a start s_i and period d_i (available at s_i, s_i+d_i, ...), maintain `last = 0`. For each step:
  - if `last < s_i`, set `last = s_i`;
  - else set `last = s_i + ((last + 1 - s_i + d_i - 1) // d_i) * d_i`.
- This avoids simulation and handles large step counts efficiently.

## Threshold Conditions via Prefix Transformation
- When a condition depends on sum over a subarray exceeding a multiple of its length (e.g., sum > C * len), transform each element a[i] to (a[i] - C) and build a prefix array. The condition reduces to finding indices where pref[r] > pref[l]. This converts a two-variable constraint into a simple inequality on prefix values.

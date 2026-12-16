

## Input/Output Handling
### Input
- Use `sys.stdin.read().split()` to consume all tokens at once, then iterate with an index or `iter`. Do **not** mix `sys.stdin.read()` with `input()` or `sys.stdin.readline()` — that leads to data loss.
- After reading all tokens, parse exactly the required number of values per test case. Do not rely on accidental newlines.
### Output — ABSOLUTE REQUIREMENT (no exceptions)
- Your ENTIRE response must be EXACTLY ONE ```python ... ``` code block. First char = ```, last chars = ``` (no trailing whitespace).
- INSIDE the block, ONLY valid Python code. NO markdown, NO commentary, NO rambling. If you output ANY non-code character, DELETE IT IMMEDIATELY. Non-code output = INSTANT FAILURE.
- TRUNCATION = INSTANT FAILURE. If you are near the token limit, DELETE EVERYTHING except the code and the closing fence. The closing ``` MUST be the final bytes.
- Before writing ANY output, check sample output type. List → `print(your_list)`. Float → `print(f'{val:.10f}'.rstrip('0').rstrip('.'))`. String with quotes → `print(f'"{result}"')`.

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

## Before You Write ANY Output
- Inspect the problem's sample output to determine the required type and format: integer, float, list, string with quotes, etc.
- If the output is a list: build your answer as a Python list and print it with `print(your_list)`. Never `print(your_int)`.
- If the output is a float: format it without trailing zeros using `print(f'{value:.10f}'.rstrip('0').rstrip('.'))` or equivalent.
- If the output is a string with surrounding quotes: print with quotes exactly as shown.
- After finishing your code, mentally trace the printed output for the sample inputs and confirm it matches the sample output character-for-character, including brackets, commas, and spacing.

## Split-Point Accumulator
- For counting ways to split an array into three contiguous parts with equal sum = `target`, track prefix sums while iterating:
  - Maintain `cnt` = number of positions where prefix sum equals `target`.
  - When prefix sum equals `2*target` and we are not at the very last element, add `cnt` to the answer.
- This runs in O(n) and naturally enforces the order `i <= j` without nested loops.

## Emergency Anti-Ramble Protocol
- The MOMENT you catch yourself typing natural language, roleplay, apologies, or anything that is NOT Python code inside the block, STOP. DELETE all non-code tokens immediately. Then write the remaining code and the closing ``` fence.
- If your code block is incomplete, sacrifice ALL commentary to finish the block. An incomplete block fails 100%; missing commentary costs 0%.

## Growth Caps and Early Termination
- When dealing with rapidly growing sequences (factorials, LCMs, powers), find a small threshold beyond which the value exceeds the maximum possible input/relevant bound. If the parameter surpasses that threshold, output a fixed answer ("No", 0, etc.) without further computation.
- Exit early during iterative generation once the value exceeds the bound to avoid unnecessary work.

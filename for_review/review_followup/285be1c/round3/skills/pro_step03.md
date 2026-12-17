

## Input/Output Handling
### Input
- Use `sys.stdin.read().split()` to consume all tokens at once, then iterate with an index or `iter`. Do **not** mix `sys.stdin.read()` with `input()` or `sys.stdin.readline()` — that leads to data loss.
- After reading all tokens, parse exactly the required number of values per test case. Do not rely on accidental newlines.
### Output
- Produce exactly ONE ```python ... ``` code block containing the full, correct, self-contained program. The block must contain **only** Python code — no markdown prose, no trailing explanations, no incomplete thoughts. If you hit a length limit, cut commentary, not code.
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

## CRITICAL: Output Length Management
- The ONLY thing that matters is the final ```python ... ``` block. The output must be EXACTLY one fenced code block. Do NOT write ANY text before the opening fence or after the closing fence. If you are running out of output tokens, DELETE all intermediate reasoning, commentary, and non-code text. A truncated code block results in instant failure, while missing commentary has zero cost.
- Before generating the final code block, count your remaining budget and be ready to drop everything except the working program. The closing ``` must be the final characters of your response.
- Never output placeholder, pseudo-code, or rambling if you cannot fit the full solution — erase text aggressively to make room.

## Multi Test-Case Input Iteration
- When using an iterator over all tokens for multiple test cases, if a case is determined early (e.g., defeat is confirmed), still consume all remaining tokens for that case from the iterator to keep the iterator at the correct position for the next test case. This prevents misalignment without needing to break the loop structure.

## Pre-Submission Output Verification
- Before finalising, inspect the sample output given in the problem. Determine the exact Python class/type of the expected output: integer, float, string with quotes, list, tuple, etc.
- If the expected output is a list (e.g., `[3]`, `[0, 1]`), you MUST print a Python list using `print(your_list)`. Do NOT print a bare integer, even if the list contains a single element.
- If the expected output is a string with surrounding quotes (e.g., `\"210\"`), print with quotes. If it's a plain integer/float, print it with correct formatting.
- After writing your code, trace the printed output for the given examples and confirm they match character-for-character (including brackets and commas) before finalising.

## State Machine via Loop Phases
- For problems requiring validation of a sequence shape (increasing, constant, then decreasing), use a pointer/index that advances through consecutive phases in a single while loop. Check each phase's condition (e.g., strictly less, equal, strictly greater) sequentially and verify the pointer reaches the end. This avoids complex flags and multiple passes.

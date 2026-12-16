

## Input/Output Handling
### Input
- Use `sys.stdin.read().split()` to consume all tokens at once, then iterate with an index or `iter`. Do **not** mix `sys.stdin.read()` with `input()` or `sys.stdin.readline()` — that leads to data loss.
- After reading all tokens, parse exactly the required number of values per test case. Do not rely on accidental newlines.
### Output — ABSOLUTE REQUIREMENT
- Your entire response must be EXACTLY ONE ```python ... ``` code block and NOTHING ELSE. No text before ```python, no text after ```.
- The block must contain ONLY valid Python code — no markdown, no natural-language commentary, no partial thoughts. Even Python comments (`# ...`) must be minimal: only brief formulas or invariant reminders (e.g., `# precompute prefix max`). Long prose comments like "now we iterate over all k..." are forbidden because they consume output tokens that should be used for code.
- If you are running out of output tokens, DELETE all non-code text IMMEDIATELY to ensure the code block is complete. A truncated code block fails instantly; missing commentary costs nothing.
- The closing ``` MUST be the final bytes of your response. Verify the code is syntactically complete and the final line is ``` alone.
- Before printing ANY output, inspect the problem's sample output to determine the expected Python type. If the expected value is a list (e.g., `[4]`, `[0, 1]`), print a Python list using `print(your_list)`, NEVER a bare integer. If it is a string with quotes, print with quotes. Match the sample output character-for-character.
- When printing floating-point numbers, avoid unnecessary trailing zeros (e.g., print as 166.0, not 166.0000000000).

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

## Pre-Submission Output Validation
- Trace your code's printed output for the given examples. Confirm it matches the expected output exactly — character-by-character, including brackets, commas, quotes, and spacing. If it does not, fix the print statement BEFORE finalising.

## Output Efficiency
- Instead of calling `print()` in a loop, accumulate results in a list (`out_lines = []`) and write them all at once with `sys.stdout.write('\n'.join(out_lines))`. This reduces overhead and avoids interleaved flushing.

- For grid problems requiring filling zeros with maximum possible values under monotonic constraints, perform two passes: one from top-left to compute lower bounds (`max(left+1, top+1)`), and one from bottom-right to compute upper bounds (`min(right-1, bottom-1)`). If lower ≤ upper for every cell, assign the upper bound to maximize the sum.

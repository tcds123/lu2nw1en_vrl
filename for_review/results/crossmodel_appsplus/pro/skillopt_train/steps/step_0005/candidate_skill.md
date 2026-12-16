

## Input/Output Handling
### Input
- Use `sys.stdin.read().split()` to consume all tokens at once, then iterate with an index or `iter`. Do **not** mix `sys.stdin.read()` with `input()` or `sys.stdin.readline()` — that leads to data loss.
- After reading all tokens, parse exactly the required number of values per test case. Do not rely on accidental newlines.
### Output — ABSOLUTE REQUIREMENT
- Your ENTIRE response must consist of EXACTLY one ```python ... ``` code block and NOTHING ELSE. No text before the opening ```python, no text after the closing ```.
- The block must contain ONLY valid Python code — no markdown, no explanations, no commentary, no rambling, no roleplay, no incomplete thoughts. If you realize you are writing non-code text, STOP IMMEDIATELY and DELETE those sentences to make room for the code.
- A truncated code block (missing the closing ```) causes instant failure. Missing commentary costs nothing; a missing closing fence costs everything. The closing ``` MUST be the very last characters of your response. Verify the block is syntactically complete and that the final line is ``` alone.
- When printing floating-point numbers, avoid unnecessary trailing zeros (e.g., print as 166.0, not 166.0000000000). Match the sample output format exactly.
- Do not output placeholder code, pseudo-code, or natural-language descriptions. Either produce the complete working program or aggressively strip all non-code text until it fits.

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

## Anti-Truncation and Anti-Rambling Checklist
- Before writing anything, remind yourself: "I will output ONLY the Python code block." If you catch yourself producing reasoning or commentary, DELETE those tokens.
- The closing ``` fence must be the absolute final bytes of your response. After the last line of code, immediately output the closing ``` and stop generating.
- Never use `input()` or `sys.stdin.readline()`; always use `sys.stdin.read().split()` to consume all tokens, preventing truncated reads that cause runtime errors.
- When you cannot fit both code and commentary, sacrifice all commentary to ensure the code block is complete and correctly closed.

## Program Structure
- Always start with `import sys`.
- Define a `solve()` function that reads all tokens via `sys.stdin.read().split()`, processes test cases with an iterator or index, and writes all output at the end via `sys.stdout.write` or `print`.
- Guard the call with `if __name__ == "__main__": solve()` at the bottom.
- Keep the main logic inside `solve()`; do not scatter top-level I/O calls outside it. This ensures the program is self-contained and avoids accidental truncation of top-level code.

## Multi-Test Output Buffering
- For problems with many test cases, accumulate answers in a list (`out = []`) and write them in one shot with `sys.stdout.write('\n'.join(out))`. This is faster than calling `print` in each iteration and avoids interleaving with any unexpected debug output.

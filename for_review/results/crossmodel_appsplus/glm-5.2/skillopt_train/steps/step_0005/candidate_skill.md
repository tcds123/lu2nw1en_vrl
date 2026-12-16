

## Implementation Patterns

### Input Parsing
- **Bulk-read all input at once** with `data = sys.stdin.read().split()` (or `sys.stdin.buffer.read().split()` for large inputs), then parse tokens by index or iterator. This is faster and simpler than repeated `input()` calls and handles arbitrary whitespace and line breaks robustly.
```python
import sys
data = sys.stdin.read().split()
idx = 0
n = int(data[idx]); idx += 1
# or use an iterator:
it = iter(data)
n = int(next(it))
```
- **Guard against empty input** immediately after splitting: `if not data: return`.
- For multi-test-case problems, use an index pointer to walk through `data` sequentially.

- **Infer stdin format from examples, not scaffolds**: LeetCode-style scaffolds (e.g., `class Solution`, function signatures) do not reflect the actual stdin format. Carefully infer the input format from the provided examples. Common patterns: a single integer on one line; an array as space-separated values on one line (possibly preceded by its length); multiple arrays on separate lines. If the examples show `nums = [1,3], n = 6`, try reading all tokens and mapping them to the function parameters directly (e.g., `nums = list(map(int, data[:-1])), n = int(data[-1])`). Do not assume dimensions are prepended to grids/arrays unless explicitly shown. If the input is a list of strings (e.g., `["c3", "d4"]`), read the raw line and parse it safely (e.g., `json.loads` or manual stripping), do not use `eval()`.

### Output
- **Collect output lines in a list** and write once at the end via `sys.stdout.write("\n".join(out))` rather than printing incrementally. This reduces I/O overhead, especially for large output.

### Code Structure
- **Wrap solution logic in a `solve()` function** and call it at the bottom of the file. No `if __name__ == '__main__'` guard is needed—the program runs top-to-bottom. This keeps code clean and allows early `return` for edge cases.

## Algorithmic Shortcuts

### Parity Tracking
When a problem only asks whether a count is odd or even, track parity with XOR (`^ 1`) instead of the full count. For example, reversing a segment of length `L` flips inversion parity by `(L*(L-1)//2) % 2`.

### Deferred State Updates for Grouped Transitions

### Lazy Global Offset for Mixed Bulk/Point Operations
When operations include both "add to all elements" and "set single element", avoid O(n) per bulk operation by tracking a running global offset. Store adjusted values (value - offset) for individual elements, and compute actual value as `stored + offset` at query time:
```python
add = 0  # global offset
# set a[v] = x: store x - add so that a[v] + add == x
a[v] = x - add
# add y to all: just update offset
add += y
# query a[q]: return a[q] + add
result = a[q] + add
```
This makes all three operation types O(1).

### Look for Mathematical or Structural Simplifications
Before implementing a complex simulation, check whether the problem reduces to a simple formula or single-pass observation. Many problems that appear to require DP, graph search, or step-by-step simulation have an O(1) or O(n) closed-form insight:
- **Pairing/counting**: If items can be combined freely, the answer is often `⌈n/2⌉` or `(n+1)//2`.
- **Connectivity**: If movement within a group is free, the cost may depend only on whether start and end are in the same group (e.g., check only the two endpoints' labels).
- **Running extremum**: If each element is constrained by all predecessors, track the running minimum/maximum in a single pass instead of nested loops.
When you find such a simplification, verify it against ALL provided examples before committing to it.

### Handle Boundary Values Before General Logic
When a sequence has natural boundaries (e.g., index 0, n=1 with no predecessor, or a value at its minimum/maximum), check these boundary cases explicitly at the top of your logic before applying the general rule. This prevents both crashes (e.g., indexing `a[-2]` when `n==1`) and ambiguous outputs.

### Union-Find with Group Statistics
When items are linked by constraints (e.g., "must be same color") and you need per-group optimization:
1. Use union-find with path compression to merge linked items into components.
2. After all unions, group items by their root.
3. For each group with more than one member, compute the optimal assignment (e.g., keep the most frequent existing value, change the rest) and sum the costs.
```python
parent = list(range(n + 1))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
# union, then group by find(i), then compute per-group stats
```

### Huge Number Modular Arithmetic
When an input number K can have up to 10^5+ digits (too large for standard integer parsing), process it as a string:
- **K mod N**: iterate digit-by-digit: `k_mod = (k_mod * 10 + int(ch)) % N`
- **K parity**: check the last digit: `k_parity = int(k_str[-1]) & 1`
- Derive quotient parity from dividend parity and remainder parity: `q_parity = k_parity ^ (r & 1)`

### Greedy Matching by Complementary Signatures
When pairing items such that their combination satisfies a constraint (e.g., two bracket sequences concatenate to a valid sequence):
1. Reduce each item to a numeric signature (e.g., unmatched open count or unmatched close count).
2. Discard items that can never participate in a valid pair (both open and close unmatched).
3. Count items by signature using a dictionary.
4. Match items with signature `k` against items with complementary signature `k` (or `-k`), taking `min(count_k, count_complement)`.
5. Self-complementary items (signature 0) pair among themselves: `count_0 // 2`.

### Phase-Tracking State Machine
When validating a sequence that must pass through ordered phases (e.g., strictly increasing → constant → strictly decreasing), use sequential `while` loops that advance a shared index. Each loop handles one phase; if the index reaches the end after all phases, the sequence is valid:
```python
i = 0
while i + 1 < n and a[i] < a[i+1]: i += 1
while i + 1 < n and a[i] == a[i+1]: i += 1
while i + 1 < n and a[i] > a[i+1]: i += 1
valid = (i == n - 1)
```

### Combinatorial Counting via Category Products

### Brute-Force Enumeration for Small or Bounded State Spaces
When the problem has a small parameter (e.g., n ≤ 7) or a provably small upper bound on the search space (e.g., the answer is guaranteed ≤ 475 distinct states due to modular arithmetic), prefer direct brute-force enumeration over complex greedy, DP, or closed-form derivation. Two common forms:

**Base-N encoding** for assignments (feasible when `base ** n` is small, e.g., 6^7 ≈ 280K):
```python
for mask in range(base ** n):
    vals = [0] * n
    t = mask
    for i in range(n):
        vals[i] = t % base
        t //= base
    # evaluate this assignment
```

**Bounded-range search** when problem structure limits the candidate range:
```python
for hacks in range(476):       # bounded by problem structure
    for unhacks in range(476):
        s = x + 100*hacks - 50*unhacks
        if s >= y and check(s):
            print(hacks); return
```

Always check constraints to confirm the search space is tractable before committing to brute force.
When counting pairs/substrings where validity depends only on the endpoints' categories (e.g., start ≠ end), the answer is the product of category counts rather than an O(n²) enumeration:
```python
ans = count_0 * count_1  # pairs where endpoints differ
```

### Space-Optimized 1D DP (Knapsack Style)
When a DP transition uses `dp[i][j] = dp[i-1][j] + dp[i-1][j-1] * w`, use a 1D array and iterate `j` **descending** to avoid overwriting values from the previous iteration:
```python
dp = [0] * (m + 1)
dp[0] = 1
for item in items:
    for j in range(m, 0, -1):
        dp[j] = (dp[j] + dp[j-1] * weight) % MOD
```
When processing items grouped by a key (e.g., edges sorted by weight) where updates within a group must not affect each other, collect updates in a temporary list and apply them only after the entire group is processed:
```python
updates = []
for k in range(i, j):  # same-weight group
    updates.append((v, dp[u] + 1))
for v, val in updates:
    if val > dp[v]:
        dp[v] = val
```

## Common Pitfalls Checklist
- **Output Format**: Ensure the output format matches the expected format exactly. For floating-point numbers, if the expected output is `166.0`, do not print `166.000000` unless specified. Use `print()` without extra formatting if the problem does not specify precision.
- **Python Repr Output (LeetCode-style)**: Some problems expect stdout to match the Python `repr()` of the return value, not the raw value. If the expected output shows `[2]`, `[True]`, `["ana"]`, or `['x']`, use `print(repr(result))` or manually format with brackets and quotes. For a list of integers: `print('[' + ','.join(map(str, result)) + ']')`. For a list of strings: `print('[' + ','.join(repr(s) for s in result) + ']')`. For a single boolean: `print('[' + str(result) + ']')` if expected `[True]`/`[False]`, or `print(str(result))` if expected `True`/`False`.
- **Boolean Output**: When a problem expects a boolean result, match the exact casing shown in the examples. LeetCode-style problems typically use lowercase `true`/`false`. Python `print(True)` outputs `True`/`False` (capitalized), so explicitly convert: `print('true' if result else 'false')`. If the expected output is `[True]` or `[False]`, output that exact bracketed format.
- **Trailing Newline**: Always emit a trailing newline. When using `sys.stdout.write()`, append `"\n"` to the final output. When using `print()`, the newline is automatic.
- **Efficiency**: For large inputs, ensure the solution runs within time limits. Avoid O(n^2) or higher complexity when O(n log n) or O(n) is feasible.
- **Edge Cases**: Handle edge cases such as n=0, n=1, maximum constraints, and negative values explicitly.
- **Algorithm Verification (Mandatory)**: Before writing code, manually trace your core algorithm against ALL provided examples by hand, computing the expected output step-by-step. If your formula or greedy logic does not match ANY example output, it is WRONG — do not submit it. Switch to a brute-force simulation or a different algorithmic approach. Common errors include: off-by-one in loop bounds, incorrect inequality direction (strict vs non-strict), missing edge cases (n=1, empty input), algebraic simplifications that lose information, and overlooking constraints (e.g., 'each flavour must be used' implies a minimum quantity of 1 per item, not just selecting the cheapest). When a problem involves simulation with stacking effects or time-based events, simulate the first few steps explicitly rather than relying on a closed-form formula.
- **Validate Recursive Formulas**: When deriving a recurrence (e.g., `dp[i] = f(dp[j])`), verify that the state `j` fully captures all necessary information. If the transition depends on more than just `dp[j]` (e.g., the specific path taken, or a range of values), the recurrence is incomplete and will produce wrong results. Trace through a small example to confirm the recurrence holds.
- **Pre-Submission Checklist**: Before writing the final code block, explicitly verify: (1) Trace the algorithm on ALL provided examples and confirm outputs match exactly. (2) State the time complexity and confirm it fits within constraints (e.g., n=2*10^5 requires O(n log n) or better, not O(n^2)). (3) Scan the code for any variable used before assignment or defined in a different function scope. (4) Confirm all helper functions and data structures (e.g., inverse arrays, adjacency lists) are initialized before use.

- **Runtime Safety**: Ensure the program does not crash on any valid input. Common crash causes: (1) Index out of bounds when parsing input (check `len(data)` before indexing). (2) Division by zero. (3) Calling `int()` on a non-numeric string. (4) Recursion depth exceeded (use iterative BFS/DFS for large trees). (5) `KeyError` when accessing dictionaries with missing keys (use `.get(key, default)`). Wrap risky parsing in try/except or add explicit length checks. If the problem has multiple test cases, ensure the parsing loop correctly advances the index pointer by the right number of tokens per case.

- **Line-based parsing for mixed-type rows**: When input rows contain integers followed by a string with spaces (e.g., `1 1 WhoDoesntLoveChefBook`), use `sys.stdin.read().split('\n')` to preserve line structure, then split each line individually and join the string portion: `parts = line.split(); f = int(parts[0]); p = int(parts[1]); s = ' '.join(parts[2:])`. Token-based `.split()` on the entire input loses line boundaries and merges string content across rows.

- **Floating-Point Precision**: When the problem specifies a precision tolerance (e.g., `10^{-6}`), output with sufficient decimal places. Use `print(f"{result:.10f}")` or `print("{:.10f}".format(result))` to ensure enough digits. Do NOT round to 7 decimal places if the expected output has more. If the problem does not specify precision, print the full float or use `repr()` for exact representation. When computing distances, use `math.sqrt()` or `** 0.5` but be aware of floating-point accumulation errors in iterative computations.

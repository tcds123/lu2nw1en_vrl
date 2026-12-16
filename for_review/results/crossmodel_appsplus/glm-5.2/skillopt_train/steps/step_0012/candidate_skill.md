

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

- **LeetCode-style string arguments**: When a LeetCode problem takes string arguments (e.g., `version1: str, version2: str`), the stdin typically contains the strings on separate lines. Use `sys.stdin.read().splitlines()` or `sys.stdin.readline()` to read them, NOT `split()` which breaks strings containing spaces or dots. For a single string argument (e.g., `s: str`), read the first line with `sys.stdin.readline().strip()`. Do NOT assume a length prefix precedes the string. For two string arguments, read two separate lines.

### Output
- **Collect output lines in a list** and write once at the end via `sys.stdout.write("\n".join(out))` rather than printing incrementally. This reduces I/O overhead, especially for large output.

### Code Structure
- **Wrap solution logic in a `solve()` function** and call it at the bottom of the file. No `if __name__ == '__main__'` guard is needed—the program runs top-to-bottom. This keeps code clean and allows early `return` for edge cases.

## Algorithmic Shortcuts

### Parity Tracking
When a problem only asks whether a count is odd or even, track parity with XOR (`^ 1`) instead of the full count. For example, reversing a segment of length `L` flips inversion parity by `(L*(L-1)//2) % 2`.

### Deferred State Updates for Grouped Transitions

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

### Total Minus Violations (Complementary Counting)
When counting combinations that satisfy a primary constraint but must NOT satisfy a secondary constraint, compute the total satisfying the primary constraint via a simple formula, then subtract those that also violate the secondary constraint:
1. Compute the total valid under the primary constraint (e.g., all triples with distinct colors = `count_R * count_G * count_B`).
2. Enumerate only the violations of the secondary constraint (e.g., equally-spaced triples where `j - i == k - j`).
3. Answer = total - violations.
This avoids O(n³) enumeration when the violation set is sparse or has structure (e.g., O(n²) or O(n log n) to enumerate violations).
```python
total = cnt['R'] * cnt['G'] * cnt['B']  # all distinct-color triples
bad = 0
for j in range(1, n - 1):  # only equally-spaced triples
    d = 1
    while j - d >= 0 and j + d < n:
        if s[j-d] != s[j] and s[j] != s[j+d] and s[j-d] != s[j+d]:
            bad += 1
        d += 1
ans = total - bad
```
```python
ans = count_0 * count_1  # pairs where endpoints differ
```

### Space-Optimized 1D DP (Knapsack Style)

### Binary Search on Answer with Greedy Feasibility
When asked to find the minimum/maximum value satisfying a monotonic condition, binary search on the answer and verify feasibility with a linear or greedy check. If the problem asks "find the minimum day/step/cost such that X is possible," and feasibility is monotonic (if day `d` works, day `d+1` also works), use binary search:
```python
lo, hi = 1, n
ans = -1
while lo <= hi:
    mid = (lo + hi) // 2
    if feasible(mid):  # greedy check: can we achieve goal by day `mid`?
        ans = mid
        hi = mid - 1
    else:
        lo = mid + 1
```
The feasibility check is often a single-pass greedy simulation (e.g., scan days, accumulate preparation credits, spend them on exam days). This converts an O(n²) search into O(n log n).

### Bitmask Subset DP for Small Category Counts
When the number of distinct categories is small (≤ ~20) and you need to find an optimal ordering of categories, use DP over bitmask subsets. Precompute pairwise costs between categories, then:
```python
dp = [INF] * (1 << m)
dp[0] = 0
for mask in range(1 << m):
    for c in range(m):
        if not (mask & (1 << c)):
            dp[mask | (1 << c)] = min(dp[mask | (1 << c)], dp[mask] + cost[c][mask])
```
`cost[c][mask]` = cost of placing category `c` after all categories in `mask` (e.g., inversion count). Complexity is O(m · 2^m), feasible for m ≤ 20.

### Simulation with Cycle Detection
When a process transforms state deterministically and the state space is bounded (e.g., values < 100²), simulate step-by-step while tracking visited states in a set. Stop when you revisit a state (cycle detected) or can no longer proceed. Track the optimal value encountered and the step count at which it was achieved:
```python
visited = set()
visited.add((a, b))
best_val, best_step = start_val, 0
step = 0
while True:
    # apply transformation to get (next_a, next_b)
    step += 1
    val = next_a * 100 + next_b
    if val > best_val:
        best_val, best_step = val, step
    if (next_a, next_b) in visited:
        break
    visited.add((next_a, next_b))
```

### Telescoping Sum Simplification

### Prefix Sum for Range Queries
When answering multiple range-sum queries (e.g., sum of elements from index Q1 to Q2), precompute a prefix sum array in O(n) and answer each query in O(1): `prefix[i] = prefix[i-1] + a[i]`, then `sum(l, r) = prefix[r] - prefix[l-1]`. This converts O(n) per query to O(1). Handle queries where Q1 > Q2 by normalizing: `l, r = min(q1, q2), max(q1, q2)`.

### Interval Overlap Feasibility Check
When checking whether two ranges [lo1, hi1] and [lo2, hi2] can simultaneously be satisfied (e.g., total weight falls in both a computed range and a given range), test for overlap: ranges overlap iff `lo1 <= hi2 and lo2 <= hi1`. This avoids enumerating all possible values. Common application: each item has range [a-b, a+b], total range is [n*(a-b), n*(a+b)], check if this overlaps with the target range [c-d, c+d].

### Modular Inverse and Combinatorial Sums
When computing sums involving binomial coefficients modulo a prime, use Fermat's little theorem for modular inverse: `inv(x) = pow(x, MOD-2, MOD)`. Compute C(n, k) iteratively: `C(n, k+1) = C(n, k) * (n-k) * inv(k+1) % MOD`. For sums of the form `S = sum_{j=0}^{K} C(n, j) * w^j`, iterate j from 0 to K, maintaining running `comb` and `pow_w` values. **Guard degenerate cases** before computing inverses: if a parameter value makes the inverse undefined (e.g., M-1 = 0 when M=1), handle that case separately before the general formula.

### Bit-Decomposition for Pairwise XOR/AND/OR Sums
When computing `sum of f(A_i, A_j)` over all pairs where `f` is a bitwise operation (XOR, AND, OR), decompose by bit position. For each bit `k`, count how many numbers have bit `k` set (`cnt1`). The contribution of bit `k` to the XOR pair sum is `cnt1 * (n - cnt1) * 2^k` (pairs where exactly one has the bit set). Sum contributions over all bits, applying modular arithmetic per bit:
```python
for k in range(60):
    cnt1 = sum(1 for x in a if x & (1 << k))
    cnt0 = n - cnt1
    total = (total + cnt0 * cnt1 % MOD * pow(2, k, MOD)) % MOD
```
This reduces O(n^2) pairwise computation to O(n * bits).

### Sort + Single-Pass Adjacent Scan
When finding the minimum difference between any pair of elements (or counting pairs with minimum difference), sort the array first. The minimum difference is always between adjacent elements in sorted order. Scan adjacent pairs in one pass, tracking the running minimum and count:
```python
a.sort()
min_dist = a[1] - a[0]
count = 1
for i in range(1, n - 1):
    d = a[i + 1] - a[i]
    if d < min_dist:
        min_dist = d
        count = 1
    elif d == min_dist:
        count += 1
```
This converts an O(n^2) all-pairs comparison into O(n log n).

### Set-Based Structural Validation
When validating whether a set of points/elements matches an expected structural pattern (e.g., a 3x3 grid with center removed), use set operations:
1. Extract distinct coordinate values and check they match the expected count (e.g., exactly 3 distinct x-values and 3 distinct y-values).
2. Build the expected set of all required points.
3. Verify every expected point exists in the input set and any excluded point does NOT exist.
```python
s = set(pts)
for i in range(3):
    for j in range(3):
        if (i, j) == excluded: continue
        if (xs[i], ys[j]) not in s: return False
if excluded_point in s: return False
```
This is O(n) with hash sets and avoids complex geometric reasoning.

### Split-Point Enumeration for Partition Problems
When an array must be partitioned into a prefix and suffix such that different properties hold in each part (e.g., prefix keeps all 0s, suffix keeps all 1s), iterate over all n+1 split points. For each split point `i`, count valid elements in `s[0:i]` (matching prefix property) plus valid elements in `s[i:n]` (matching suffix property), and take the maximum:
```python
best = 0
for i in range(n + 1):
    cnt = sum(1 for j in range(i) if s[j] == 0) + sum(1 for j in range(i, n) if s[j] == 1)
    best = max(best, cnt)
```
This is O(n^2) for small n, or O(n) with prefix sums for larger n. It handles the boundary cases (i=0: all suffix, i=n: all prefix) naturally.
When a problem involves a sum of differences between adjacent terms (e.g., `(x₁-x₂)+(x₂-x₃)+...+(xₙ₋₁-xₙ)`), expand and cancel: the result telescopes to `x₁ - xₙ`. Only the boundary terms matter. Before implementing complex logic, check whether the objective function simplifies to a boundary-only expression. This applies to sums of consecutive differences, running sums with cancellation, and similar telescoping structures.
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

- **Single-value LeetCode output**: When a LeetCode problem returns a single integer or scalar and the expected output shows it wrapped in brackets (e.g., `[9]`, `[30]`), you MUST output the bracketed format: `print(f'[{result}]')`. Do NOT print the raw value. Check the expected output format in the examples carefully — if it has brackets, include them.
- **String return value LeetCode output**: When a LeetCode problem returns a string (e.g., `def convert(self, s: str, ...) -> str`) and the expected output shows `['"PAHNAPLSIIGYIR"']` or `['x']`, you MUST output the bracketed repr format: `print('[' + repr(result) + ']')`. Do NOT print the raw string. The expected format wraps the string in Python `repr()` (with quotes) inside square brackets.
- **General LeetCode output rule**: If the problem has a `class Solution` scaffold, the expected output is almost always the Python `repr()` of the return value, wrapped in brackets. When in doubt, use `print(repr(result))` or match the exact bracketed format shown in the examples.
- **Boolean Output**: When a problem expects a boolean result, match the exact casing shown in the examples. LeetCode-style problems typically use lowercase `true`/`false`. Python `print(True)` outputs `True`/`False` (capitalized), so explicitly convert: `print('true' if result else 'false')`. If the expected output is `[True]` or `[False]`, output that exact bracketed format.
- **Trailing Newline**: Always emit a trailing newline. When using `sys.stdout.write()`, append `"\n"` to the final output. When using `print()`, the newline is automatic.
- **Efficiency**: For large inputs, ensure the solution runs within time limits. Avoid O(n^2) or higher complexity when O(n log n) or O(n) is feasible.
- **Edge Cases**: Handle edge cases such as n=0, n=1, maximum constraints, and negative values explicitly.
- **Algorithm Verification (Mandatory)**: Before writing code, manually trace your core algorithm against ALL provided examples by computing the expected output step-by-step on paper. If your formula or greedy logic does not match ANY example output, it is WRONG — do not submit it. **Do NOT reverse-engineer a formula from examples** (e.g., guessing `m^(n-1)` from 3 data points) — this is almost always wrong. Instead, derive the formula from first principles or use a robust algorithm (DP, simulation, or brute-force if the search space is small). Common errors: (1) Oversimplified greedy that ignores a constraint. (2) Incorrect split point assumption. (3) Wrong direction priority for lexicographic minimization. (4) Missing edge cases — explicitly test n=0, n=1, and boundary values (e.g., all zeros, all identical elements) against your formula before committing. (5) Using `abs(diff)` per element instead of tracking cumulative prefix balance for adjacent-move problems. When a greedy or closed-form approach fails on any example, immediately switch to a more robust method.
- **Validate Recursive Formulas**: When deriving a recurrence (e.g., `dp[i] = f(dp[j])`), verify that the state `j` fully captures all necessary information. If the transition depends on more than just `dp[j]` (e.g., the specific path taken, or a range of values), the recurrence is incomplete and will produce wrong results. Trace through a small example to confirm the recurrence holds.
- **Pre-Submission Checklist**: Before writing the final code block, explicitly verify: (1) Trace the algorithm on ALL provided examples and confirm outputs match exactly. (2) State the time complexity and confirm it fits within constraints (e.g., n=2*10^5 requires O(n log n) or better, not O(n^2)). (3) Scan the code for any variable used before assignment or defined in a different function scope. (4) Confirm all helper functions and data structures (e.g., inverse arrays, adjacency lists) are initialized before use.

- **Implement Brute-Force Baseline First**: When the problem has small constraints or a straightforward brute-force solution (even if too slow for full marks), implement and test it FIRST before attempting an optimized approach. This verifies your understanding of the problem and provides a reference to check your optimized solution against. A working brute-force solution that passes small cases is better than an unfinished optimized solution that crashes.
- **Time-Box Your Reasoning**: If you have spent significant reasoning exploring multiple approaches without converging on a solution, STOP and implement the simplest correct approach you can think of, even if it is O(n^2) or brute-force. A correct but slow solution that passes small test cases is strictly better than an incomplete or crashing solution.

- **Line-based parsing for mixed-type rows**: When input rows contain integers followed by a string with spaces (e.g., `1 1 WhoDoesntLoveChefBook`), use `sys.stdin.read().split('\n')` to preserve line structure, then split each line individually and join the string portion: `parts = line.split(); f = int(parts[0]); p = int(parts[1]); s = ' '.join(parts[2:])`. Token-based `.split()` on the entire input loses line boundaries and merges string content across rows.

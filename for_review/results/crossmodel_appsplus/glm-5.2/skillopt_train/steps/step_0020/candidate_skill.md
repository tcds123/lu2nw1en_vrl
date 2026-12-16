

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

### Mapping Array for Batch Operations on Small Domains
When a sequence of operations (e.g., swaps, replacements) is applied to elements from a small fixed domain (e.g., lowercase letters, digits 0-9), maintain a direct mapping array and update it per operation, then apply the final mapping in a single pass over the data. This avoids O(n*m) repeated scanning of the full dataset:
```python
mapping = {chr(ord('a') + i): chr(ord('a') + i) for i in range(26)}
for x, y in operations:
    for c in mapping:
        if mapping[c] == x: mapping[c] = y
        elif mapping[c] == y: mapping[c] = x
result = ''.join(mapping[c] for c in data_string)
```
This is O(domain_size * num_operations + data_size) instead of O(num_operations * data_size).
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

### Segment Tree with Level-Dependent Operations
When a sequence of 2^n elements is repeatedly combined pairwise (e.g., alternating OR/XOR layers), use a segment tree where each level applies a different operation. For point updates, update the leaf then recompute all ancestors up to the root, applying the correct operation based on the node's depth:
```python
size = 1 << n
tree = [0] * (2 * size)
# build: for level in 1..n, combine children with OR if level odd, XOR if even
# update: set leaf, then walk up applying level-based op
tree[size + p] = b
idx = (size + p) // 2
level = 1
while idx >= 1:
    op_is_or = (level % 2 == 1)
    tree[idx] = (tree[2*idx] | tree[2*idx+1]) if op_is_or else (tree[2*idx] ^ tree[2*idx+1])
    idx //= 2; level += 1
```
This handles m=10^5 updates in O(m·n) time.

### Bounded Enumeration with Overflow Guard
When generating all values of the form p1^a · p2^b · ... within [l, r], use nested loops with division-based overflow checks instead of multiplication checks:
```python
v = 1
while v <= r:
    w = v
    while w <= r:
        if w >= l: count += 1
        if w > r // 3: break  # prevents w*3 from overflowing
        w *= 3
    if v > r // 2: break
    v *= 2
```
The `> r // base` check before multiplying avoids integer overflow in languages with fixed-width ints and is cleaner than post-multiply comparison.

### BFS + DP Over Mode State for Sequential Traversal
When traversing targets in order on a small graph (≤ ~100 nodes) with multiple movement modes (e.g., chess pieces), precompute BFS distances from every node for each mode, then use DP tracking which mode is active:
```python
dp = [(0, 0)] * num_modes  # (steps, replacements) at current target
for t in range(1, T):
    new_dp = [(INF, INF)] * num_modes
    for q in range(num_modes):  # ending mode
        for p in range(num_modes):  # starting mode
            if p == q:
                cost = dist[p][A][B]
            else:
                cost = 1 + min(dist[p][A][X] + dist[q][X][B] for X in range(M))
            new_dp[q] = min(new_dp[q], (dp[p][0] + cost, dp[p][1] + (p != q)))
    dp = new_dp
```
This handles mode switches as part of the DP state, optimizing both steps and switches lexicographically.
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

### Difference Array with Event-Based Sweep for Range Operations
When multiple range operations (add, multiply) are applied over positions and you need per-position final values, use a difference array or event lists instead of O(n*m) per-operation updates. For range multiply where each position's value is a product of all covering multipliers:
1. Create event lists: `events_add[pos]` and `events_rem[pos+1]` for each range [i,j] with multiplier k.
2. Sweep left to right, maintaining a running product. At each position, apply additions (multiply product by k) and removals (divide product by k).
3. Accumulate per-position results during the sweep.
```python
events_add = [[] for _ in range(N + 2)]
events_rem = [[] for _ in range(N + 2)]
for i, j, k in queries:
    events_add[i].append(k)
    events_rem[j + 1].append(k)
product = initial_value
total = 0
for r in range(1, N + 1):
    for k in events_add[r]: product *= k
    for k in events_rem[r]: product //= k
    total += product
```
This is O(N + M) instead of O(N*M). Use Python's big integers for exact arithmetic when products are large.

### 0-1 BFS on Modular State Space
When finding shortest path under cyclic constraints (e.g., traffic lights with green/red cycles), model state as (position, time_mod_cycle). Use 0-1 BFS with a deque: transitions that stay within the same cycle (cost 0 in terms of cycle count) go to the front, transitions that cross a cycle boundary (cost 1) go to the back. This finds the minimum number of cycle crossings, from which total time is computed:
```python
from collections import deque
dist = [[INF] * g for _ in range(m)]  # dist[island][time_in_cycle]
dist[start][0] = 0
dq = deque([(start, 0)])
while dq:
    pos, t = dq.popleft()
    for nxt in neighbors(pos):
        cost = move_cost(pos, nxt)
        new_t = t + cost
        if new_t < g:  # same cycle, 0-cost edge
            if dist[pos][t] < dist[nxt][new_t]:
                dist[nxt][new_t] = dist[pos][t]
                dq.appendleft((nxt, new_t))
        elif new_t == g:  # crosses cycle boundary, 1-cost edge
            if dist[pos][t] + 1 < dist[nxt][0]:
                dist[nxt][0] = dist[pos][t] + 1
                dq.append((nxt, 0))
```
State space is O(positions × cycle_length). Total time = red_waits × (g + r) + final_time_in_cycle.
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
- **Boolean Output**: When a problem expects a boolean result, match the exact casing shown in the examples. LeetCode-style problems typically use lowercase `true`/`false`. Python `print(True)` outputs `True`/`False` (capitalized), so explicitly convert: `print('true' if result else 'false')`. If the expected output is `[True]` or `[False]`, output that exact bracketed format.
- **Trailing Newline**: Always emit a trailing newline. When using `sys.stdout.write()`, append `"\n"` to the final output. When using `print()`, the newline is automatic.
- **Efficiency**: For large inputs, ensure the solution runs within time limits. Avoid O(n^2) or higher complexity when O(n log n) or O(n) is feasible.
- **Edge Cases**: Handle edge cases such as n=0, n=1, maximum constraints, and negative values explicitly.
- **Algorithm Verification (Mandatory)**: Before writing code, manually trace your core algorithm against ALL provided examples by computing the expected output step-by-step on paper. If your formula or greedy logic does not match ANY example output, it is WRONG — do not submit it. **Do NOT reverse-engineer a formula from examples** (e.g., guessing `m^(n-1)` from 3 data points) — this is almost always wrong. Instead, derive the formula from first principles or use a robust algorithm (DP, simulation, or brute-force if the search space is small). Common errors: (1) Oversimplified greedy that ignores a constraint. (2) Incorrect split point assumption. (3) Wrong direction priority for lexicographic minimization. (4) Missing edge cases — explicitly test n=0, n=1, and boundary values (e.g., all zeros, all identical elements) against your formula before committing. (5) Using `abs(diff)` per element instead of tracking cumulative prefix balance for adjacent-move problems. When a greedy or closed-form approach fails on any example, immediately switch to a more robust method.
- **Validate Recursive Formulas**: When deriving a recurrence (e.g., `dp[i] = f(dp[j])`), verify that the state `j` fully captures all necessary information. If the transition depends on more than just `dp[j]` (e.g., the specific path taken, or a range of values), the recurrence is incomplete and will produce wrong results. Trace through a small example to confirm the recurrence holds.
- **Pre-Submission Checklist**: Before writing the final code block, explicitly verify: (1) Trace the algorithm on ALL provided examples and confirm outputs match exactly. (2) State the time complexity and confirm it fits within constraints (e.g., n=2*10^5 requires O(n log n) or better, not O(n^2)). (3) Scan the code for any variable used before assignment or defined in a different function scope. (4) Confirm all helper functions and data structures (e.g., inverse arrays, adjacency lists) are initialized before use.

- **Time-Box Your Reasoning — Write Code Early**: Your output is length-limited. If you spend too many tokens on reasoning, you will run out of budget before writing the code block, producing NO code and scoring zero. Keep reasoning concise (under ~150 words). If the problem is complex, state the key insight in 1-2 sentences and immediately write a working solution — even if it is brute-force or O(n^2). A correct but slow solution that passes small cases is strictly better than an incomplete solution that never gets written. Do NOT derive step-by-step proofs in your response.

- **Line-based parsing for mixed-type rows**: When input rows contain integers followed by a string with spaces (e.g., `1 1 WhoDoesntLoveChefBook`), use `sys.stdin.read().split('\n')` to preserve line structure, then split each line individually and join the string portion: `parts = line.split(); f = int(parts[0]); p = int(parts[1]); s = ' '.join(parts[2:])`. Token-based `.split()` on the entire input loses line boundaries and merges string content across rows.

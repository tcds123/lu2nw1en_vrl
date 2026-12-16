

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

- **Line-based parsing**: when input lines contain spaces or structured prefixes (e.g., `A.description`, grid rows), use `sys.stdin.read().splitlines()` to preserve line structure, then parse each line individually. Token-based `.split()` merges across lines and loses structure.

### Output
- **Collect output lines in a list** and write once at the end via `sys.stdout.write("\n".join(out))` rather than printing incrementally. This reduces I/O overhead, especially for large output.

### Code Structure
- **Wrap solution logic in a `solve()` function** and call it at the bottom of the file. No `if __name__ == '__main__'` guard is needed—the program runs top-to-bottom. This keeps code clean and allows early `return` for edge cases.

## Algorithmic Shortcuts

### Parity Tracking
When a problem only asks whether a count is odd or even, track parity with XOR (`^ 1`) instead of the full count. For example, reversing a segment of length `L` flips inversion parity by `(L*(L-1)//2) % 2`.

### Deferred State Updates for Grouped Transitions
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
- **Trailing Newline**: Always output a trailing newline. Prefer `print()` or append `"\n"` to the final output string. Using `sys.stdout.write()` without a final newline may cause mismatches on strict checkers.
- **Efficiency**: For large inputs, ensure the solution runs within time limits. Avoid O(n^2) or higher complexity when O(n log n) or O(n) is feasible.
- **Edge Cases**: Handle edge cases such as n=0, n=1, maximum constraints, and negative values explicitly.
- **No Main Guard**: NEVER use `if __name__ == '__main__':` guard. The program must run top-to-bottom. Using it causes runtime errors in the evaluation environment.
- **Algorithm Verification**: Before finalizing, manually trace your core algorithm logic against ALL provided examples. Pay special attention to ordering rules (e.g., priority queues, tie-breaking), mathematical definitions (e.g., proper factors exclude 1 and the number itself unless specified), and simulation state transitions. If the output does not match, debug the core logic before submitting. Do not assume complex algebraic shortcuts are correct without verification. If a greedy approach fails on an example, switch to a more robust method (e.g., DP, simulation with correct state).

## Input Format Verification
- **Do not assume input format from problem scaffolds.** LeetCode-style scaffolds (e.g., `class Solution`, function signatures) often do not reflect the actual stdin format. If the problem does not explicitly state the input format, carefully infer it from the examples.
- **Grid/Matrix inputs**: Unless the problem explicitly states dimensions are given, grids are often provided as raw rows. Do not prepend dimension parsing unless specified in the input description.
- **String inputs**: If strings can contain spaces, use `sys.stdin.readline()` instead of `split()` to preserve them.

## Defensive Coding for Runtime Safety
- **Test edge cases mentally before submitting**: Trace through n=1, n=2, n=k, and empty inputs to ensure no index-out-of-bounds or division-by-zero errors occur.
- **Guard array accesses**: When indexing into arrays (especially with computed indices from binary search or arithmetic), ensure the index is within bounds. For example, after a binary search that may return -1 or n, check bounds before accessing `a[p]` or `dp[p+1]`.
- **Handle n=k explicitly**: When the problem asks for subsequences of length k and n equals k, there is exactly one subsequence (the whole array). Ensure the DP or combinatorial logic handles this without crashing.

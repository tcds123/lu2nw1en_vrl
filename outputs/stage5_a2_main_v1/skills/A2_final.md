# Competitive Programming Heuristics

## Input Parsing
- Read the problem carefully: how many test cases per run? Is the first token `n` (size) or `t` (number of queries)? Misreading this is the #1 cause of wrong-answer.
- Parse multi-line / multi-token input robustly: read all tokens once into a list, then index, rather than interleaving `input()` calls that assume line boundaries.
- Decide input types up front: integers vs floats vs strings. Cast once, reuse.
- **Condition**: A problem involves massive test case counts or total input sizes (e.g., `t` or `n` up to 10^6).
  **Action**: Use fast I/O by reading the entire input at once via `sys.stdin.buffer.read().split()` and processing tokens sequentially. Avoid per-test-case overhead like redundant list copies or function calls in tight loops.
  *Example*: 
  ```python
  import sys
  def solve():
      data = sys.stdin.buffer.read().split()
      t = int(data[0])
      idx = 1
      out = []
      for _ in range(t):
          n = int(data[idx]); idx += 1
          a = list(map(int, data[idx:idx+n])); idx += n
          # process and append to out
      sys.stdout.write('\n'.join(out))
  ```
  **Avoid**: Using `input()` in a loop for massive inputs, which causes Time Limit Exceeded (TLE) due to I/O overhead.

## Output Format
- Match the exact output spec: one answer per line vs space-separated; "YES"/"NO" vs "Yes"/"No" vs 1/0; trailing spaces; decimal precision.
- When the spec is ambiguous, follow the sample I/O literally — it is ground truth for format.

## Execution Environment & I/O Mode
- **Condition**: The task provides a class/method skeleton (e.g., `class Solution: def solve(self, args) -> ReturnType`) instead of standard stdin/stdout instructions.
  **Action**: Implement the solution strictly within the provided class and method signature, returning the result using the `return` keyword. Do NOT write a standalone script with `if __name__ == '__main__':`, do NOT read from `sys.stdin`, and do NOT use `print()`.
  *Example*: 
  ```python
  class Solution:
      def solve(self, nums: List[int]) -> int:
          # algorithm logic here
          return ans
  ```
  **Avoid**: Writing standalone scripts that read from `sys.stdin.read()` and `print()` the output, which causes a runtime error or stdout mismatch because the judge expects a function return value.
- **Condition**: The task provides a bare function skeleton (e.g., `def solve():` or `def solve(args):`) without standard I/O instructions, and the testing harness evaluates the function's return value.
  **Action**: Implement the solution strictly within the provided function signature. If the function takes parameters, use them directly. If it takes no parameters, read from `sys.stdin` inside the function. Return the final result using the `return` keyword.
  *Example*: 
  ```python
  def solve(n: int, m: int, a: int) -> int:
      # Use n, m, a directly from the signature
      return ((n + a - 1) // a) * ((m + a - 1) // a)
  ```
  **Avoid**: Ignoring the provided function parameters and attempting to parse input via `sys.stdin.read()`, or writing a standalone script with `if __name__ == '__main__':`, which causes a crash or timeout when the harness imports and calls the function directly.
- **Condition**: The testing harness reports a stdout mismatch where the expected output is a Python list literal (e.g., `--- want --- [2]` or `['"210"']`) for a function or class skeleton task.
  **Action**: Recognize that the evaluation environment is likely executing your code via `eval()` or a custom wrapper that expects the method to return the exact Python object. Return the native object (e.g., a list, string, or integer) directly rather than printing a string representation.
  *Example*: 
  ```python
  # If the expected output is [9] but your method returns 9:
  class Solution:
      def solve(self, s: str) -> int:
          ans = 0
          # ... logic ...
          return [ans]  # Match the expected list format
  ```
  **Avoid**: Printing results line-by-line or as formatted strings (e.g., `print(1)` producing `1`) when the harness expects a Python object return value, leading to a stdout mismatch.

## Correctness Discipline
- **Condition**: Solving any competitive programming problem, especially before writing the core algorithm or when dealing with complex mathematical formulas and edge cases.
  **Action**: Mandatorily hand-trace the provided sample input/output on paper before writing any code. Map the input to the proposed model, manually simulate the algorithm step-by-step recording intermediate values, and verify the expected output is reproduced exactly.
  *Example*: Before coding a DP transition, write down the state arrays for the first 2-3 steps of the sample input. Confirm the mathematical operations (e.g., modular inverse, range updates) match the intended probabilities.
  **Avoid**: Jumping straight to coding based on a high-level understanding without hand-verifying against the sample, leading to fundamental modeling errors, off-by-one mistakes, or unhandled edge cases going unnoticed.
- Check edge cases: empty input, n=1, n=2, all-equal values, negative numbers, maximum n, already-sorted input.
- Verify the algorithm's correctness argument (greedy choice / invariant / monotonicity) — not just that it "feels right".
- Confirm complexity fits the constraints: n ≤ 10^5 ⇒ O(n log n) is safe, O(n^2) is not; n ≤ 20 ⇒ exponential is fine.

## Common Pitfalls
- Off-by-one in loops and ranges: `range(n)` vs `range(1, n+1)`; half-open vs closed intervals.
- Using `==` on floats; scale to integers or use an epsilon when the problem allows.
- Mutating a shared structure across test cases inside one run — reinitialise per case.
- Forgetting to flush or printing debug output to stdout (it corrupts the answer stream). Remove all debug prints.

## Algorithmic Patterns

### Sliding Window & Two Pointers
- **Condition**: Solving a sliding window or two-pointer problem where the window validity depends on an order statistic condition after inserting a value K (e.g., K becomes the 2nd largest).
  **Action**: Translate the order statistic condition into a counting constraint on the original array elements. For K to be the j-th largest after insertion, the subarray must contain exactly j-1 elements strictly greater than K. Elements equal to K do not push K to a lower rank. Implement the sliding window shrinking only when this count exceeds j-1.
  *Example*: Condition: K is 2nd largest. Constraint: subarray has exactly 1 element > K. Sliding window tracks `count_gt_k`. Shrink while `count_gt_k > 1`.
  **Avoid**: Conflating 'greater than K' with 'greater than or equal to K' (`>= K`). This incorrectly shrinks the window on elements equal to K, causing the algorithm to miss the longest valid segment.

### Array Extrema & Triples
- **Condition**: Solving a problem that asks to find any triple (i, j, k) in a sorted array satisfying or violating a monotonic condition (e.g., triangle inequality).
  **Action**: Exploit the sorted order to test the extreme candidate first. For violation problems, the triple (1, 2, n) is the most likely to violate the property because it maximizes the largest element and minimizes the sum of the two smaller ones. Check this single triple in O(1) before attempting any complex search.
  *Example*: To find a triple violating the triangle inequality: check if `a[0] + a[1] <= a[n-1]`. If true, output `1 2 n`.
  **Avoid**: Iterating only over consecutive triples (i, i+1, i+2) and reporting the first violation. This misses valid non-consecutive triples and can produce wrong output when the extreme indices provide the answer directly.

### Grid & Tiling Problems
- **Condition**: Solving a grid coloring/tiling problem where the output must be lexicographically minimum in row-major scan order.
  **Action**: Prioritize minimizing the earliest cells in scan order above all else. Use a greedy cell-by-cell approach: for each cell, try letters from 'A' upwards, and commit to the first letter that does not violate the square-region constraint. 1x1 squares are always valid; prefer them if they allow a smaller letter at the current cell than extending a larger square would.
  *Example*: At cell (0,1), placing 'B' (a 1x1 square) gives prefix 'AB'. Placing 'A' to extend a 2x2 square gives 'AA'. Since 'AB' < 'AA' at the second position, choose 'B'.
- **Condition**: Solving a partition or assignment problem on a grid where items must be placed such that no two items of the same class share an edge.
  **Action**: Model the grid as a bipartite graph using the parity of (row + col). The grid splits into two independent sets: cells where (i+j) is even, and cells where (i+j) is odd. Assign one class of items entirely to the even-parity cells and the other class to the odd-parity cells. A valid assignment exists if and only if the size of each class is ≤ the size of its corresponding parity set.
  *Example*: For a 2x2 grid, even-parity cells are (0,0) and (1,1) [count=2], odd-parity cells are (0,1) and (1,0) [count=1]. Assign Democrats to even cells, Republicans to odd cells. Fill remaining cells with 0.
  **Avoid**: Treating the grid as a generic 2D array and attempting greedy placement or backtracking without recognizing the underlying bipartite structure, which leads to complex and potentially incorrect logic.

### Constraint Minimization
- **Condition**: Solving a problem where the answer involves minimizing the sum of two variables (e.g., X + Y) subject to a constraint array, and a larger X relaxes the requirement on Y.
  **Action**: Iterate the primary variable (X) from its maximum possible value down to 0. Maintain a running suffix maximum of the required secondary variable (Y). At each step, the cost is `X + current_suffix_max_of_Y`. The answer is the minimum cost encountered. This correctly captures the tradeoff because choosing a specific X means you must also satisfy the Y-requirements of all smaller X values.
  *Example*: 
  ```python
  suffix_max = 0
  for dx in range(MAX_COORD, -1, -1):
      suffix_max = max(suffix_max, req_y[dx])
      ans = min(ans, dx + suffix_max)
  ```

### Graph Problems
- **Condition**: Solving a 'maximum weight subgraph' problem where the objective is to maximize (sum of selected edge weights) - (sum of selected vertex weights), and all edge weights are positive.
  **Action**: Recognize this as a classic minimum-cut / maximum-closure problem. Build a flow network: Source S connects to each edge-node with capacity = edge weight. Each edge-node connects to its two endpoint vertex-nodes with capacity = infinity. Each vertex-node connects to Sink T with capacity = vertex weight. The maximum subgraph weight = (sum of all edge weights) - (min S-T cut).
  *Example*: For a graph with edges (u,v,w), build network: S->edge_i (cap w_i), edge_i->u (cap INF), edge_i->v (cap INF), v_i->T (cap a_i). Answer = total_edge_weight - maxflow(S,T).
  **Avoid**: Greedy local selection like 'include vertex v if a_v < half the sum of incident edge weights'. This fails because it ignores whether neighboring vertices are actually selected, leading to counting edge weights that are never realized.
- **Condition**: Solving a graph partition problem where the target structure is a complete multipartite graph (e.g., partitioning vertices into k independent sets that are pairwise fully connected).
  **Action**: Exploit the complement graph. In a complete multipartite graph, two vertices are in the same part if and only if they are NOT connected by an edge. Thus, the parts correspond exactly to the connected components of the complement graph. Build the complement graph, find its connected components, and if there are exactly k non-empty components, assign each component a distinct label.
  *Example*: To partition into 3 sets: build complement graph (edges exist where the original graph has none), find its connected components. If exactly 3 components exist, output the component ID for each vertex; else output -1.
  **Avoid**: Attempting to find non-adjacent vertices and propagate labels via BFS on the original graph, which risks incomplete assignment logic, incorrect early termination, or failing to group all mutually non-adjacent vertices together.

### Dynamic Programming & Knapsack
- **Condition**: Solving a problem that asks to count elements that are 'unnecessary' or 'redundant' for achieving a threshold sum (e.g., subset sum >= K), where elements can be large but the threshold K is small.
  **Action**: Cap the knapsack DP array at K. An element a_i is NECESSARY if there exists a subset of the *other* elements with sum S < K such that S + a_i >= K. Query the DP for any sum in the range [K - a_i, K - 1]. If no such sum exists, the element is unnecessary. Handle items >= K separately as they trivially reach the target.
  *Example*: 
  ```python
  if ai >= K:
      # handle as immediate success
  else:
      necessary = any(dp[s] for s in range(K - ai, K))
      if not necessary: ans += 1
  ```
  **Avoid**: Assuming a_i < K and only checking if the sum of *all* other remaining items is small enough, which misses intermediate subset sums that make the item necessary. Also avoid adding large items (>= K) directly into a DP array of size K without bounds checking.

### Data Structures
- **Condition**: Solving a problem that requires maintaining a dynamic subset of elements (insertions and deletions) that needs to repeatedly yield its minimum or maximum value (e.g., dynamic median, dynamic top-k, sliding window extrema).
  **Action**: Use lazy deletion: maintain a separate dictionary or multiset (`deleted_counts`) of elements pending removal. When querying the top of the heap, pop elements while they exist in the deletion map, decrementing the count. Alternatively, use a balanced BST or an order-statistics tree if available.
  *Example*: 
  ```python
  deleted = collections.Counter()
  # To delete x: deleted[x] += 1
  # To get min:
  while heap and deleted[heap[0]] > 0:
      deleted[heappop(heap)] -= 1
  minimum = heap[0]
  ```
  **Avoid**: Using `heap.remove(x)` followed by `heappop` or `heapify` to handle deletions, as this degrades to O(N) time and often breaks heap invariants if not carefully re-heapified.

## Final Check
- Before submitting, trace the smallest non-trivial case and one boundary case through your code, and confirm the output matches the expected format exactly.
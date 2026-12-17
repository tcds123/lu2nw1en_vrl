# 冻结技能原文与真实父本逐段 diff

文件保留原字节。Step 3 和 Step 8 是从同一父本 Step 2 分叉，不能叙述为先加后删。每步父本来自上一历史事件的 `current_origin`，对照当前 `step_record.json` 与技能版本。规则来源按 `ranked_edits.json` / `edit_apply_report.json`；失败模式由 `trajectory_digest.json` 标注，是训练反思诊断（不是验证题因果）。

## pro_s0
- 初始技能组件：`for_review/results/crossmodel_appsplus/pro/skillopt_train/skills/skill_v0000.md`（**0 字节**，原件 [pro_s0_skill_component.txt](pro_s0_skill_component.txt)）。原文 `pro_s0.md` 是该空组件经原生 `_build_system` 产生的完整 system prompt，模板 `rl/train/verl1/skill_evolution/code/skillopt/envs/appsplus/prompts/rollout_system.md`，SHA-256 `4fbece7c1f2a782e375d0c3218fa00960db87225f3d648681e030b4e866ae0e1`。
- 配置虽写 `skillopt/envs/appsplus/skills/initial.md`，trainer 只有该相对路径在运行 CWD 存在才会加载；实际归档 v0000 是空，且 Step 1 对初始化启发规则的锚点执行了 `fallback_append`。不能把 1797 字符的初始化模板（也被其他 S0 线使用）当成 Pro SkillOpt baseline prompt。

## pro_step02
- 原文：[pro_step02.md](pro_step02.md)；源 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0002/candidate_skill.md`；SHA-256 `0140e2d04c8f49ddcb9cf334d7b7a9cd6b3b46799b70ddbd489f85fbec2fb41d`。
- 父本：Step 1 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0001/candidate_skill.md`；历史动作 `accept_new_best`；候选 51/99，对父本选优 50/99。
- 入选编辑（按实际应用表次序，替换表示删除旧文本后改写）：
  - `append` / `applied_append` / `failure` / support=8：## Output Format Fidelity
  - `append` / `applied_append` / `failure` / support=6：## Output Formatting for String Results
  - `append` / `applied_append` / `success` / support=8：## Problem Simplification
  - `append` / `applied_append` / `success` / support=8：## Edge Cases via Guard Clauses
- 生成时的训练失败诊断摘要（不是逐题比较，也不是已确认根因）：
  - 1 条标注：IncompleteTrajectory: Trajectories terminated with nonzero returncode=1 due to truncated or syntactically incomplete output.
  - 8 条标注：FormatMismatch: Trajectory printed 2 instead of array-like output [0] or mismatched expected sequence (e.g., 2,2,3... vs 2,1,3...).
  - 5 条标注：AlgorithmicError: Trajectory 3 had correct logic but produced wrong output on one test case due to off-by-one or grouping mistake.

[完整 unified diff](pro_step02.diff)

```diff
--- pro/step_0001
+++ pro/step_0002
@@ -30,3 +30,17 @@
 - Before coding, analyze the problem for invariants or necessary/sufficient conditions that can simplify the logic (e.g., XOR–sum relationships, parity of change, independent subproblems).
 - For problems with multiple move types or step costs, consider whether a 0-1 BFS or Dijkstra is needed instead of plain BFS/DFS (cost-0 edges require deque-based processing).
 - Systematically list edge cases before writing the main logic: minimal n, n=1, perfect squares, parity flips, and modulo boundaries. Verify your algorithm handles them correctly.
+
+## Output Format Fidelity
+- if the expected output is a list (e.g., `[0]`, `[1, 2, 3]`), print exactly that list representation using `print(your_list)` (Python's list display). Do not print a bare integer or space-separated numbers.
+- For problems with multiple test cases, ensure outputs are separated by newlines or spaces exactly as specified.
+- When in doubt, mimic the sample output format precisely.
+
+## Output Formatting for String Results
+- When the problem states that the result must be a string (e.g., ``"210"``), output the string representation including quotes by using `print(f'"{result}"')` or `print('"' + result + '"')`. Do not output the bare value.
+
+## Problem Simplification
+- Before coding, rewrite the objective mathematically to isolate the true decision variables. E.g., "minimize |points gained - points lost| over all target characters" becomes `min_{k in [97,122]} |n*k - sum(ord(s[i]))|`, which is computed in O(n + |alphabet|) instead of O(n * |alphabet|).
+
+## Edge Cases via Guard Clauses
+- Handle degenerate cases (e.g., profit impossible, insufficient operations, already at target) at the very beginning with simple `if` guards and immediate output/return. This keeps the main algorithm focused on the non-trivial case and prevents off-by-one errors slipping into the general logic.
```

## pro_step03
- 原文：[pro_step03.md](pro_step03.md)；源 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0003/candidate_skill.md`；SHA-256 `6989a552165157c78e81b734bc651bb59d832c82fbc8a1871bda2b5fb82ce1ae`。
- 父本：Step 2 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0002/candidate_skill.md`；历史动作 `reject`；候选 50/99，对父本选优 51/99。
- 入选编辑（按实际应用表次序，替换表示删除旧文本后改写）：
  - `append` / `applied_append` / `failure` / support=7：## CRITICAL: Output Length Management
  - `append` / `applied_append` / `success` / support=8：## Multi Test-Case Input Iteration
  - `append` / `applied_append` / `failure` / support=8：## Pre-Submission Output Verification
  - `append` / `applied_append` / `success` / support=8：## State Machine via Loop Phases
- 生成时的训练失败诊断摘要（不是逐题比较，也不是已确认根因）：
  - 10 条标注：IncompleteTrajectory: Five trajectories exited with nonzero return code, indicating the agent output was truncated (e.g., incomplete code block or commentary) before the full solution could be extracted/run.
  - 5 条标注：AlgorithmicError: Clock-angle calculation returns wrong winner (prints '1' instead of '3' for first test case).

[完整 unified diff](pro_step03.diff)

```diff
--- pro/step_0002
+++ pro/step_0003
@@ -44,3 +44,20 @@
 
 ## Edge Cases via Guard Clauses
 - Handle degenerate cases (e.g., profit impossible, insufficient operations, already at target) at the very beginning with simple `if` guards and immediate output/return. This keeps the main algorithm focused on the non-trivial case and prevents off-by-one errors slipping into the general logic.
+
+## CRITICAL: Output Length Management
+- The ONLY thing that matters is the final ```python ... ``` block. The output must be EXACTLY one fenced code block. Do NOT write ANY text before the opening fence or after the closing fence. If you are running out of output tokens, DELETE all intermediate reasoning, commentary, and non-code text. A truncated code block results in instant failure, while missing commentary has zero cost.
+- Before generating the final code block, count your remaining budget and be ready to drop everything except the working program. The closing ``` must be the final characters of your response.
+- Never output placeholder, pseudo-code, or rambling if you cannot fit the full solution — erase text aggressively to make room.
+
+## Multi Test-Case Input Iteration
+- When using an iterator over all tokens for multiple test cases, if a case is determined early (e.g., defeat is confirmed), still consume all remaining tokens for that case from the iterator to keep the iterator at the correct position for the next test case. This prevents misalignment without needing to break the loop structure.
+
+## Pre-Submission Output Verification
+- Before finalising, inspect the sample output given in the problem. Determine the exact Python class/type of the expected output: integer, float, string with quotes, list, tuple, etc.
+- If the expected output is a list (e.g., `[3]`, `[0, 1]`), you MUST print a Python list using `print(your_list)`. Do NOT print a bare integer, even if the list contains a single element.
+- If the expected output is a string with surrounding quotes (e.g., `\"210\"`), print with quotes. If it's a plain integer/float, print it with correct formatting.
+- After writing your code, trace the printed output for the given examples and confirm they match character-for-character (including brackets and commas) before finalising.
+
+## State Machine via Loop Phases
+- For problems requiring validation of a sequence shape (increasing, constant, then decreasing), use a pointer/index that advances through consecutive phases in a single while loop. Check each phase's condition (e.g., strictly less, equal, strictly greater) sequentially and verify the pointer reaches the end. This avoids complex flags and multiple passes.
```

## pro_step08
- 原文：[pro_step08.md](pro_step08.md)；源 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0008/candidate_skill.md`；SHA-256 `e203794a680dbd660a96e8d77195276a56bb930990fe0c41617ed82e8b70f1ce`。
- 父本：Step 2 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0002/candidate_skill.md`；历史动作 `accept_new_best`；候选 53/99，对父本选优 51/99。
- 入选编辑（按实际应用表次序，替换表示删除旧文本后改写）：
  - `replace` / `applied_replace` / `failure` / support=8：### Output — ABSOLUTE REQUIREMENT (no exceptions)
  - `append` / `applied_append` / `failure` / support=8：## Before You Write ANY Output
  - `append` / `applied_append` / `success` / support=5：## Split-Point Accumulator
- 生成时的训练失败诊断摘要（不是逐题比较，也不是已确认根因）：
  - 10 条标注：IncompleteTrajectory: Trajectories terminated with nonzero returncode=1; code blocks truncated, corrupted by non-code rambling, or syntactically incomplete.
  - 6 条标注：FormatMismatch: Trajectories printed a bare value (integer 9, float 2100.0000000000) when the expected output was a bracketed list ([9]) or a float with no trailing zeros (2100.0).

[完整 unified diff](pro_step08.diff)

```diff
--- pro/step_0002
+++ pro/step_0008
@@ -4,9 +4,12 @@
 ### Input
 - Use `sys.stdin.read().split()` to consume all tokens at once, then iterate with an index or `iter`. Do **not** mix `sys.stdin.read()` with `input()` or `sys.stdin.readline()` — that leads to data loss.
 - After reading all tokens, parse exactly the required number of values per test case. Do not rely on accidental newlines.
-### Output
-- Produce exactly ONE ```python ... ``` code block containing the full, correct, self-contained program. The block must contain **only** Python code — no markdown prose, no trailing explanations, no incomplete thoughts. If you hit a length limit, cut commentary, not code.
-- When printing numbers, especially floating-point, avoid unnecessary trailing zeros (e.g., print the result as 166.0, not 166.0000000000). Match the sample output format exactly.
+### Output — ABSOLUTE REQUIREMENT (no exceptions)
+- Your ENTIRE response must be EXACTLY one ```python ... ``` code block and NOTHING ELSE. The first character of your response must be the backtick that begins ```python. The last characters must be the backticks of the closing fence ``` alone, with no trailing newline or whitespace.
+- Inside the block, output ONLY valid Python code. No markdown, no natural-language commentary, no roleplay, no hints, no apologies. If you accidentally type any non-code text, DELETE it immediately.
+- Truncation of the code block fails instantly. If you are approaching the output token limit, delete ALL commentary and non-essential code to make room for the closing fence.
+- For floating-point results, strip superfluous trailing zeros: use `print(f'{result:.10f}'.rstrip('0').rstrip('.'))` or `print(str(result).rstrip('0').rstrip('.'))` to avoid printing `2100.0000000000` when `2100.0` is expected.
+- For integer results, ensure you output exactly the expected Python type. If the sample output shows a list (e.g., `[9]`, `[0]`), you MUST print a list, not a bare integer. Use `print([result])` if a single-element list is needed. Verify against the sample output character-by-character.
 
 ## Incremental Computation
 - Where possible, compute counts, sums, or other aggregates in the same loop that parses input to avoid extra passes over the data.
@@ -44,3 +47,16 @@
 
 ## Edge Cases via Guard Clauses
 - Handle degenerate cases (e.g., profit impossible, insufficient operations, already at target) at the very beginning with simple `if` guards and immediate output/return. This keeps the main algorithm focused on the non-trivial case and prevents off-by-one errors slipping into the general logic.
+
+## Before You Write ANY Output
+- Inspect the problem's sample output to determine the required type and format: integer, float, list, string with quotes, etc.
+- If the output is a list: build your answer as a Python list and print it with `print(your_list)`. Never `print(your_int)`.
+- If the output is a float: format it without trailing zeros using `print(f'{value:.10f}'.rstrip('0').rstrip('.'))` or equivalent.
+- If the output is a string with surrounding quotes: print with quotes exactly as shown.
+- After finishing your code, mentally trace the printed output for the sample inputs and confirm it matches the sample output character-for-character, including brackets, commas, and spacing.
+
+## Split-Point Accumulator
+- For counting ways to split an array into three contiguous parts with equal sum = `target`, track prefix sums while iterating:
+  - Maintain `cnt` = number of positions where prefix sum equals `target`.
+  - When prefix sum equals `2*target` and we are not at the very last element, add `cnt` to the answer.
+- This runs in O(n) and naturally enforces the order `i <= j` without nested loops.
```

## pro_step14
- 原文：[pro_step14.md](pro_step14.md)；源 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0014/candidate_skill.md`；SHA-256 `9bd660f32e8f5de504229e2c2843072d11d08fa6eca58ccdab1751598bd58eff`。
- 父本：Step 8 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0008/candidate_skill.md`；历史动作 `reject`；候选 53/99，对父本选优 53/99。
- 入选编辑（按实际应用表次序，替换表示删除旧文本后改写）：
  - `replace` / `applied_replace` / `failure` / support=3：### Output — ABSOLUTE REQUIREMENT (no exceptions)
  - `insert_after` / `applied_insert_after` / `failure` / support=3：## Pre-Generation Type-Lock
- 生成时的训练失败诊断摘要（不是逐题比较，也不是已确认根因）：
  - 11 条标注：FormatMismatch: Trajectories printed a bare integer (5, 2, 1, 4, 157 wanted 16159) when the expected output format was a Python list (e.g., [2], [4]) or different integer.
  - 7 条标注：IncompleteTrajectory: Trajectories terminated with nonzero returncode=1 due to massive non-code rambling and commentary inside the code block, overflowing output tokens and truncating the block.

[完整 unified diff](pro_step14.diff)

```diff
--- pro/step_0008
+++ pro/step_0014
@@ -5,9 +5,23 @@
 - Use `sys.stdin.read().split()` to consume all tokens at once, then iterate with an index or `iter`. Do **not** mix `sys.stdin.read()` with `input()` or `sys.stdin.readline()` — that leads to data loss.
 - After reading all tokens, parse exactly the required number of values per test case. Do not rely on accidental newlines.
 ### Output — ABSOLUTE REQUIREMENT (no exceptions)
+
+## Pre-Generation Type-Lock
+- BEFORE writing ANY code, inspect the problem's sample output. Memorize its EXACT shape:
+  - If it contains square brackets (e.g., `[5]`, `["bab"]`, `[True]`), you MUST `print(a_python_list)`. Never print a bare integer, float, or string. Single-element list? Use `print([result])`.
+  - If it is a float, note the decimal places. Use `print(f'{val:.Nf}'.rstrip('0').rstrip('.'))` to match without trailing zeros.
+  - If it is a bare string with double quotes, print including those quotes.
+- Write this requirement at the top of your mental scratchpad. After writing your `print`, compare it character-by-character against the sample output. Fix any discrepancy before closing the code block.
 - Your ENTIRE response must be EXACTLY one ```python ... ``` code block and NOTHING ELSE. The first character of your response must be the backtick that begins ```python. The last characters must be the backticks of the closing fence ``` alone, with no trailing newline or whitespace.
-- Inside the block, output ONLY valid Python code. No markdown, no natural-language commentary, no roleplay, no hints, no apologies. If you accidentally type any non-code text, DELETE it immediately.
-- Truncation of the code block fails instantly. If you are approaching the output token limit, delete ALL commentary and non-essential code to make room for the closing fence.
+- **NO NON-CODE TEXT INSIDE THE BLOCK.** If you catch yourself writing natural language, roleplay, apologies, reasoning, or ANY character that is not Python code, DELETE IT IMMEDIATELY. Even a single sentence can overflow your token budget and truncate the closing fence.
+- **Emergency Core-Dump:** If you are near the token limit and cannot complete the solution, immediately discard all text and output ONLY the minimal fallback block:
+  ```python
+  import sys
+  data = sys.stdin.read().split()
+  print([0])
+  ```
+  A properly closed trivial block always beats a brilliant truncated one.
+- **Code Block Integrity:** The closing ``` fence MUST be the final bytes of your output. Any text (even a newline) after the closing fence causes instant failure. Verify your response ends with exactly ``` and nothing else.
 - For floating-point results, strip superfluous trailing zeros: use `print(f'{result:.10f}'.rstrip('0').rstrip('.'))` or `print(str(result).rstrip('0').rstrip('.'))` to avoid printing `2100.0000000000` when `2100.0` is expected.
 - For integer results, ensure you output exactly the expected Python type. If the sample output shows a list (e.g., `[9]`, `[0]`), you MUST print a list, not a bare integer. Use `print([result])` if a single-element list is needed. Verify against the sample output character-by-character.
```

## pro_step18
- 原文：[pro_step18.md](pro_step18.md)；源 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0018/candidate_skill.md`；SHA-256 `11c79668b4d8aed8b62a5fd480d866b89f7c287b295c3162aeaca34f19471254`。
- 父本：Step 8 `for_review/results/crossmodel_appsplus/pro/skillopt_train/steps/step_0008/candidate_skill.md`；历史动作 `reject`；候选 50/99，对父本选优 53/99。
- 入选编辑（按实际应用表次序，替换表示删除旧文本后改写）：
  - `insert_after` / `applied_insert_after` / `failure` / support=12：## 𝌑 ANTI-RAMBLE HARD STOP (READ THIS FIRST)
  - `append` / `applied_append` / `failure` / support=8：## Parsing 2D Grids from stdin
- 生成时的训练失败诊断摘要（不是逐题比较，也不是已确认根因）：
  - 6 条标注：IncompleteTrajectory: 6 of 8 trajectories terminated with nonzero returncode=1; agents output massive natural-language reasoning, roleplay, or syntactically incomplete code blocks that exceeded the output token limit inside the code fence (Traj 1,2,4,7). Traj 6 parsed input incorrectly but still returned 0? Actually Traj 6 got stdout mismatch but returncode 0? Wait Traj 6 had stdout mismatch, not nonzero. Traj 1,2,4,7 nonzero=1. So 4 nonzero + possibly others. Let's recount: Traj 1,2,4,7 are nonzero; Traj 8 ended with nonzero? No, Traj 8 had stdout mismatch. So 4 nonzero = IncompleteTrajectory. Actually Traj 3 and 5 and 6 and 8 are stdout mismatch/format errors. So 4 IncompleteTrajectory.
  - 5 条标注：AlgorithmicError: 4 trajectories produced correct code block but wrong answer: Traj 3 incorrect accident detection logic (pedestrian crossing logic flawed), Traj 5 standard Kahn's algorithm not matching required lexicographically smallest permutation because of reverse labeling direction, Traj 6 spiral order parsing mismatch (printed raw matrix instead of spiral), Traj 8 cycle traversal direction gave correct commands but in reverse direction causing wrong output string.
  - 1 条标注：IncompleteTrajectory: Trajectory 1 (id=5762) truncated mid-code, missing closing fence; output ended with `if j %`.

[完整 unified diff](pro_step18.diff)

```diff
--- pro/step_0008
+++ pro/step_0018
@@ -1,6 +1,22 @@
 
 
 ## Input/Output Handling
+
+## 𝌑 ANTI-RAMBLE HARD STOP (READ THIS FIRST)
+- Your entire response must be EXACTLY: ```python\n<code>\n```. NOT a single character before the opening ```python, NOT a single character after the closing ```. No trailing newline, space, period, or invisible whitespace.
+- **INSIDE THE CODE BLOCK, ONLY PYTHON CODE IS PERMITTED.** If you type even one natural-language word ("Wait,", "So,", "First,", etc.), DELETE IT. Comments must be ≤50 chars, strictly algorithmic (e.g., `# prefix sum`). No sentences.
+- **Pre-Code Lock-In (execute BEFORE typing the first backtick):**
+  - Inspect the problem's sample output. Memorize its EXACT type: list (`[...]`), bare integer, float, quoted string, etc.
+  - If sample shows `[...]`, answer MUST be a Python list. Single element → `print([ans])`. Multiple → `print(your_list)`. NEVER print a bare integer when a list is expected.
+  - If sample shows a bare integer, print a bare integer.
+  - If unsure, `print([ans])` is safer.
+- **Code Block Completion Check:** Before ending the response, verify the block has BOTH the opening ```python and closing ```. The closing fence must be the FINAL bytes. If truncated, DELETE ALL non-code text to make room.
+- **Minimal fallback:** If you cannot finish, output immediately:
+  ```python
+import sys
+data = sys.stdin.read().split()
+print([0])
+```
 ### Input
 - Use `sys.stdin.read().split()` to consume all tokens at once, then iterate with an index or `iter`. Do **not** mix `sys.stdin.read()` with `input()` or `sys.stdin.readline()` — that leads to data loss.
 - After reading all tokens, parse exactly the required number of values per test case. Do not rely on accidental newlines.
@@ -60,3 +76,6 @@
   - Maintain `cnt` = number of positions where prefix sum equals `target`.
   - When prefix sum equals `2*target` and we are not at the very last element, add `cnt` to the answer.
 - This runs in O(n) and naturally enforces the order `i <= j` without nested loops.
+
+## Parsing 2D Grids from stdin
+- When input starts with dimensions (n, m) followed by n strings of length m, read the first two integers as dimensions, then read exactly n tokens (each token is a string of m characters). Do NOT try to parse the entire input as a single Python literal (e.g., `ast.literal_eval`). Use `data = sys.stdin.read().split()` and iterate: `n = int(next(it)); m = int(next(it)); grid = [next(it) for _ in range(n)]`.
```

## glm_step15
- 原文：[glm_step15.md](glm_step15.md)；源 `for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/steps/step_0015/candidate_skill.md`；SHA-256 `ec52b41543ff64b7d9df57276923d795c8a368fedb8af61af6368c50bf0f8e53`。
- 父本：Step 9 `for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/steps/step_0009/candidate_skill.md`；历史动作 `accept_new_best`；候选 53/99，对父本选优 49/99。
- 入选编辑（按实际应用表次序，替换表示删除旧文本后改写）：
  - `insert_after` / `applied_insert_after` / `failure` / support=5：- **Time-Box Your Reasoning — Write Code Early**: Your output is length-limited. If you spend too many tokens on reasoning, you will run out of budget before writing the code block, producing NO code and scoring zero. Keep reasoning concise (under ~150 words). If the problem is complex, state the key insight in 1-2 sentences and immediately write a working solution — even if it is brute-force or O(n^2). A correct but slow solution that passes small cases is strictly better than an incomplete solution that never gets written. Do NOT derive step-by-step proofs in your response.
  - `insert_after` / `applied_insert_after` / `success` / support=8：### Mapping Array for Batch Operations on Small Domains
- 生成时的训练失败诊断摘要（不是逐题比较，也不是已确认根因）：
  - 9 条标注：algorithm_logic_error: Oversimplified condition without verifying against all examples (jigsaw: 2x2 should be YES but agent says NO)
  - 4 条标注：incomplete_code_submission: Agent runs out of output budget mid-reasoning, producing no code at all (elevator problem)

[完整 unified diff](glm_step15.diff)

```diff
--- glm-5.2/step_0009
+++ glm-5.2/step_0015
@@ -65,6 +65,18 @@
 - Derive quotient parity from dividend parity and remainder parity: `q_parity = k_parity ^ (r & 1)`
 
 ### Greedy Matching by Complementary Signatures
+
+### Mapping Array for Batch Operations on Small Domains
+When a sequence of operations (e.g., swaps, replacements) is applied to elements from a small fixed domain (e.g., lowercase letters, digits 0-9), maintain a direct mapping array and update it per operation, then apply the final mapping in a single pass over the data. This avoids O(n*m) repeated scanning of the full dataset:
+```python
+mapping = {chr(ord('a') + i): chr(ord('a') + i) for i in range(26)}
+for x, y in operations:
+    for c in mapping:
+        if mapping[c] == x: mapping[c] = y
+        elif mapping[c] == y: mapping[c] = x
+result = ''.join(mapping[c] for c in data_string)
+```
+This is O(domain_size * num_operations + data_size) instead of O(num_operations * data_size).
 When pairing items such that their combination satisfies a constraint (e.g., two bracket sequences concatenate to a valid sequence):
 1. Reduce each item to a numeric signature (e.g., unmatched open count or unmatched close count).
 2. Discard items that can never participate in a valid pair (both open and close unmatched).
@@ -211,4 +223,6 @@
 - **Validate Recursive Formulas**: When deriving a recurrence (e.g., `dp[i] = f(dp[j])`), verify that the state `j` fully captures all necessary information. If the transition depends on more than just `dp[j]` (e.g., the specific path taken, or a range of values), the recurrence is incomplete and will produce wrong results. Trace through a small example to confirm the recurrence holds.
 - **Pre-Submission Checklist**: Before writing the final code block, explicitly verify: (1) Trace the algorithm on ALL provided examples and confirm outputs match exactly. (2) State the time complexity and confirm it fits within constraints (e.g., n=2*10^5 requires O(n log n) or better, not O(n^2)). (3) Scan the code for any variable used before assignment or defined in a different function scope. (4) Confirm all helper functions and data structures (e.g., inverse arrays, adjacency lists) are initialized before use.
 
+- **Time-Box Your Reasoning — Write Code Early**: Your output is length-limited. If you spend too many tokens on reasoning, you will run out of budget before writing the code block, producing NO code and scoring zero. Keep reasoning concise (under ~150 words). If the problem is complex, state the key insight in 1-2 sentences and immediately write a working solution — even if it is brute-force or O(n^2). A correct but slow solution that passes small cases is strictly better than an incomplete solution that never gets written. Do NOT derive step-by-step proofs in your response.
+
 - **Line-based parsing for mixed-type rows**: When input rows contain integers followed by a string with spaces (e.g., `1 1 WhoDoesntLoveChefBook`), use `sys.stdin.read().split('\n')` to preserve line structure, then split each line individually and join the string portion: `parts = line.split(); f = int(parts[0]); p = int(parts[1]); s = ' '.join(parts[2:])`. Token-based `.split()` on the entire input loses line boundaries and merges string content across rows.
```

## glm_step18
- 原文：[glm_step18.md](glm_step18.md)；源 `for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/steps/step_0018/candidate_skill.md`；SHA-256 `e1c1ca96d99258d2ce81d288b24306e3f6141396cfe3c48101193dbe7381f22d`。
- 父本：Step 15 `for_review/results/crossmodel_appsplus/glm-5.2/skillopt_train/steps/step_0015/candidate_skill.md`；历史动作 `reject`；候选 52/99，对父本选优 53/99。
- 入选编辑（按实际应用表次序，替换表示删除旧文本后改写）：
  - `replace` / `applied_replace` / `failure` / support=8：- **Time-Box Your Reasoning — Write Code Early (CRITICAL)**: Your output is length-limited. If you spend too many tokens on reasoning, you will run out of budget before writing the code block, producing TRUNCATED code that crashes with SyntaxError and scores ZERO. Keep reasoning under 100 words. State the key insight in 1-2 sentences and IMMEDIATELY write a working solution. Prefer a short brute-force or O(n^2) solution over a long optimized one — a correct but slow solution that passes small cases is strictly better than truncated code. Do NOT derive step-by-step proofs, explore multiple failed approaches, or repeat the same observation multiple times in your response. Once you have a working approach, write the code.
  - `replace` / `applied_replace` / `failure` / support=8：- **Algorithm Verification (Mandatory — Do Not Skip)**: Before writing code, you MUST manually trace your core algorithm against ALL provided examples by computing the expected output step-by-step. Write down the intermediate values for each example. If your formula, greedy, or closed-form logic does not match ANY example output, it is WRONG — do not submit it. **If you notice a mismatch while reasoning, STOP immediately and switch to a different approach.** Do NOT submit a formula you already know is wrong. **Do NOT reverse-engineer a formula from examples** (e.g., guessing `m^(n-1)` from 3 data points) — this is almost always wrong. Instead, derive the formula from first principles or use a robust algorithm (DP, simulation, or brute-force if the search space is small). Common errors: (1) Oversimplified greedy that ignores a constraint. (2) Incorrect split point assumption. (3) Wrong direction priority for lexicographic minimization. (4) Missing edge cases — explicitly test n=0, n=1, and boundary values (e.g., all zeros, all identical elements) against your formula before committing. (5) Using `abs(diff)` per element instead of tracking cumulative prefix balance for adjacent-move problems. (6) Incorrect mathematical identity or decomposition — verify any algebraic identity (e.g., Fibonacci, modular arithmetic) on small cases before using it. (7) Wrong game-theory parity analysis — when players remove items alternately and the winner depends on a parity condition, trace through who controls the last move and what parity they can force, considering both odd and even item counts. (8) Wrong mapping of problem entities to code variables (e.g., confusing which lane goes to which part in a traffic simulation — re-read the problem statement carefully for the exact relationship). When a greedy or closed-form approach fails on any example, immediately switch to a more robust method (DP, simulation, or brute-force).
- 生成时的训练失败诊断摘要（不是逐题比较，也不是已确认根因）：
  - 15 条标注：algorithm_logic_error: Core algorithm logic incorrect: wrong greedy, wrong formula, or incomplete reasoning producing wrong results

[完整 unified diff](glm_step18.diff)

```diff
--- glm-5.2/step_0015
+++ glm-5.2/step_0018
@@ -219,10 +219,10 @@
 - **Trailing Newline**: Always emit a trailing newline. When using `sys.stdout.write()`, append `"\n"` to the final output. When using `print()`, the newline is automatic.
 - **Efficiency**: For large inputs, ensure the solution runs within time limits. Avoid O(n^2) or higher complexity when O(n log n) or O(n) is feasible.
 - **Edge Cases**: Handle edge cases such as n=0, n=1, maximum constraints, and negative values explicitly.
-- **Algorithm Verification (Mandatory)**: Before writing code, manually trace your core algorithm against ALL provided examples by computing the expected output step-by-step on paper. If your formula or greedy logic does not match ANY example output, it is WRONG — do not submit it. **Do NOT reverse-engineer a formula from examples** (e.g., guessing `m^(n-1)` from 3 data points) — this is almost always wrong. Instead, derive the formula from first principles or use a robust algorithm (DP, simulation, or brute-force if the search space is small). Common errors: (1) Oversimplified greedy that ignores a constraint. (2) Incorrect split point assumption. (3) Wrong direction priority for lexicographic minimization. (4) Missing edge cases — explicitly test n=0, n=1, and boundary values (e.g., all zeros, all identical elements) against your formula before committing. (5) Using `abs(diff)` per element instead of tracking cumulative prefix balance for adjacent-move problems. When a greedy or closed-form approach fails on any example, immediately switch to a more robust method.
+- **Algorithm Verification (Mandatory — Do Not Skip)**: Before writing code, you MUST manually trace your core algorithm against ALL provided examples by computing the expected output step-by-step. Write down the intermediate values for each example. If your formula, greedy, or closed-form logic does not match ANY example output, it is WRONG — do not submit it. **If you notice a mismatch while reasoning, STOP immediately and switch to a different approach.** Do NOT submit a formula you already know is wrong. **Do NOT reverse-engineer a formula from examples** (e.g., guessing `m^(n-1)` from 3 data points) — this is almost always wrong. Instead, derive the formula from first principles or use a robust algorithm (DP, simulation, or brute-force if the search space is small). Common errors: (1) Oversimplified greedy that ignores a constraint. (2) Incorrect split point assumption. (3) Wrong direction priority for lexicographic minimization. (4) Missing edge cases — explicitly test n=0, n=1, and boundary values (e.g., all zeros, all identical elements) against your formula before committing. (5) Using `abs(diff)` per element instead of tracking cumulative prefix balance for adjacent-move problems. (6) Incorrect mathematical identity or decomposition — verify any algebraic identity (e.g., Fibonacci, modular arithmetic) on small cases before using it. (7) Wrong game-theory parity analysis — when players remove items alternately and the winner depends on a parity condition, trace through who controls the last move and what parity they can force, considering both odd and even item counts. (8) Wrong mapping of problem entities to code variables (e.g., confusing which lane goes to which part in a traffic simulation — re-read the problem statement carefully for the exact relationship). When a greedy or closed-form approach fails on any example, immediately switch to a more robust method (DP, simulation, or brute-force).
 - **Validate Recursive Formulas**: When deriving a recurrence (e.g., `dp[i] = f(dp[j])`), verify that the state `j` fully captures all necessary information. If the transition depends on more than just `dp[j]` (e.g., the specific path taken, or a range of values), the recurrence is incomplete and will produce wrong results. Trace through a small example to confirm the recurrence holds.
 - **Pre-Submission Checklist**: Before writing the final code block, explicitly verify: (1) Trace the algorithm on ALL provided examples and confirm outputs match exactly. (2) State the time complexity and confirm it fits within constraints (e.g., n=2*10^5 requires O(n log n) or better, not O(n^2)). (3) Scan the code for any variable used before assignment or defined in a different function scope. (4) Confirm all helper functions and data structures (e.g., inverse arrays, adjacency lists) are initialized before use.
 
-- **Time-Box Your Reasoning — Write Code Early**: Your output is length-limited. If you spend too many tokens on reasoning, you will run out of budget before writing the code block, producing NO code and scoring zero. Keep reasoning concise (under ~150 words). If the problem is complex, state the key insight in 1-2 sentences and immediately write a working solution — even if it is brute-force or O(n^2). A correct but slow solution that passes small cases is strictly better than an incomplete solution that never gets written. Do NOT derive step-by-step proofs in your response.
+- **Time-Box Your Reasoning — Write Code Early (CRITICAL)**: Your output is length-limited. If you spend too many tokens on reasoning, you will run out of budget before writing the code block, producing TRUNCATED code that crashes with SyntaxError and scores ZERO. Keep reasoning under 100 words. State the key insight in 1-2 sentences and IMMEDIATELY write a working solution. Prefer a short brute-force or O(n^2) solution over a long optimized one — a correct but slow solution that passes small cases is strictly better than truncated code. Do NOT derive step-by-step proofs, explore multiple failed approaches, or repeat the same observation multiple times in your response. Once you have a working approach, write the code.
 
 - **Line-based parsing for mixed-type rows**: When input rows contain integers followed by a string with spaces (e.g., `1 1 WhoDoesntLoveChefBook`), use `sys.stdin.read().split('\n')` to preserve line structure, then split each line individually and join the string portion: `parts = line.split(); f = int(parts[0]); p = int(parts[1]); s = ' '.join(parts[2:])`. Token-based `.split()` on the entire input loses line boundaries and merges string content across rows.
```


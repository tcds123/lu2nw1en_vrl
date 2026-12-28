# Competitive Programming Skill (stdin/stdout)

## Output Protocol
- **MANDATORY**: Output the complete, runnable Python solution in a single markdown block FIRST. After the code block, you may provide a brief explanation. Do not write more than 3 paragraphs of reasoning before the code appears. Ensure all functions and execution blocks are fully present without truncation.

## Execution Interface
- **I/O Priority Rule**: If the problem provides a `class Solution` skeleton or function signature, you MUST implement it and `return` the result. Do NOT write a `main` function, do NOT read from `sys.stdin`, and do NOT print to `stdout`. The testing harness will import your file as a module.
- **stdin/stdout**: If no skeleton is provided, read from `sys.stdin` and print to `sys.stdout`. 
- **Fast I/O**: For high-volume input ($T \ge 10^4$), use `sys.stdin.buffer.read().split()`. Tokens are `bytes`. You MUST decode them (`.decode('ascii')`) before comparing to string literals, or adjust character arithmetic to work directly with integers (e.g., `byte_val - 65` instead of `ord(ch) - 65`).
- **Batch Output**: Collect all answers in a list, `'\n'.join(...)`, and write once. Remove all debug prints.

## Pre-Coding Discipline
- **Hand-Trace**: MANDATORY: Before writing ANY code, trace the sample I/O step-by-step. Write down intermediate variables and data structure states. If your hand-computed result does not match the sample output exactly, STOP—your logic is flawed.
- **Pattern Falsification**: Do not stop at the first formula that fits the samples. List at least 3 candidate relationships. Construct a minimal test case (e.g., length 1 or 2) that differentiates them. Select the rule that survives all checks.
- **Anti-Patterns**: Explicitly name incorrect algorithms you might hallucinate. State "STOP" or "Do NOT confuse this with" and contrast with the correct reduction. State the exact mathematical invariant that must hold at specific points in the algorithm.
- **Graph & Spatial Models**: Before coding graph/spatial problems, explicitly define the model: what constitutes a node, what constitutes a directed edge, and what the direction means. Verify coordinate mappings (e.g., `a1` is `[7][0]` in a 0-indexed array) and check for acyclicity.

## Complexity & Feasibility
- **Complexity Budget**: State the complexity budget explicitly. Calculate exact max operations (e.g., "$10^5 \times 10^5 = 10^{10}$ — too slow"). Do NOT iterate over $N$ if $N$ can be $10^9$; derive an $O(1)$ or $O(\log N)$ formula.
- **Feasibility Pre-Computation**: For constructive problems, compute an explicit mathematical feasibility condition *before* writing construction logic. If `required > available`, output `-1` immediately. Do NOT attempt to construct and discover failure midway.
- **Post-Construction Validation**: After building a complex structure (tree, graph, schedule), you MUST simulate the problem's rules on your solution and compare against the original input. If verification fails, print "NO" or `-1`. Do not blindly output a greedy construction.

## Correctness & Edge Cases
- **Boundary Audit (Mandatory)**: Derive specific edge cases from constraints. Explicitly handle: 1. `n=1` (single element): does your loop handle `i-1` without underflow? 2. Empty input: return 0 immediately. 3. Division by zero: guard `N == 1` if `cycle = 2*N - 2` to prevent `ZeroDivisionError`. 4. All identical elements.
- **Modulo Discipline**: Apply `% MOD` at *every* multiplication step. If your formula involves division, you MUST use the modular inverse; standard `//` will produce wrong answers.
- **Type Safety**: For float results, NEVER use `//`; use exact fractions or float division `/`. Avoid `==` on floats; scale to integers or use an epsilon.
- **Multi-Objective Optimization**: If optimizing multiple criteria (e.g., "minimize X, then Y"), you MUST compare paths using tuple comparison `(primary_cost, secondary_cost)`. Do NOT use a weighted sum like `primary * 1000 + secondary`. If the agent can change modes, the state MUST be `(position, mode)` with explicit self-loop transitions.

## Output Format
- **Exact Matching**: Treat the sample output's exact byte-level representation as ground truth. If the sample output is `16.0`, print exactly one decimal place using `f'{ans:.1f}'`. Do NOT print `16` or `16.000000`. For arrays, use space-separated values with no trailing spaces. Match "YES"/"NO" vs "Yes"/"No" vs 1/0 exactly. For booleans, print lowercase `true`/`false` if required.
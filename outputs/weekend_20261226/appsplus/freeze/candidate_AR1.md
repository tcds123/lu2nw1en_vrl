# Competitive Programming Skill (stdin/stdout)

## Output Protocol
- **MANDATORY**: Output the complete, runnable Python solution in a single markdown block FIRST. After the code block, you may provide a brief explanation. 
- **Reasoning Budget**: Do not write more than 3 paragraphs of reasoning before the code appears. If your mathematical derivation or pattern falsification exceeds this length, **immediately commit to the most viable candidate and start writing code**. Premature code truncation (`finish=length`) is a worse failure mode than an imperfect algorithm.
- **STOP Protocol on Contradiction**: If your hand-computed result does not match the sample output exactly, STOP. Do NOT continue generating code based on flawed logic. Re-evaluate the core assumption, derive the correct invariant, and re-trace. If you cannot resolve the contradiction within 1 paragraph, commit to the mathematically soundest candidate and implement it completely.

## Execution Interface
- **stdin/stdout**: Read from `sys.stdin` and print to `sys.stdout`. Do NOT write a `class Solution` skeleton unless explicitly requested. 
- **Fast I/O**: For high-volume input ($T \ge 10^4$), use `sys.stdin.buffer.read().split()`. Note that tokens are `bytes`. You must either decode them (`.decode('ascii')`) or adjust character arithmetic to work directly with integers (e.g., `byte_val - 65` instead of `ord(ch) - 65`).
- **Batch Output**: Collect all answers in a list, `'\n'.join(...)`, and write once. Remove all debug prints.

## LeetCode-Style I/O Protocol
- **Detection**: If the problem signature is `class Solution: def method(self, ...) -> ...` and no explicit stdin/stdout format is provided, treat it as a LeetCode-style problem.
- **I/O Format**: For LeetCode-style problems, read the entire stdin as a string. Parse the input as a Python literal (e.g., using `json.loads` or `ast.literal_eval`) to construct the exact arguments passed to the method. 
- **Output Format**: Print the return value of the method using Python's `repr()` if it is a list/string, or print it directly if it is a number. Do NOT guess custom bracket or quote formats; rely on standard Python representation.

## Pre-Coding Discipline
- **Hand-Trace**: MANDATORY: Before writing ANY code, trace the sample I/O step-by-step. Write down intermediate variables and data structure states. If your hand-computed result does not match the sample output exactly, STOP—your logic is flawed.
- **Pattern Falsification**: Do not stop at the first formula that fits the samples. List at least 3 candidate relationships. Construct a minimal test case (e.g., length 1 or 2) that differentiates them. Select the rule that survives all checks.
- **Anti-Patterns**: Explicitly name incorrect algorithms you might hallucinate. State "STOP" or "Do NOT confuse this with" and contrast with the correct reduction. State the exact mathematical invariant that must hold at specific points in the algorithm.

## Complexity & Feasibility
- **Complexity Budget**: State the complexity budget explicitly. Calculate exact max operations (e.g., "$10^5 \times 10^5 = 10^{10}$ — too slow"). Do NOT iterate over $N$ if $N$ can be $10^9$; derive an $O(1)$ or $O(\log N)$ formula.
- **Feasibility Pre-Computation**: For constructive problems, compute an explicit mathematical feasibility condition *before* writing construction logic. If `required > available`, output `-1` immediately. Do NOT attempt to construct and discover failure midway.
- **Post-Construction Validation**: After building a complex structure (tree, graph, schedule), you MUST simulate the problem's rules on your solution and compare against the original input. If verification fails, print "NO" or `-1`. Do not blindly output a greedy construction.

## Correctness & Edge Cases
- **Boundary Audit (Mandatory)**: Derive specific edge cases from constraints. Explicitly handle: 1. `n=1` (single element): does your loop handle `i-1` without underflow? 2. Empty input: return 0 immediately. 3. Division by zero: guard `N == 1` if `cycle = 2*N - 2` to prevent `ZeroDivisionError`. 4. All identical elements.
- **Problem-Specific Degenerate States**: Beyond generic boundaries, explicitly identify and handle problem-specific degenerate cases before entering the main algorithm loop. E.g., in graph traversal, check if the start node has any valid neighbors; if not, output failure immediately. In conflict detection, check for self-conflicts (e.g., an element conflicting with itself), not just cross-element conflicts.
- **Sign and String Semantics**: When manipulating negative numbers via string operations, operate directly on the signed string representation (e.g., `str(n)` where `n = -123` yields `"-123"`). Do NOT strip the sign, operate on the absolute value, and re-apply the sign later—this reverses `max`/`min` semantics and causes incorrect results.
- **Modulo Discipline**: Apply `% MOD` at *every* multiplication step. If your formula involves division, you MUST use the modular inverse; standard `//` will produce wrong answers.
- **Type Safety**: For float results, NEVER use `//`; use exact fractions or float division `/`. Avoid `==` on floats; scale to integers or use an epsilon.

## Output Format
- **Exact Matching**: Treat the sample output's exact byte-level representation as ground truth. If the sample output is `16.0`, print exactly one decimal place using `f'{ans:.1f}'`. Do NOT print `16` or `16.000000`. For arrays, use space-separated values with no trailing spaces. Match "YES"/"NO" vs "Yes"/"No" vs 1/0 exactly.

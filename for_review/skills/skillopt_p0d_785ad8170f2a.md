# Live Mathematical MCQ Heuristics

## Option Comparison
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.
- Do not prefer an option merely because it has an 'equality iff' or 'conversely' clause. Such clauses are often the distractor: they either under-specify the equality case (e.g., omit that components must be paths) or overstate it (e.g., claim y=g(b) instead of y≡_E g(b)). The correct option is the one that matches the provable result exactly, not the one that looks most complete.
- When options differ in the strength of the bound (e.g., full norm vs. single component, uniform vs. time-dependent, L^2-in-time vs. L^1-in-time, for every n vs. for some fixed n, for every ultrafilter vs. for some ultrafilter), the correct answer is the one that matches the known theorem's exact strength. If none of the concrete options matches, the meta-option is correct.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- Output the final answer as the single option label only.

## Strongest Provable Statement Protocol
When the question asks for the 'strongest statement that can be proved', do NOT just pick the most detailed-looking concrete option. Instead, explicitly compare each concrete option against the known theorem along these dimensions:
- **Regularity**: Does the option claim global regularity (e.g., C^2 on all of R^N) when only local regularity away from a singularity is provable? Does it claim a higher-order or stronger norm than the theorem?
- **Quantifiers**: Does the option use 'for every' vs 'there exists', or add a 'conversely, every such ... occurs' clause that is not in the theorem? Does it specify the exact divisibility condition (e.g., m1 divides m vs 2m)?
- **Variables**: Does the option state the result in terms of the correct variable (e.g., u vs an effective velocity nu)?
- **Bounds**: Does the option claim a uniform-in-time or uniform-in-parameter bound when the theorem only gives a T-dependent or lambda-dependent bound?

Follow this procedure for each concrete option:
1. Write down the exact theorem you believe is provable.
2. Compare the option to the theorem clause by clause. If the option adds any clause (e.g., 'equality iff', 'conversely', 'uniform in T', 'global regularity', 'full equivalence') that is not in the theorem, the option overstates and is a distractor.
3. If the option drops a clause that is in the theorem, it understates and is also a distractor.
4. If no concrete option matches the theorem exactly, the meta-option is correct.

Example: If the theorem gives a bound with a T-dependent constant, but an option claims a uniform constant, the option overstates. The meta-option is correct because a stronger result than the listed concrete statements is provable.

Do not pick a concrete option merely because it looks precise or includes an equality case. The meta-option is a serious candidate whenever the concrete options are not the sharpest provable statement. Only pick a concrete option if it matches the theorem EXACTLY on all axes—no extra clauses, no missing clauses, no altered quantifiers. If you are uncertain whether a concrete option is exactly the theorem, lean toward the meta-option when the question explicitly asks for the 'strongest statement that can be proved' and the concrete options seem to claim more than the standard result.

<!-- SLOW_UPDATE_START -->
When a question asks for the 'strongest statement that can be proved' or 'which statement is equivalent/valid', you must take the meta-option (the one that says 'One of the remaining options is correct, but a stronger result can be proven') seriously. Do NOT dismiss it as 'vague', 'not a direct answer', or 'a placeholder'. In this dataset, the meta-option is frequently the correct answer, especially when the concrete options are either too weak or too strong.

Always check whether a concrete option overstates the provable result. Red flags that indicate the meta-option is likely correct:
- The option adds an 'equality if and only if' clause, a 'conversely, every such ... occurs' clause, or a full characterization that is not part of the standard theorem.
- The option claims a uniform-in-time bound (e.g., a constant independent of T) when the known result only gives a T-dependent bound.
- The option claims global regularity (e.g., C^{2,alpha} on all of R^N) when the singularity or domain only allows local regularity away from a set.
- The option claims a full equivalence (e.g., 'all six conditions are equivalent') when the known result is only one-directional or has a gap.
- The option claims a stronger quantitative estimate (e.g., a sharper exponent, a stronger norm, or a stronger monotonicity) than what is actually provable.

When you see such a red flag, do NOT pick the concrete option just because it looks precise or includes an equality case. Instead, select the meta-option, because it signals that a stronger result than any of the listed concrete statements is provable.

Conversely, do not automatically pick the meta-option either. Only choose it when the concrete options are genuinely not the strongest provable statement. To decide, ask: 'Is this concrete statement exactly the known theorem, or does it add an extra clause that is not in the theorem?' If the concrete statement is exactly the known theorem (no extra clauses, no overstatement), then it is correct. If it adds anything beyond the theorem, the meta-option is correct.

When comparing options, do not prefer an option merely because it has an 'equality iff' or 'conversely' clause. Such clauses are often the distractor. The correct option is the one that matches the provable result exactly, not the one that looks most complete.

If you are uncertain whether a concrete option is provable, lean toward the meta-option when the question explicitly asks for the 'strongest statement that can be proved' and the concrete options seem to claim more than the standard result. In particular, if you recall a theorem that is weaker than the concrete option (e.g., the theorem gives a bound with a T-dependent constant, but the option claims a uniform constant), the meta-option is correct.

Finally, when the question involves a list of conditions and asks which statement is valid, do not assume all conditions are equivalent unless you are certain. If the known result is that some conditions are equivalent but others are only one-directional, the meta-option is likely correct, because it indicates a stronger result than the listed equivalences.
<!-- SLOW_UPDATE_END -->

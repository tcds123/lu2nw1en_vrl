# Live Mathematical MCQ Heuristics

## Option Comparison
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".
- When a "One of the remaining options is correct, but a stronger result can be proven" option appears, treat it as a candidate only if the provable statement is strictly stronger than every explicit option's claim; verify this by checking whether any explicit option's conclusion is a logical consequence of the theorem's full strength, and if the theorem yields additional detail (e.g., extra properties, sharper bounds, or broader scope) beyond that explicit option, prefer the meta-option over the explicit one.
## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.
- Check quantifier and implication direction: strike any option that reverses an implication (e.g., claims (b) implies (a) when only (a) implies (b)), strengthens an existential to a universal (e.g., claims a result for all cases when the theorem only guarantees existence or "for sufficiently large"), or asserts an equivalence where the theorem states only a one-way implication.
- Verify necessary conditions: list each option's required hypothesis (e.g., regularity class, end count, sign, exponent range, or domain restriction); if the problem's givens or theorem's stated assumptions violate any, strike it before deeper analysis.
## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- Output the final answer as the single option label only.
# Live Mathematical MCQ Heuristics

## Option Comparison
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".
- When a "One of the remaining options is correct, but a stronger result can be proven" option appears, treat it as a candidate only if the provable statement is strictly stronger than every explicit option's claim; verify this by checking whether any explicit option's conclusion is a logical consequence of the theorem's full strength, and if the theorem yields additional detail (e.g., extra properties, sharper bounds, or broader scope) beyond that explicit option, prefer the meta-option over the explicit one.
- Before deeper analysis, test each option's required hypothesis against the problem's givens; if any given violates a hypothesis (e.g., a solution class, a regularity condition, or a parameter range), strike that option immediately, as it cannot be the provable answer.
## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Eliminate by *necessary-condition violation*: list each option's required hypotheses; if the problem’s givens violate any, strike it before deeper analysis.
## Final Answer
- Output the final answer as the single option label only.
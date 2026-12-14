# Live Mathematical MCQ Heuristics

## Option Comparison
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".
- When a "One of the remaining options is correct, but a stronger result can be proven" option appears, treat it as a candidate only if the provable statement is strictly stronger than every explicit option's claim; verify this by checking whether any explicit option's conclusion is a logical consequence of the theorem's full strength, and if the theorem yields additional detail (e.g., extra properties, sharper bounds, or broader scope) beyond that explicit option, prefer the meta-option over the explicit one.
- Hunt the counterexample FIRST: for each explicit option, construct the minimal case (e.g., boundary values, extremal parameters, or edge cases like \(\alpha_\infty=-1\), \(q\) small, or \(N=1\)) where it fails or overclaims; only options surviving all such constructed cases remain viable. If an explicit option fails any minimal case (e.g., claims a regularity, bound, or implication not entailed by the theorem), and the meta-option is present, the meta-option becomes the correct choice—even if another explicit option appears plausible on initial reading.
## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.
- Check quantifier and implication direction: strike any option that reverses an implication (e.g., claims (b) implies (a) when only (a) implies (b)), strengthens an existential to a universal (e.g., claims a result for all cases when the theorem only guarantees existence or "for sufficiently large"), or asserts an equivalence where the theorem states only a one-way implication.
- Verify necessary conditions: list each option's required hypothesis (e.g., regularity class, end count, sign, exponent range, or domain restriction); if the problem's givens or theorem's stated assumptions violate any, strike it before deeper analysis.
- Match the theorem's exact quantitative form: when the theorem specifies a strict versus non-strict inequality, a specific coefficient (e.g., \(2\mathfrak c\) vs. \(\mathfrak c\)), a boundary term, or an exponent with an epsilon-correction (e.g., \(1-\kappa-\varepsilon\) vs. \(1-\kappa\)), choose the option that reproduces the theorem's stated inequality/exponent verbatim, and treat any option that replaces it with a weaker bound or a stronger claim as suspect.
## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Eliminate by *necessary-condition violation*: list each option's required hypotheses; if the problem’s givens violate any, strike it before deeper analysis.
## Final Answer
- Output the final answer as the single option label only.
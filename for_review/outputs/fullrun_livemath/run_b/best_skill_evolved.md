# Live Mathematical MCQ Heuristics

## Option Comparison
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".
- When "One of the remaining options is correct, but a stronger result can be proven" (or a variant) appears, treat it as a candidate equal to the others; verify it only by finding a concrete contradiction or an unproven stronger claim in the explicit options. If the explicit options are plausible but the theorem’s full scope (e.g., all cases, all constants, all regularity levels) is not covered by any of them, the "remaining" option is correct.
- Rank options by *provability strength* BEFORE comparing details: first identify which claims are actually provable from the given theorem and its standard consequences, then select the provable claim with the broadest scope (fewest hidden assumptions, widest quantification, strongest regularity/convergence). If the explicit options all fall short of the theorem’s full strength—e.g., they restrict to a proper subset of parameters, weaken a quantifier, or require extra unstated conditions—the "remaining" option is correct, even when an explicit option appears locally plausible.
## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- Output the final answer as the single option label only.
# Live Mathematical MCQ Heuristics

## Option Comparison
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- Output the final answer as the single option label only.
## Meta-Option Literal-Text Matching
- **First, parse the meta-option literally.** When a choice says "a stronger result can be proven," it is not a vague hedge—it asserts that *some other listed option is strictly weaker than the true theorem*. Before rejecting it, test whether the theorem statement itself (or its immediate corollary) is *stronger* than every non-meta option.
- **Compare the theorem’s exact form to each option’s form.** If the theorem gives an explicit exponent (e.g., \(3/5-3/1555\)) or an explicit structural equality (e.g., \(\widetilde{\Omega}_N = \widetilde{\Omega}_N \cap (\widetilde{E}(N)\oplus\widetilde{S}^{\mathrm{old}}(N))\)), then any option that weakens it—by replacing the exponent with a vaguer \(\delta>0\), by changing equality to inclusion, or by dropping a conjunct—is *not* the strongest. The meta-option is correct when the theorem is strictly stronger than all non-meta choices.
- **Do not infer "strongest" from generality alone.** A statement like "there exists \(\delta>0\)" is *weaker* than a specific explicit \(\delta\) if the theorem provides one. Similarly, an inclusion \(A\subseteq B\) is weaker than the equality \(A=A\cap B\) when the theorem states the equality. The meta-option is the correct answer precisely when the theorem’s content exceeds every explicit option.
- **Check for hidden strengthening in the theorem’s hypotheses.** If the theorem holds under a stronger assumption (e.g., "consistently from a measurable cardinal" plus "WUA holds") and an option omits that assumption or weakens the conclusion, the meta-option is correct—the theorem proves more than any listed option states.
- **When the theorem is an equality or a specific bound, and no option matches it exactly, select the meta-option.** Do not settle for an option that is merely a consequence of the theorem; the meta-option is the only choice that captures the theorem’s full strength.
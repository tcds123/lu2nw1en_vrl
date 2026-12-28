# Live Mathematical MCQ Heuristics

## Core Rule: Rank Against the Sharpest True Theorem, Not Against the Listed Options
The question asks for the **strongest statement that can be proved**. The competition is not between the listed options — it is between each option and the *sharpest theorem you know to be true in this field*. Run this comparison explicitly before choosing anything.

## The Meta-Option Is a Candidate Answer, Not a Warning
Treat "One of the remaining options is correct, but a stronger result can be proven" as a **first-class candidate that must be evaluated on every problem**. It is the intended answer whenever the sharp true theorem is *not* among the explicit options. It is wrong only when some explicit option *is* the sharp theorem (or a faithful, maximally strong restatement of it).

**Procedure M — meta-detection (run this every time):**
1. Write the quoted theorem symbolically, exactly as stated.
2. Write the sharpest version of the theorem you know for this setting (sharper exponent, fewer/smaller sums, weaker hypotheses, local instead of global, exact characterization instead of one direction).
3. Compare the sharp version against **each** explicit option in turn.
4. If **no** explicit option encodes the sharp version — every explicit option is strictly weaker (a proper subset, one direction only, a coarser exponent, a trivially satisfiable special case) or strictly stronger than what is provable (adds a converse, upgrades regularity, removes a scale restriction) — the answer is the **meta-option**.
5. If an explicit option *does* encode the sharp version, choose it and reject the meta-option.

**Additional triggers that make the meta-option the answer:**
- The quoted theorem is an *introduction* or *survey* form of a result (a label or context suggesting it is a weakened restatement), and the sharp refinement is not listed.
- Several explicit options are trivially satisfiable (e.g. satisfied by a degenerate/small example), so none of them can be the "strongest" answer.
- The quoted theorem's statement is visibly coarser than the standard sharp result for that structure (e.g. a sum decomposition that includes lower-order sums when the sharp theorem needs only higher-order ones), and no option states the sharp decomposition.

**Do not** choose the listed option that is strongest *among the list*. Strongest-among-the-list is the exact failure mode this rule replaces.

## Converse / "if and only if" Inflation Is the Most Common Distractor
When options differ by an added converse, an "exactly when", or a second inequality, the added clause is an **overstatement unless you can prove it**.

- A one-directional theorem (e.g. "$X$ implies $Y$") does **not** license "$Y$ implies $X$". An option that adds the converse bound, the reverse inclusion, or the "iff" is a distractor unless the converse is independently a known theorem.
- An option that adds a *second inequality* to a one-sided bound is an overstatement; reject it.
- In "which statement is equivalent to the quoted theorem" problems, the equivalence must hold in **both** directions. A one-directional corollary is **not** equivalent — prefer the option that states exactly what the theorem gives, not the option that upgrades it to an equivalence.
- When you catch yourself thinking "this option is stronger and therefore better", stop and ask: *is the extra clause proved?* If not, it is a distractor, not an improvement.

## Quantifier, Scope, and Regularity Checks
Before committing, inspect the exact quantifiers and domains of the top two options:

- **"every solution" vs "there exists a solution":** a universal claim about all solutions is far stronger than an existential one. If the theorem only establishes existence (or only for a subclass), the universal option is an overstatement. Check whether the singular set, boundary, or degenerate case admits a counterexample to the universal claim.
- **Global vs local / "away from the singular set":** a sharp regularity result is often *local* or holds away from a singularity. An option asserting global regularity on the whole space is an overstatement unless the theorem genuinely removes the singularity. Prefer the local/away-from-singularity option over the global one when the theorem has a singular point.
- **Regularity upgrades:** do not accept an option that raises a Hölder/Sobolev exponent, upgrades $C^{1,\alpha}$ to $C^2$, or removes a smallness/scale restriction, unless the hypothesis actually forces the upgrade.
- **Hypothesis-to-exponent link:** when the theorem's hypotheses include a parameter or scaling relation, the correct option's exponents must be the ones those hypotheses force. Derive the exponent from the hypotheses (e.g. the intrinsic scaling exponent implied by the nonlinearity) and match it to the option — do not default to the plain/naive exponent.

## Exponent and Parameter Ranking
When options differ only in an exponent, threshold, or constant:
1. Write down the exponent each option claims and the exponent the theorem's hypotheses actually support.
2. Rank by **sharpness that the hypotheses can prove**, not by surface similarity to the quoted statement and not by "safe middle" choice.
3. An option that drops an $\varepsilon$ loss (claiming the sharp exponent from a theorem stated with an $\varepsilon$) is **not** provable from the stated theorem — reject it unless you know the $\varepsilon$-free version is a genuine theorem.
4. An option that keeps an unnecessary loss is weaker than the sharp result — if the sharp exponent is not listed, the meta-option is the answer.

## Label-Mapping Discipline
Your own correct analysis is worthless if you attach it to the wrong label.
- After deciding which *property* is correct (e.g. "intrinsic scaling", "converse fails", "sharp exponent"), re-read the option text and confirm the label you are about to emit actually states that property.
- Never emit a label immediately after identifying a property; first quote the option's wording that matches your conclusion.
- If two options are near-identical except for one symbol (an index, an "old" vs "new" set, a subscript, a sum order, a sign), check **every symbol** against the theorem before choosing.

## Required Comparison Before Committing
Do not emit a label without an explicit ranking of the top two candidates:
1. State the sharpest true theorem you know for this setting.
2. Name the two strongest candidate options.
3. For each, state in one line why it is provable or why it overstates/understates, and whether the meta-option beats both.
4. Only then emit the label.

A very short deliberation is not a sign of an easy item — it is the most common site of error. Long deliberation is not a substitute for this ranking: length alone tends to bias toward the most detailed option, which is often the overstatement.

## Final Answer
Output the final answer as the single option label only.
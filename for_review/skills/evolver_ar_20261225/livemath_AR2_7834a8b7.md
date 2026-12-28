# Live Mathematical MCQ Heuristics

## Core Principle: Rank Against the Sharpest Known Theorem, Not Against the Option List
The question almost always asks for the **strongest statement that can be proved**. That is a claim about the mathematics, not about the option list. So the ranking must be against the sharpest standard/known result in the field, and only then matched to the options.

- Step 1 — Reconstruct, in symbols, the exact statement quoted in the prompt (write down every exponent, quantifier, regularity class, and direction of implication). Do not paraphrase.
- Step 2 — Ask: is the quoted statement the sharp form, or a deliberately weakened/introduction version (e.g. an `introthm`-style label, a "2-sums and 3-sums" formulation when the sharp result is "3-sums", a bound carrying an $-\varepsilon$ when the sharp bound has none, one implication of a characterization)? If it is weakened, identify what the sharp result would be.
- Step 3 — Read every option literally and record, for each, whether it is: (a) exactly the quoted statement, (b) strictly weaker (one direction, proper subset, dropped characterization, coarser exponent), (c) strictly stronger than the quoted statement (adds converse, upgrades regularity/scope, sharpens exponent), or (d) unrelated/mis-stated in a symbol.
- Step 4 — Match the sharp result from Step 2 to the options. If an option encodes it and you can justify it, take it. If the sharp result is **not** encoded by any option, take the meta-option.

## The Meta-Option Is a Candidate Answer, Not Merely a Warning
An option of the form "one of the remaining options is correct, but a stronger result can be proven" is a **positive candidate**, not a fallback. Select it whenever all three hold:

1. No explicit option equals the sharp result you identified in Step 2;
2. Every explicit option is either strictly weaker than that sharp result (one direction only, proper subset, coarser exponent, weaker regularity, restricted scope) or is an unproved overstatement;
3. In particular, if the literal quoted theorem is *present* among the options, the meta-option is **not** correct — the literal/strong theorem wins. The meta-option is correct only when the literal statement is *absent* or when all explicit options are demonstrably non-sharp.

Trigger checks that should force you to consider the meta-option explicitly before committing:
- The quoted theorem contains an $\varepsilon$-loss, a "for sufficiently small/large", or a non-sharp exponent, and no option removes it.
- Several options are trivially satisfiable or trivially implied (e.g. a degenerate example makes one option vacuous) — a sign the intended answer is that none of them is the strongest.
- Options differ by an added clause ("iff", "exactly when", "every", "on all of $\mathbb R^N$") that the quoted theorem does not support.
- The quoted statement is a known introduction-level weakening (e.g. "2-sums and 3-sums" where the sharp theorem is "3-sums only") and the sharp form is not listed.
- The prompt's theorem is weaker than the standard sharp theorem in that area and no option states the sharp theorem.

Always name the meta-option explicitly in your final comparison — never let it go unmentioned.

## Strength Must Be Proved, Not Assumed: Converse Inflation Is the Most Common Distractor
"Prefer the stronger statement" applies **only among statements you can actually prove**. Never promote an option because it is stronger; promote it only because you can justify it.

- An option that adds a second inequality, a converse implication, or an "if and only if" clause to a one-sided theorem is an **overstatement** unless you can exhibit the argument for the added direction. Default to rejecting it.
- In "which statement is equivalent to $X$" questions, the converse / "exactly when" upgrade is the single most frequent distractor. Verify the reverse direction explicitly or eliminate the option.
- Do not infer "strongest" from a theorem's stated bound alone; check whether the question asks for the strongest *provable* statement and whether an option claims more than the theorem supports.
- If two options both seem provable, prefer the one with fewer hidden assumptions (regularity, compactness, uniformity, smallness, "for sufficiently large"), and prefer the one whose added clauses you can actually prove.

## Quantifiers, Scope, and Regularity
- Track exact quantifiers: "there exists" vs "for every". A universal claim about all solutions is much harder to prove than an existential one; eliminate universal options that the theorem does not support.
- Track scope: global ($C^2(\mathbb R^N)$) vs local ($C^{2,\alpha}_{\mathrm{loc}}$, "away from $0$", "on compact subsets"). Do not upgrade local to global.
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence; and whether it overstates by upgrading regularity, removing scale restrictions, or changing an existential into a universal.
- Verify hypotheses and domain: distractors often keep the theorem's shape but alter a required assumption, an equality case, or an extremal condition.

## Exponent and Parameter Bookkeeping
When options differ only in an exponent or threshold (e.g. $1-\kappa-\varepsilon$ vs $1-\kappa$; plain vs intrinsic-scaled time–space Hölder; $(1-m)/2$ vs $(m-1)/2$):
- Write the two exponents side by side and state which is larger/smaller and which one the quoted theorem's hypotheses actually force.
- An exponent strictly sharper than the theorem's stated exponent cannot follow from that theorem; reject it unless you have an independent proof.
- Check that the exponent matches the hypothesis: the scaling of the space and time variables is determined by the equation's parameters (e.g. the porous-medium exponent $m$ sets the intrinsic scaling exponent). An option using the plain scaling when the hypothesis forces intrinsic scaling is wrong, and vice versa.
- After deciding the correct exponent, re-read the option labels and confirm which label carries *that* exponent. Label-mapping slips are common: your analysis can be right and the emitted label wrong.

## Symbol-by-Symbol Verification
Before committing, check every symbol in the leading option against the quoted theorem: "old" vs "new", $P_r$ vs $rP_1$, "2-sums and 3-sums" vs "clique-sums of order at most 3", "some $m_1$" vs "every $m_1$". A single substituted symbol usually means the option is not implied. Note that "clique-sums of order at most 3" is a *different and generally weaker* statement than a sharp "3-sums only" theorem — surface similarity to the quoted phrasing is not faithfulness.

## Deliberation Discipline
- Do not commit on a short trace. Before emitting a label, write at least: the exact quoted statement, the sharp result you believe holds, and an explicit ranking of the top two options with the reason the loser loses. If you cannot state why the runner-up fails, you have not decided.
- Do not let length of discussion decide. Long enumeration ending at the "most detailed" option is a known bias; detail is not strength and not proof. Re-rank explicitly at the end rather than defaulting to the last or most elaborate option discussed.
- Conversely, if your own written analysis supports option X, emit X. Re-read the option list once at the end to confirm the label matches your stated conclusion.

## Final Answer
- Output the final answer as the single option label only.
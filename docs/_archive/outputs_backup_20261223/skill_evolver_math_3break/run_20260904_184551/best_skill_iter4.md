# Live Mathematical MCQ Heuristics

## Option Comparison
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- If an option claims "One of the remaining options is correct, but a stronger result can be proven," carefully check whether any other option is fully correct under the given conditions. **Apply the test from the "Hypotheses & Option Evaluation" section:** this option is correct if and only if no other option is a valid theorem.

## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.
- **Specifically, when a theorem is stated as "the following hold" or "the following are equivalent," check if the answer choices include a statement that some options are correct but a stronger result can be proven; this often indicates the theorem itself is a strict subset of the strongest provable fact.**
## Final Answer
- Output the final answer as the single option label only.
## Hypotheses & Option Evaluation
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.
- **Specifically, when a theorem is stated as "the following hold" or "the following are equivalent," check if the answer choices include a statement that some options are correct but a stronger result can be proven; this often indicates the theorem itself is a strict subset of the strongest provable fact.**
- For existence/uniqueness statements, verify whether the theorem guarantees both existence and uniqueness, or only one of them; for universal claims, verify whether the statement holds for all cases or only under additional conditions.

## Existence vs Uniqueness Distinction
- **Identify the quantifier structure** in each option: look for phrases like "there exists," "for every," "unique," "necessarily," "for all," or "for any." Map whether the statement asserts existence of an object/constant/sequence, uniqueness of a property, or a universal claim about all cases.
- **For existence claims** (e.g., "there exists a constant θ such that..."): verify if the theorem only guarantees existence without specifying it is the only possible one. Distinguish between "there exists at least one" and "this specific one is the only one." If the theorem proves existence but the option implies a stronger existence (e.g., existence for all parameters vs. some), flag it.
- **For uniqueness claims** (e.g., "necessarily," "must hold"): check if the theorem actually proves that a condition always occurs, not just that it can occur. If the theorem only gives a sufficient condition for an event, an option stating that event must happen (uniqueness of outcome) is likely incorrect unless the theorem proves necessity.
- **Apply to limit statements**: when options differ between "limsup > 0" (existence of a sequence with a property) and "liminf > 0" (all sequences eventually satisfy), the theorem's conclusion (like limsup) only ensures existence of some subsequence, not a universal lower bound. Choose the option matching the theorem's quantifier strength.
- **In PDE blow-up criteria**: if the theorem states that blow-up implies some integral diverges, options stating a weaker integral must diverge (universal claim) may be too strong; the theorem might only guarantee existence of some diverging quantity, not all related ones. Match the necessity level exactly.
- **Final check**: if the theorem's conclusion is existential (∃), reject options that are universal (∀) unless the theorem also proves the universal. If the theorem's conclusion is universal, reject weaker existential options unless they are the strongest provable.

## Existence, Uniqueness, and Quantifier Analysis
- **Identify the quantifier structure** in each option: look for phrases like "there exists," "for every," "unique," "necessarily," "for all," or "for any." Map whether the statement asserts existence of an object/constant/sequence, uniqueness of a property, or a universal claim about all cases.
- **For existence claims** (e.g., "there exists a constant θ such that..."): verify if the theorem only guarantees existence without specifying it is the only possible one. Distinguish between "there exists at least one" and "this specific one is the only one." If the theorem proves existence but the option implies a stronger existence (e.g., existence for all parameters vs. some), flag it.
- **For uniqueness claims** (e.g., "necessarily," "must hold"): check if the theorem actually proves that a condition always occurs, not just that it can occur. If the theorem only gives a sufficient condition for an event, an option stating that event must happen (uniqueness of outcome) is likely incorrect unless the theorem proves necessity.
- **Apply to limit statements**: when options differ between "limsup > 0" (existence of a sequence with a property) and "liminf > 0" (all sequences eventually satisfy), the theorem's conclusion (like limsup) only ensures existence of some subsequence, not a universal lower bound. Choose the option matching the theorem's quantifier strength.
- **In PDE blow-up criteria**: if the theorem states that blow-up implies some integral diverges, options stating a weaker integral must diverge (universal claim) may be too strong; the theorem might only guarantee existence of some diverging quantity, not all related ones. Match the necessity level exactly.
- **Final check**: if the theorem's conclusion is existential (∃), reject options that are universal (∀) unless the theorem also proves the universal. If the theorem's conclusion is universal, reject weaker existential options unless they are the strongest provable.
- **Specifically, when a theorem is stated as "the following hold" or "the following are equivalent," check if the answer choices include a statement that some options are correct but a stronger result can be proven; this often indicates the theorem itself is a strict subset of the strongest provable fact.** (Bridge to Option Comparison)


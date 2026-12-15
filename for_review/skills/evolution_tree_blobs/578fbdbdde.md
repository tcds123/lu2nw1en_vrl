# Live Mathematical MCQ Heuristics

## Option Comparison
- Compare all options before committing. The correct choice is often the strongest statement justified by the question, while nearby distractors are weaker, overstrong, or miss an equality case.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".
- When a "One of the remaining options is correct, but a stronger result can be proven" option appears, treat it as a candidate only if the provable statement is strictly stronger than every explicit option's claim; verify this by checking whether any explicit option's conclusion is a logical consequence of the theorem's full strength, and if the theorem yields additional detail (e.g., extra properties, sharper bounds, or broader scope) beyond that explicit option, prefer the meta-option over the explicit one.
## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Eliminate by *necessary-condition violation*: list each option's required hypotheses; if the problem’s givens violate any, strike it before deeper analysis.
## Final Answer
- Output the final answer as the single option label only.
## Meta-Option Strength Audit
- **Flag any choice containing “strongest,” “conversely,” “if and only if,” “complete list,” or “exactly”** as a meta-option; treat it as a claim about the theorem’s maximal scope, not just a single instance.
- **Test the meta-option against the theorem’s exact quantifier structure**: if the theorem states existence (“there exist”) without a uniqueness or converse clause, then any choice adding “conversely” or “exactly” is overclaiming unless the theorem explicitly proves both directions.
- **Check the theorem’s boundary conditions and stated assumptions**: if the theorem lists conditions (e.g., “for \(n\ge 4\)” or “\(m_1\ne 1\)”) without a “furthermore” or “also” clause extending them, a meta-option that omits or generalizes those conditions is suspect.
- **Prefer the choice that mirrors the theorem’s own conclusion verbatim** (same inequalities, same sets, same qualifiers) over one that adds a stronger or converse claim, unless the theorem explicitly contains that stronger claim.
- **When two choices differ only by an extra term or converse**, the correct one is the one whose inequality direction and included terms exactly match the theorem’s displayed formula; the extra term in the wrong choice is often a distractor from a related but different result.
- **If the theorem ends with “Further, …” or “Also, …”**, that trailing clause is part of the strongest statement; a meta-option omitting it is weaker, but one adding a new clause not in the theorem is invalid.
- **Default rule**: if the question asks for the “strongest statement that can be proved,” and one choice is a verbatim restatement of the theorem’s conclusion while another adds a converse or universal quantifier, choose the verbatim restatement unless the theorem itself contains that converse or universal claim.

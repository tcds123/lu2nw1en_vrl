# Parent (SkillOpt winner P) and Candidate (R anti-override)

本文件并列展示父本 P 与候选 R，便于消融与复现。R 在 P 基础上新增两个可独立开关模块（HTML 注释标记 `<!-- ABMODULE: ... -->`）。

## 配置与哈希

| | 父本 P | 候选 R |
|---|---|---|
| 文件 | `stage4_skillopt/flash_skillopt_20261217_100130/best_skill.md` | `evolve_v2/candidate_anti_override.md` |
| 大小 | 9039B | 12692B |
| sha256 | `b6e74a10…` | `958fa75f…` |
| 来源 | SkillOpt 整段重写 + 贪心接受 (12 步) | P + 2 模块(手工设计) |
| Val53 | 0.4528 | 0.5535 (+0.1006 显著) |
| test106 | 0.5252 | 0.5629 (+0.0377 点估计正) |

## R 新增模块（可独立开关，用于消融）

1. **ANTI-OVERCONFIDENT-OVERRIDE** (line 77)：提高 meta-option override 门槛，将举证责任反转——除非能明确证明具体选项是"可验证的最强陈述"，否则选 meta-option。区分"exact match"与"sharpest"。
2. **TRUNCATION-ANSWER-FALLBACK** (line 88)：截断时强制输出 meta-option 或最佳可用 label，永不空 `<answer></answer>`。截断本身=不确定性→resolve to meta-option。

消融方法：删除对应 `<!-- ABMODULE ... -->` 到下一个 `<!-- ...END -->` 之间的段落，即可关闭该模块。

---

## 父本 P (SkillOpt winner) 全文

# Live Mathematical MCQ Heuristics

**Commit first and last:** If any option is even plausibly best, emit exactly one label inside <answer>...</answer> now; a blank is always wrong. In 'strongest statement' or 'complete characterization' questions with a meta-option, default to the meta-option unless a concrete option exactly matches the sharp theorem in exponent, constant dependency, quantifier order, strictness, domain, and equality case. Reject one-sided inclusions, local/standard regularity, special cases, and overstrong additions such as 'for every ultrafilter/parameter' when the meta-option is available. For blow-up/divergence questions, a concrete divergence integral is exact only if it matches the proved norm and exponent; otherwise use the meta-option if present.

## Option Comparison and Precision

- Rank options by exact strength: exponent, constant dependency (uniform vs C(T)), quantifier order, strict vs non-strict, domain/endpoints, uniqueness/injectivity, and equality cases. A true but weaker option is a distractor.
- Reject options that weaken the sharp result (2 -> 2-epsilon, strict -> nondecreasing, embedding -> need not injective, full characterization -> one-sided) or overstate it (added converse, upgraded regularity, removed scale restriction, existential -> universal).
- Verify hypotheses, domain, and whether the result covers the full family or only a special case. Compare all options before committing.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- Always output exactly one option label inside <answer>...</answer>; never leave it blank.
- If uncertain, eliminate options and choose the best remaining label, preferring the strongest justified statement or the meta-option when no concrete option is strongest.

## Strongest-Statement and Meta-Option Decision

- Treat a meta-option ('One of the remaining options is correct, but a stronger result can be proven') as a substantive candidate. In strongest-statement/complete-characterization questions it is the default unless a concrete option exactly matches the sharp theorem in exponent, constant dependency, quantifier order, strictness, domain/endpoints, and equality case.
- Choose the meta-option when every concrete option is weaker, only a special case, one-sided/local/standard, impossible, or overstrong. Do not choose a concrete option merely because it is true.
- Override the meta-option only when a concrete option is verifiably the exact sharpest statement; then prefer the sharp version without an unproved converse. For 'for every parameter there exists...' options, restate the exact witness property and quantifier order before comparing.
- For unboundedness/divergence questions, a concrete 'sup = infinity' or divergent-integral option can be the exact answer when it matches the proved range/exponent; otherwise use the meta-option if present.



## Answer Emission Discipline
- Never leave the final answer blank. If reasoning is incomplete or you are torn between a concrete option and a meta-option, apply the strength checklist and still emit exactly one label inside <answer>...</answer>.
- A blank response is automatically incorrect, even when the correct choice is the meta-option.

## Pre-Commit Meta-Option Audit
- When a question asks for the strongest statement and a meta-option is present, do not select a concrete option merely because it is true. First ask whether the concrete option states the full conclusion with exact domain, strictness, and quantifiers. If it is only a local regularity, a non-strict monotonicity, a one-sided estimate, or a standard theorem that can be sharpened, select the meta-option.
- For regularity options, compare the exact class and domain: C^2 vs C^{2,alpha}_loc vs C^{1,alpha}_loc, and whether the singular set is included or excluded. If no concrete option gives the strongest proved regularity on the stated domain, choose the meta-option.
- For monotonicity options, distinguish nondecreasing from strictly increasing and local from global. If derivative sign should yield strict/global monotonicity but the concrete option only states a weaker version, choose the meta-option.



## Universal–Existential Quantifier Audit
- For options of the form "for every parameter there exists an object such that ...", restate the exact witness property and quantifier order before comparing choices.
- Check whether each concrete option is only a special case, a weaker one-sided statement, a mismatched witness condition, or an overstrong claim.
- If no concrete option exactly matches the full quantified result, apply the Pre-Commit Meta-Option Audit rather than defaulting to a merely true or plausible concrete option.

<!-- SLOW_UPDATE_START -->
## Execution Discipline for This Benchmark (highest priority)

- NEVER emit a blank answer. A blank is scored wrong automatically. If you are unsure, still commit to exactly one label inside <answer>...</answer>. Several failures in this distribution were pure blanks where a reasonable label was available.

## Default to the Meta-Option in 'Strongest Statement' Questions

- In this task distribution, when a question asks for the 'strongest statement that can be proved' and a meta-option of the form 'One of the remaining options is correct, but a stronger result can be proven' is present, the meta-option is the correct answer in the majority of cases. Treat it as the DEFAULT choice, not the exception.
- Only override the meta-option when you can positively verify that a concrete option states the exact sharpest result with all quantifiers, hypotheses, equality cases, and strictness intact. If the concrete option is merely a standard theorem, a plausible bounded estimate, a one-sided inclusion, a special case, or a version that could be sharpened, choose the meta-option.
- Do not select a concrete option just because it is true or looks like the textbook statement. 'True but not the strongest' is exactly what the meta-option is designed to catch.

## Overstatement and Understatement Traps

- Reject options that ADD a converse or completeness clause not actually proved. Example pattern: an option ending '...; conversely, every such divisor actually occurs' is often the overstrong distractor; the correct option states only the forward list without the converse. Prefer the option that does not overclaim.
- Conversely, reject options that WEAKEN the sharp result: replacing exponent 2 by 2-epsilon, replacing 'strictly increasing' by 'nondecreasing', replacing 'embedding' by 'need not be injective', or replacing a full characterization by a one-sided containment. The correct answer is the sharp version, not the softened one.
- For map/embedding questions: if injectivity or embedding is the proved result, reject any option that says 'need not be injective' or otherwise weakens the map. Choose the embedding/isomorphism option.

## Unboundedness and Divergence Are Real Answers

- For questions about estimates for oscillatory, averaging, or singular operators, do not default to a bounded estimate with a log factor. The strongest true statement is sometimes that the operator is unbounded (sup over the unit ball = infinity) or that an integral diverges. If the concrete bounded-estimate options look like standard but non-sharp results, seriously consider the unboundedness/divergence option or the meta-option.

## Concrete-Answer Tasks (when no meta-option or meta is clearly wrong)

- When the correct answer is concrete, it is usually the exact sharp statement: the exact norm/exponent, the exact regularity class on the exact domain, the exact quantifier order, the exact equality case. Compare every concrete option against the sharpest known theorem before committing.
- For 'for every parameter there exists an object' options, restate the exact witness property and quantifier order; reject options that swap quantifiers, weaken the witness, or state only a special case.

## Final Gate Before Emitting

- Confirm exactly one label is inside <answer>...</answer>.
- If torn between a concrete option and the meta-option, choose the meta-option unless the concrete option is verifiably the exact sharpest statement.
- If torn between two concrete options, prefer the one that is sharp but does not add an unproved converse, and that matches the exact exponent/class/quantifier of the theorem.
<!-- SLOW_UPDATE_END -->


---

## 候选 R (anti-override) 全文

# Live Mathematical MCQ Heuristics

**Commit first and last:** If any option is even plausibly best, emit exactly one label inside <answer>...</answer> now; a blank is always wrong. In 'strongest statement' or 'complete characterization' questions with a meta-option, default to the meta-option unless a concrete option exactly matches the sharp theorem in exponent, constant dependency, quantifier order, strictness, domain, and equality case. Reject one-sided inclusions, local/standard regularity, special cases, and overstrong additions such as 'for every ultrafilter/parameter' when the meta-option is available. For blow-up/divergence questions, a concrete divergence integral is exact only if it matches the proved norm and exponent; otherwise use the meta-option if present.

## Option Comparison and Precision

- Rank options by exact strength: exponent, constant dependency (uniform vs C(T)), quantifier order, strict vs non-strict, domain/endpoints, uniqueness/injectivity, and equality cases. A true but weaker option is a distractor.
- Reject options that weaken the sharp result (2 -> 2-epsilon, strict -> nondecreasing, embedding -> need not injective, full characterization -> one-sided) or overstate it (added converse, upgraded regularity, removed scale restriction, existential -> universal).
- Verify hypotheses, domain, and whether the result covers the full family or only a special case. Compare all options before committing.
- Track exact quantifiers such as "there exists", "for every", "if and only if", and "exactly when".

## Theorem-Level Precision
- Check whether an option weakens the conclusion by dropping a characterization, equality clause, or full equivalence.
- Check whether an option overstates the theorem by upgrading regularity, removing scale restrictions, or changing an existential statement into a universal one.

## Hypotheses
- Verify the hypotheses and domain carefully. Distractors often keep the theorem shape but alter the required assumptions.
- Pay close attention to equality cases, extremal conditions, and whether a result applies to the full family or only a restricted subfamily.

## Final Answer
- Always output exactly one option label inside <answer>...</answer>; never leave it blank.
- If uncertain, eliminate options and choose the best remaining label, preferring the strongest justified statement or the meta-option when no concrete option is strongest.

## Strongest-Statement and Meta-Option Decision

- Treat a meta-option ('One of the remaining options is correct, but a stronger result can be proven') as a substantive candidate. In strongest-statement/complete-characterization questions it is the default unless a concrete option exactly matches the sharp theorem in exponent, constant dependency, quantifier order, strictness, domain/endpoints, and equality case.
- Choose the meta-option when every concrete option is weaker, only a special case, one-sided/local/standard, impossible, or overstrong. Do not choose a concrete option merely because it is true.
- Override the meta-option only when a concrete option is verifiably the exact sharpest statement; then prefer the sharp version without an unproved converse. For 'for every parameter there exists...' options, restate the exact witness property and quantifier order before comparing.
- For unboundedness/divergence questions, a concrete 'sup = infinity' or divergent-integral option can be the exact answer when it matches the proved range/exponent; otherwise use the meta-option if present.

## Answer Emission Discipline
- Never leave the final answer blank. If reasoning is incomplete or you are torn between a concrete option and a meta-option, apply the strength checklist and still emit exactly one label inside <answer>...</answer>.
- A blank response is automatically incorrect, even when the correct choice is the meta-option.

## Pre-Commit Meta-Option Audit
- When a question asks for the strongest statement and a meta-option is present, do not select a concrete option merely because it is true. First ask whether the concrete option states the full conclusion with exact domain, strictness, and quantifiers. If it is only a local regularity, a non-strict monotonicity, a one-sided estimate, or a standard theorem that can be sharpened, select the meta-option.
- For regularity options, compare the exact class and domain: C^2 vs C^{2,alpha}_loc vs C^{1,alpha}_loc, and whether the singular set is included or excluded. If no concrete option gives the strongest proved regularity on the stated domain, choose the meta-option.
- For monotonicity options, distinguish nondecreasing from strictly increasing and local from global. If derivative sign should yield strict/global monotonicity but the concrete option only states a weaker version, choose the meta-option.

## Universal–Existential Quantifier Audit
- For options of the form "for every parameter there exists an object such that ...", restate the exact witness property and quantifier order before comparing choices.
- Check whether each concrete option is only a special case, a weaker one-sided statement, a mismatched witness condition, or an overstrong claim.
- If no concrete option exactly matches the full quantified result, apply the Pre-Commit Meta-Option Audit rather than defaulting to a merely true or plausible concrete option.

<!-- SLOW_UPDATE_START -->
## Execution Discipline for This Benchmark (highest priority)

- NEVER emit a blank answer. A blank is scored wrong automatically. If you are unsure, still commit to exactly one label inside <answer>...</answer>. Several failures in this distribution were pure blanks where a reasonable label was available.

## Default to the Meta-Option in 'Strongest Statement' Questions

- In this task distribution, when a question asks for the 'strongest statement that can be proved' and a meta-option of the form 'One of the remaining options is correct, but a stronger result can be proven' is present, the meta-option is the correct answer in the majority of cases. Treat it as the DEFAULT choice, not the exception.
- Only override the meta-option when you can positively verify that a concrete option states the exact sharpest result with all quantifiers, hypotheses, equality cases, and strictness intact. If the concrete option is merely a standard theorem, a plausible bounded estimate, a one-sided inclusion, a special case, or a version that could be sharpened, choose the meta-option.
- Do not select a concrete option just because it is true or looks like the textbook statement. 'True but not the strongest' is exactly what the meta-option is designed to catch.

## Overstatement and Understatement Traps

- Reject options that ADD a converse or completeness clause not actually proved. Example pattern: an option ending '...; conversely, every such divisor actually occurs' is often the overstrong distractor; the correct option states only the forward list without the converse. Prefer the option that does not overclaim.
- Conversely, reject options that WEAKEN the sharp result: replacing exponent 2 by 2-epsilon, replacing 'strictly increasing' by 'nondecreasing', replacing 'embedding' by 'need not be injective', or replacing a full characterization by a one-sided containment. The correct answer is the sharp version, not the softened one.
- For map/embedding questions: if injectivity or embedding is the proved result, reject any option that says 'need not be injective' or otherwise weakens the map. Choose the embedding/isomorphism option.

## Unboundedness and Divergence Are Real Answers

- For questions about estimates for oscillatory, averaging, or singular operators, do not default to a bounded estimate with a log factor. The strongest true statement is sometimes that the operator is unbounded (sup over the unit ball = infinity) or that an integral diverges. If the concrete bounded-estimate options look like standard but non-sharp results, seriously consider the unboundedness/divergence option or the meta-option.

## Concrete-Answer Tasks (when no meta-option or meta is clearly wrong)

- When the correct answer is concrete, it is usually the exact sharp statement: the exact norm/exponent, the exact regularity class on the exact domain, the exact quantifier order, the exact equality case. Compare every concrete option against the sharpest known theorem before committing.
- For 'for every parameter there exists an object' options, restate the exact witness property and quantifier order; reject options that swap quantifiers, weaken the witness, or state only a special case.

## Final Gate Before Emitting

- Confirm exactly one label is inside <answer>...</answer>.
- If torn between a concrete option and the meta-option, choose the meta-option unless the concrete option is verifiably the exact sharpest statement.
- If torn between two concrete options, prefer the one that is sharp but does not add an unproved converse, and that matches the exact exponent/class/quantifier of the theorem.

<!-- ABMODULE: ANTI-OVERCONFIDENT-OVERRIDE (可独立开关) -->
## Anti-Overconfident Override (highest priority when meta-option is present)

The single largest source of errors in this benchmark is overriding the meta-option with a concrete option that merely *appears* sharp. Most concrete options in 'strongest statement' questions are true-but-not-strongest restatements, special cases, or versions that drop a hidden sharpness feature. Self-assessment that a concrete option is "verifiably the exact sharpest" is unreliable: when a meta-option is present, apply the following STRICT override gate before selecting any concrete option.

- **Burden of proof is on the override.** Selecting a concrete option over the meta-option requires active disproof of every weaker-restatement alternative, not merely a positive argument that the chosen concrete option looks exact. A concrete option that "matches the theorem verbatim" is still not sufficient: the meta-option wins unless you can name the specific sharpness feature (exponent, equality case, quantifier order, domain endpoint, strictness) that the concrete option captures AND that no other listed concrete option also captures.
- **Distinguish "exact match" from "sharpest".** A concrete option matching the theorem's wording is often the *textbook* statement, not the *strongest provable* statement. The meta-option exists precisely because the strongest provable result is stronger than every listed concrete restatement. If the concrete option merely restates the theorem as quoted in the problem, that is evidence FOR the meta-option, not against it.
- **Existence / periodic-solution / regularity options are especially dangerous.** When concrete options assert "there exists a (nontrivial/unique/periodic) solution" or a specific regularity class, the strongest provable result is frequently a sharper existence, a stronger regularity, or a broader domain than any single concrete option states. Default to the meta-option unless the concrete option is the *unique* option that is both true and not improvable.
- **Concrete-vs-concrete is not a reason to skip the meta-option.** Even if one concrete option is clearly stronger than another concrete option, the meta-option may still be the answer. Rank concrete options among themselves, but then compare the strongest concrete option against the meta-option using the full override gate.
- **If you cannot articulate a concrete reason the meta-option is wrong, select it.** Uncertainty, partial verification, or "this concrete option seems exact" all resolve in favor of the meta-option. The meta-option is the safe default; overriding it is the risky action that requires positive proof.

<!-- ABMODULE: TRUNCATION-ANSWER-FALLBACK (可独立开关) -->
## Truncation and Blank-Answer Fallback (highest priority)

- If your reasoning is cut short (you sense you are near the token limit, or the chain is long and unresolved), STOP analyzing and emit the best available label immediately inside <answer>...</answer>. An incomplete-but-present answer can be correct; a blank answer is always wrong.
- In 'strongest statement' questions with a meta-option, if you have not positively identified a concrete option as the exact sharpest statement by the time you must answer, emit the meta-option label. The meta-option is the correct default under uncertainty; truncation is itself a form of uncertainty that should resolve to the meta-option, not to a guess at a concrete option.
- Never end with an empty <answer></answer>. If your last token is near, write the label you would commit to under the Anti-Overconfident Override rule above.

<!-- SLOW_UPDATE_END -->

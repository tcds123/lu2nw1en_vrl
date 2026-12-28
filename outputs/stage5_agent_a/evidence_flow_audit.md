# A0 evidence-flow audit

## Round summary
- R1: accepted=False net=-1 rescues=35 regressions=36 items=70 states={'current_fail': 49, 'current_pass': 21} rescue_slots=82 q_with_rescue=35
- R2: accepted=True net=21 rescues=50 regressions=29 items=70 states={'current_fail': 51, 'current_pass': 19} rescue_slots=99 q_with_rescue=40

## Merge call (truncation + extraction)
- R1 base: {'finish': 'length', 'content_len': 9930, 'has_close_tag': False, 'n_tags': 8, 'extracted_len': 9930, 'extracted_items': 8}
- R1 -#c2: {'finish': 'stop', 'content_len': 15614, 'has_close_tag': True, 'n_tags': 12, 'extracted_len': 15587, 'extracted_items': 12}
- R2 base: {'finish': 'length', 'content_len': 10058, 'has_close_tag': False, 'n_tags': 8, 'extracted_len': 10058, 'extracted_items': 8}
- R2 -#c2: {'finish': 'stop', 'content_len': 15614, 'has_close_tag': True, 'n_tags': 12, 'extracted_len': 15587, 'extracted_items': 12}

pool R1 == R2 text: True

## Stage concrete ratio
- r1_distill: 3/3 concrete
- r2_distill: 3/3 concrete
- r1_pool: 12/12 concrete
- r2_pool: 12/12 concrete

## Composed coverage
- R1: pool_items=0 composed_len=2941
- R2: pool_items=12 composed_len=3526
   - Mandatory Pre-Coding Hand-Trace of Sample I/O: bigram_frac=0.13 title_in_skill=False
   - Match I/O Paradigm to Execution Environment: bigram_frac=0.05 title_in_skill=False
   - Constraint-Aware Complexity Verification: bigram_frac=0.18 title_in_skill=False
   - Explicit Output Format and Indexing Disambiguation: bigram_frac=0.15 title_in_skill=False
   - Explicit Invariant and Predicate Articulation: bigram_frac=0.11 title_in_skill=False
   - Explicit Edge Case and Degenerate Guard Specification: bigram_frac=0.08 title_in_skill=False
   - Granular Modular Arithmetic and Type Safety: bigram_frac=0.12 title_in_skill=False
   - Prefer General Heuristics Over Problem-Specific Spoilers: bigram_frac=0.06 title_in_skill=False
   - Robust Token-Based Input Parsing: bigram_frac=0.29 title_in_skill=False
   - Explicit Anti-Pattern and Trap Warnings: bigram_frac=0.13 title_in_skill=False
   - Procedural Sub-Step Decomposition for Complex Logic: bigram_frac=0.08 title_in_skill=False
   - Mathematical Reduction and Closed-Form Mandate: bigram_frac=0.11 title_in_skill=True

## Concrete items fate (top examples)
- r2 qdistill [Structured Execution Gates for Algorithm Verificat] frac_pool=0.789 frac_skill=0.132 ex='"### Gate 1: Hand-Trace Sample I/O (Mandatory Pre-Coding). Before writing any code, manual'
- r1 qdistill [Warn Against Specific Algorithmic Anti-Patterns] frac_pool=0.418 frac_skill=0.036 ex='"Sign-error in inclusion-exclusion is the #1 failure mode here. Write the formula as: tota'
- r1 qdistill [Embed Concrete Hand-Tracing of Sample I/O] frac_pool=0.311 frac_skill=0.098 ex='"Before writing any code, manually compute the answer for the smallest non-trivial cases u'
- r2 qdistill [Proactive 64-Bit Integer Overflow Guarding] frac_pool=0.261 frac_skill=0.522 ex='"Decide input types up front: integers vs floats vs strings. Cast once, reuse. Parse all i'
- r2 qdistill [Explicit Floating-Point Output Formatting Constrai] frac_pool=0.167 frac_skill=0.028 ex='"For floating-point answers with a required precision (e.g., 1e-4), explicitly print with '
- r1 qdistill [Explicitly Enumerate Degenerate Sub-Cases and Edge] frac_pool=0.14 frac_skill=0.0 ex='"Explicitly enumerate the degenerate sub-cases the formula must handle: If any two of N1, '
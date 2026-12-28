# Mechanism appendix — APPS-Plus weekend

生成 2026-12-26T02:49:03Z

## 1. Per-slice accuracy (Test2765 split into Mini241 / 1965 / 559)

| slice | n | AR1 | P | S0 | A0 | SkillOpt |
|---|---|---|---|---|---|---|
| mini241 | 241 | 154/241 (63.9%) | 143/241 (59.3%) | 140/241 (58.1%) | 132/241 (54.8%) | 163/241 (67.6%) |
| test1965 | 1965 | 1222/1965 (62.2%) | 1211/1965 (61.6%) | 1142/1965 (58.1%) | 1196/1965 (60.9%) | 1337/1964 (68.1%) |
| test559rt | 559 | 352/559 (63.0%) | 351/559 (62.8%) | 325/559 (58.1%) | 329/559 (58.9%) | 388/559 (69.4%) |
| all2765 | 2765 | 1728/2765 (62.5%) | 1705/2765 (61.7%) | 1607/2765 (58.1%) | 1657/2765 (59.9%) | 1888/2764 (68.3%) |

## 2. class-Solution subset (260 items; diagnosis P0 = LeetCode-style I/O protocol)

| arm | covered | hard pass | rate |
|---|---|---|---|
| AR1 | 260/260 | 3 | 1.15% |
| P | 260/260 | 2 | 0.77% |
| S0 | 260/260 | 2 | 0.77% |
| A0 | 260/260 | 2 | 0.77% |
| A1 | 260/260 | 3 | 1.15% |
| SkillOpt | 260/260 | 3 | 1.15% |

## 3. AR1 vs P transitions on the frozen-verify (Mini241) and full test

- covered by both: 2765; AR1-only pass 266, P-only pass 243, both 1462, neither 794
- class-Solution transitions (AR1,P): {(0, 0): 257, (1, 1): 2, (1, 0): 1}
- non-class-Solution: n=2505; AR1-only 265, P-only 243, both 1460, neither 537

## 4. Reasoning length / truncation per slice (AR1r formal re-test on 559)

- test559rt AR1r: n=559, mean completion tokens 785, median 339, max 16384
- test1965 AR1: n=1965, mean completion tokens 869, median 345, max 16384

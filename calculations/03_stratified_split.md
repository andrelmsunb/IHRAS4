# Stage 3 — Stratified three-way split (60/20/20)

**Code:** `heartcdss/pipeline.py::step_03_split` · **Output:** `outputs/tables/split_assignment.csv`
(partition of every row, so the split can be audited)

Two calls of `train_test_split(..., stratify=y, random_state=42)`:

1. 303 → test **60** + development 243  (`test_size = 60`)
2. 243 → validation **61** + training **182**  (`test_size = 61`)

Stratification keeps the prevalence $\pi = 139/303 = 0.4587$ in every part:
expected positives in the test set = 60 × 0.4587 = 27.52 → 28.

| partition | n | disease | no disease | prevalence | share of 303 |
|---|---|---|---|---|---|
| train | 182 | 83 | 99 | 45.6% | 60.1% |
| validation | 61 | 28 | 33 | 45.9% | 20.1% |
| test | 60 | 28 | 32 | 46.7% | 19.8% |
| train+validation | 243 | 111 | 132 | 45.7% | 80.2% |

Disjointness is asserted in the code (`test ∩ development = ∅`).

**Manuscript:** 182 / 61 / 60 (Table 2) and 243 + 60 (Statistical Analysis) — reproduced exactly.
Note, however, that the manuscript confusion matrix (TN 31 + TP 22 + FP 3 + FN 5) sums to **61**, not 60 (file 11).

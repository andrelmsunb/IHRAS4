# Stage 8 — Interpretability: permutation importance (Table 8)

**Code:** `heartcdss/pipeline.py::step_10_importance` (`sklearn.inspection.permutation_importance`) ·
**Outputs:** `outputs/tables/table8_permutation_importance.csv`, `permutation_importance_all_repeats.csv`

## 10.1 Definition

For feature $j$ and repeat $r = 1..R$ (R = 30, `random_state = 42`), shuffle column $j$
of the **raw** test matrix (before imputation/encoding, so `thal` is permuted as one variable) and recompute the AUC:

$$I_j = \frac1R\sum_{r=1}^R\left(AUC_{base} - AUC_{j,r}^{perm}\right), \qquad SD_j = \text{population SD over } r$$

Cumulative share: $c_k = \sum_{i\le k}\max(I_{(i)},0)\,/\,\sum_i \max(I_i,0)$.

## 10.2 Worked example — `ca`

$AUC_{base}$ = 0.9431. Over the 30 shuffles the drop ranges from 0.0179 to 0.1719;
mean = **0.0783**, SD = **0.0344**. First five drops: 0.0926, 0.1719, 0.0770, 0.1205, 0.0692.

## 10.3 Ranking (all 13 predictors)

| rank | feature | importance | cumulative share | manuscript rank | manuscript importance |
|---|---|---|---|---|---|
| 1 | ca | 0.0783 ± 0.0344 | 47.3% | 1 | 0.142 ± 0.018 |
| 2 | cp | 0.0274 ± 0.0124 | 63.8% | 3 | 0.076 ± 0.014 |
| 3 | slope | 0.0143 ± 0.0121 | 72.5% |  |  |
| 4 | exang | 0.0137 ± 0.0086 | 80.8% |  |  |
| 5 | thalach | 0.0113 ± 0.0074 | 87.7% |  |  |
| 6 | thal | 0.0059 ± 0.0167 | 91.2% |  |  |
| 7 | fbs | 0.0057 ± 0.0042 | 94.6% |  |  |
| 8 | trestbps | 0.0048 ± 0.0024 | 97.5% | 11 |  |
| 9 | oldpeak | 0.0032 ± 0.0042 | 99.5% | 2 | 0.089 ± 0.012 |
| 10 | age | 0.0009 ± 0.0020 | 100.0% | 9 |  |
| 11 | sex | -0.0017 ± 0.0092 | 100.0% |  |  |
| 12 | restecg | -0.0019 ± 0.0030 | 100.0% |  |  |
| 13 | chol | -0.0030 ± 0.0031 | 100.0% | 12 |  |

`ca` is confirmed as the dominant predictor; `cp` is second. `oldpeak`, ranked 2nd in the manuscript
(0.089), ranks **9th** here. 4 predictors reach 80 % of the
cumulative importance.

# Stage 2 — Leakage-free preprocessing (Table 2)

**Code:** `heartcdss/preprocessing.py` · **Output:** `outputs/tables/preprocessing_scaler_train.csv`

All transformers sit inside a scikit-learn `Pipeline`; `fit` sees only the rows being trained on
(the 182 training rows, the 4 training folds inside CV, or the 243 development rows for the final model).

| step | rule | fitted value (182 training rows) |
|---|---|---|
| impute `ca` | median of training `ca` | **0** |
| impute `thal` | mode of training `thal` | **3** |
| one-hot `thal` | categories seen in training | 3, 6, 7 → 3 dummies |
| standardise | $z = (x-\mu_{train})/\sigma_{train}$ | table below |

Missing values per partition: {"train": {"ca": 1}, "validation": {"thal": 1}, "test": {"ca": 3, "thal": 1}}.

Model inputs after preprocessing: **15** = 1 (`ca`) + 3 (`thal` dummies) + 11 standardised predictors.

| feature | mean_train | sd_train |
|---|---|---|
| ca | 0.571 | 0.847 |
| age | 54.599 | 9.102 |
| sex | 0.654 | 0.476 |
| cp | 3.115 | 0.974 |
| trestbps | 130.940 | 18.138 |
| chol | 249.841 | 54.576 |
| fbs | 0.148 | 0.355 |
| restecg | 0.951 | 0.996 |
| thalach | 149.467 | 23.395 |
| exang | 0.313 | 0.464 |
| oldpeak | 1.043 | 1.125 |
| slope | 1.588 | 0.593 |

Worked example — first test patient (row 302), age = 38:
$z$ = (38 − 54.599) / 9.102 = **-1.824**.
($\sigma$ is the population SD, `ddof = 0`, as in `StandardScaler`.)

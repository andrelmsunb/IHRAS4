# Stage 5 — GridSearchCV hyperparameter optimisation (Table 6)

**Code:** `heartcdss/models.py::GRIDS`, `heartcdss/pipeline.py::step_07_tuning` ·
**Outputs:** `outputs/tables/table6_hyperparameters.csv`, `grid_<model>.csv`

`GridSearchCV(scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=42))` on the 182
training rows; the selected configuration is the one with the highest mean CV AUC, then confirmed on the 61
validation rows (never on the test rows). Search spaces are exactly those of Table 6.

## 7.1 SVM (RBF) — full grid (4 × 4 = 16 configurations), sorted by mean CV AUC

| params | mean_test_score | std_test_score | rank_test_score | mean_fit_time |
|---|---|---|---|---|
| {"C": 10, "gamma": 0.01} | 0.867 | 0.058 | 1 | 0.005 |
| {"C": 100, "gamma": 0.001} | 0.864 | 0.066 | 2 | 0.007 |
| {"C": 0.1, "gamma": 0.01} | 0.862 | 0.064 | 3 | 0.009 |
| {"C": 0.1, "gamma": 0.001} | 0.860 | 0.062 | 4 | 0.007 |
| {"C": 1, "gamma": 0.001} | 0.859 | 0.063 | 5 | 0.012 |
| {"C": 0.1, "gamma": "auto"} | 0.859 | 0.067 | 6 | 0.012 |
| {"C": 0.1, "gamma": "scale"} | 0.859 | 0.068 | 7 | 0.014 |
| {"C": 1, "gamma": 0.01} | 0.858 | 0.064 | 8 | 0.007 |
| {"C": 10, "gamma": 0.001} | 0.856 | 0.065 | 9 | 0.008 |
| {"C": 100, "gamma": 0.01} | 0.846 | 0.073 | 10 | 0.004 |
| {"C": 1, "gamma": "auto"} | 0.843 | 0.070 | 11 | 0.009 |
| {"C": 1, "gamma": "scale"} | 0.841 | 0.075 | 12 | 0.009 |
| {"C": 10, "gamma": "auto"} | 0.809 | 0.065 | 13 | 0.005 |
| {"C": 10, "gamma": "scale"} | 0.804 | 0.069 | 14 | 0.009 |
| {"C": 100, "gamma": "scale"} | 0.776 | 0.051 | 15 | 0.010 |
| {"C": 100, "gamma": "auto"} | 0.774 | 0.048 | 16 | 0.010 |

## 7.2 Table 6 — recomputed

| model | grid size | best (recomputed) | manuscript | CV AUC default | CV AUC tuned | gain | val AUC default→tuned |
|---|---|---|---|---|---|---|---|
| SVM (RBF) | 16 | {"C": 10, "gamma": 0.01} | {"C": 0.1, "gamma": "scale"} | 0.8408 | 0.8672 | +0.0264 | 0.9242 → 0.9232 |
| AdaBoost | 9 | {"learning_rate": 0.5, "n_estimators": 50} | {"n_estimators": 100, "learning_rate": 1.0} | 0.8598 | 0.8615 | +0.0017 | 0.8939 → 0.8972 |
| Logistic Reg. | 6 | {"C": 1, "solver": "liblinear"} | {"C": 1, "solver": "lbfgs"} | 0.8708 | 0.8708 | +0.0000 | 0.9188 → 0.9188 |
| Linear SVM | 4 | {"C": 1} | {"C": 1} | 0.8692 | 0.8692 | +0.0000 | 0.9123 → 0.9123 |

**Alternative reading — "Grid Search on the validation set" (abstract):** every grid point fitted on the 182
training rows and scored by AUC on the 61 validation rows (`PredefinedSplit`; tables `grid_valselect_<model>.csv`):

| label | optimum (5-fold CV) | optimum (validation set) | best validation AUC | tied grid points |
|---|---|---|---|---|
| SVM (RBF) | {"C": 10, "gamma": 0.01} | {"C": 1, "gamma": 0.01} | 0.933 | 2 |
| AdaBoost | {"learning_rate": 0.5, "n_estimators": 50} | {"learning_rate": 0.5, "n_estimators": 50} | 0.897 | 1 |
| Logistic Reg. | {"C": 1, "solver": "liblinear"} | {"C": 0.1, "solver": "liblinear"} | 0.929 | 2 |
| Linear SVM | {"C": 1} | {"C": 0.1} | 0.925 | 1 |

Printed SVM optimum: C = 0.1, gamma = scale.

Gain for SVM (RBF): CV AUC 0.8408 → 0.8672
(Δ = +0.0264 = +2.6 points; manuscript: +2.3 %).
The manuscript optimum C = 0.1, gamma = scale has rank
**7 of 16** here.

## 7.3 Computational cost (last paragraph of the Hyperparameter Optimization section)

Wall-clock times measured with `time.perf_counter` on the machine in `outputs/results.json → environment`
(Intel64 Family 6 Model 186 Stepping 2, GenuineIntel), single thread (`n_jobs = 1`):

| label | n_combinations | fits (5·grid + refit) | grid wall time (s) |
|---|---|---|---|
| SVM (RBF) | 16 | 81 | 1.163 |
| AdaBoost | 9 | 46 | 4.937 |
| Logistic Reg. | 6 | 31 | 0.395 |
| Linear SVM | 4 | 21 | 1.413 |

* Mean fit time of one SVM (RBF) inside the grid: 0.0084 s (182 × 4/5 rows).
* Refit of the final SVM (RBF) on all 243 development rows: 0.0112 s (stage 6).

Manuscript: "a single SVM-RBF fit completes in well under one second, and the full grid on the order of seconds" —
confirmed
(SVM grid: 1.16 s).

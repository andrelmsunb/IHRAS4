# Variant — the identical protocol on all four hospitals of the cited dataset

**Config:** `configs/four_hospitals.yaml` · **Run:** `python scripts/run_all.py --config configs/four_hospitals.yaml` ·
**Outputs:** `outputs/four_hospitals/` (results.json, tables/, figures/, manuscript_vs_recomputed.csv)

The manuscript cites the UCI Heart Disease dataset (ref. b1, https://archive.ics.uci.edu/dataset/45/heart+disease) and states that it
"pools 303 records and 14 attributes from four hospitals". The cited dataset contains 303 records from
**one** hospital (Cleveland) and **920** from four. The main analysis (files 01–12) uses the 303 Cleveland records.
This file applies the **identical protocol** (seed 42, stratified 60/20/20, nine models, identical folds,
GridSearchCV, DeLong + Holm, refit on train + validation, permutation importance) to all four hospitals.

## 13.1 Data of the four hospitals (missing values per predictor)

All files SHA-256-verified (`configs/four_hospitals.yaml`). Missing values after recoding the impossible zeros
(chol, trestbps = 0 → missing):

| hospital | n | disease | trestbps | chol | fbs | restecg | thalach | exang | oldpeak | slope | ca | thal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cleveland | 303 | 139 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 2 |
| hungarian | 294 | 106 | 1 | 23 | 8 | 1 | 1 | 1 | 0 | 190 | 291 | 266 |
| switzerland | 123 | 115 | 2 | 123 | 75 | 1 | 1 | 1 | 6 | 17 | 118 | 52 |
| va | 200 | 149 | 57 | 56 | 7 | 0 | 53 | 53 | 56 | 102 | 198 | 166 |
| **total** | 920 | 509 | 60 | 202 | 90 | 2 | 55 | 55 | 62 | 309 | 611 | 486 |

Prevalence of disease in the pool: 509/920 = **55.3%**.

## 13.2 Protocol differences forced by the data

* **Split:** 60/20/20 of 920 → 552 / 184 / 184
  (stratified on the outcome, `random_state = 42`).
* **Imputation:** Table 2 imputes only `ca` (median) and `thal` (mode). In the pool the other predictors also have
  gaps, so they are median-imputed as well (`preprocessing: all_features`); every statistic is still fitted on the
  training rows only. `ca` is missing in 611 of 920 records
  (66.4%), so its imputed value dominates outside Cleveland.
* Hospital is **not** used as a predictor.

## 13.3 Key results: manuscript vs Cleveland (main analysis) vs four hospitals

| quantity | manuscript | Cleveland, 303 (cited file) | four hospitals, 920 (cited dataset) |
|---|---|---|---|
| records | 303 | 303 | 920 |
| with disease | 165 (54.5%) | 139 (45.9%) | 509 (55.3%) |
| train / validation / test | 182 / 61 / 60 | 182 / 61 / 60 | 552 / 184 / 184 |
| best model, CV accuracy | SVM (RBF) | AdaBoost | Random Forest |
| rank of SVM (RBF), CV accuracy | 1 | 7 | 2 |
| Holm-significant DeLong pairs | ≥ 5 / 6 shown | 8 / 36 | 8 / 36 |
| SVM (RBF) optimum | {"C": 0.1, "gamma": "scale"} | {"C": 10, "gamma": 0.01} | {"C": 0.1, "gamma": 0.01} |
| SVM (RBF) CV AUC gain from tuning | +0.023 | +0.026 | +0.014 |
| test confusion matrix | TN 31, TP 22, FP 3, FN 5 | TN 26, TP 26, FP 6, FN 2 | TN 61, TP 86, FP 21, FN 16 |
| test accuracy | 86.9% | 86.7% | 79.9% |
| test precision | 88.0% | 81.2% | 80.4% |
| test recall | 81.5% | 92.9% | 84.3% |
| test specificity | 91.2% | 81.2% | 74.4% |
| test F1 | 84.6% | 86.7% | 82.3% |
| test AUC [bootstrap 95% CI] | 0.962 [0.918, 0.991] | 0.943 [0.867, 0.996] | 0.886 [0.838, 0.931] |
| top-3 permutation importance | ca, oldpeak, cp | ca, cp, slope | cp, exang, sex |

## 13.4 Nine-model comparison on the pool (5-fold CV on 552 training rows)

| label | accuracy_mean | accuracy_sd | precision_mean | f1_mean | roc_auc_mean | roc_auc_sd | accuracy_mean_10seeds | roc_auc_mean_10seeds |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.803 | 0.062 | 0.807 | 0.824 | 0.864 | 0.047 | 0.804 | 0.870 |
| SVM (RBF) | 0.803 | 0.039 | 0.793 | 0.829 | 0.862 | 0.047 | 0.810 | 0.873 |
| Logistic Reg. | 0.792 | 0.055 | 0.804 | 0.813 | 0.868 | 0.041 | 0.804 | 0.874 |
| Linear SVM | 0.788 | 0.038 | 0.792 | 0.813 | 0.863 | 0.039 | 0.802 | 0.873 |
| Gradient Boost. | 0.786 | 0.061 | 0.790 | 0.811 | 0.850 | 0.043 | 0.790 | 0.860 |
| KNN | 0.785 | 0.053 | 0.811 | 0.802 | 0.867 | 0.057 | 0.791 | 0.859 |
| AdaBoost | 0.779 | 0.064 | 0.802 | 0.799 | 0.856 | 0.045 | 0.794 | 0.863 |
| Naive Bayes | 0.775 | 0.058 | 0.831 | 0.785 | 0.846 | 0.059 | 0.766 | 0.854 |
| Decision Tree | 0.716 | 0.036 | 0.751 | 0.739 | 0.714 | 0.037 | 0.713 | 0.712 |

## 13.5 Test-set performance by hospital (final SVM (RBF), threshold 0.5)

| hospital | n test | disease | accuracy | AUC |
|---|---|---|---|---|
| cleveland | 55 | 26 | 0.800 | 0.914 |
| hungarian | 64 | 22 | 0.844 | 0.889 |
| switzerland | 28 | 27 | 0.821 | 0.259 |
| va | 37 | 27 | 0.703 | 0.793 |

AUC is undefined where a hospital's test rows contain a single class.

## 13.6 Agreement with the manuscript

`outputs/four_hospitals/manuscript_vs_recomputed.csv`: **28 of 148** printed values are matched by the
four-hospital analysis (Cleveland: see [00_INDEX.md](00_INDEX.md)). Neither the Cleveland file nor the four-hospital
pool of the cited dataset reproduces the class counts (165/138), Table 3, Table 5, the SVM optimum, the test confusion
matrix or the AUC of 0.962 printed in the manuscript.

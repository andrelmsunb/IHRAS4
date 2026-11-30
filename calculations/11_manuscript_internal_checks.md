# Check — Internal consistency of the values printed in the manuscript

This step uses **only numbers printed in the manuscript** and checks them against each other with exact
arithmetic (`heartcdss/report.py::calc_11`). No data are needed.

## 11.1 Confusion matrix → Table 7

TN + TP + FP + FN = 31 + 22 + 3 + 5 = **61** patients, whereas the test set is stated as 60.
The printed point estimates are consistent with this 61-patient matrix:

| metric | k/n | derived | printed | Clopper–Pearson 95 % CI | printed CI |
|---|---|---|---|---|---|
| accuracy | 53/61 | 86.9% | 86.9% | [75.8%, 94.2%] | [76.1%, 94.3%] |
| precision | 22/25 | 88.0% | 88.0% | [68.8%, 97.5%] | [68.8%, 97.4%] |
| recall | 22/27 | 81.5% | 81.5% | [61.9%, 93.7%] | [61.9%, 93.7%] |
| specificity | 31/34 | 91.2% | 91.2% | [76.3%, 98.1%] | [76.3%, 98.1%] |
| f1 | 44/52 | 84.6% | 84.6% | — | [71.9%, 93.1%] |
| ppv | 22/25 | 88.0% | 88.0% | [68.8%, 97.5%] | [68.8%, 97.4%] |
| npv | 31/36 | 86.1% | 86.1% | [70.5%, 95.3%] | [70.5%, 95.3%] |

* All point estimates follow from the matrix with N = 61. Precision, recall, specificity, PPV and NPV intervals are
  the exact Clopper–Pearson intervals (precision upper limit 97.5 % vs 97.4 % printed). The accuracy interval
  printed ([76.1 %, 94.3 %]) is not the Clopper–Pearson interval for 53/61 ([75.8 %, 94.2 %]).
* Abstract and Table 7 give AUC-ROC = 96.2 %, while Table 3 gives 0.932 ± 0.019 for the same model (CV, before tuning).

## 11.2 Class balance

165/303 = 0.5446 → 54.5 % and 138/303 = 0.4554 → 45.5 %: arithmetically consistent, but the
official UCI file has 139 patients with disease and 164 without (file 01).

## 11.3 Table 5 ΔAUC = differences of Table 3 means

| comparison | Table 3 means | Table 5 ΔAUC |
|---|---|---|
| SVM (RBF) vs Decision Tree | 0.932 − 0.739 = +0.193 | 0.193 |
| SVM (RBF) vs Random Forest | 0.932 − 0.889 = +0.043 | 0.043 |
| SVM (RBF) vs Naive Bayes | 0.932 − 0.897 = +0.035 | 0.035 |
| AdaBoost vs Decision Tree | 0.942 − 0.739 = +0.203 | 0.203 |
| Logistic Reg. vs Decision Tree | 0.938 − 0.739 = +0.199 | 0.199 |
| SVM (RBF) vs AdaBoost | 0.932 − 0.942 = -0.010 | 0.01 |

Every ΔAUC in Table 5 is the difference of two cross-validation **means** (one value per model, five folds of
different patients). DeLong's test is defined for two ROC curves estimated on the **same** patients, so the
recomputed test (file 06) uses paired out-of-fold predictions.

## 11.4 Sizes

182 + 61 + 60 = 303; 182 + 61 = 243; 243 + 60 = 303 — consistent. Only the confusion-matrix total (61) disagrees.

# Stage 4 — Nine-model comparison under identical folds (Table 3)

**Code:** `heartcdss/models.py`, `heartcdss/pipeline.py::step_05_model_comparison` ·
**Outputs:** `outputs/tables/table3_model_comparison_cv.csv`, `cv_folds_all_seeds.csv`, `validation_set_metrics.csv`

## 5.1 Protocol

* Nine estimators with scikit-learn defaults, `random_state = 42`; identical
  `StratifiedKFold(5, shuffle=True, random_state=42)` folds on the 182 training rows for every model.
* Per fold $k$: fit on 4/5 of the rows, score the held-out 1/5. Summary: $\bar m = \frac15\sum_k m_k$,
  $SD = \sqrt{\frac14\sum_k (m_k-\bar m)^2}$.
* Stability: the same CV repeated with seeds 42–51 (10 × 5 = 50 folds per model).

## 5.2 Worked example — SVM (RBF), seed 42

| fold | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|
| 0.000 | 0.757 | 0.722 | 0.765 | 0.743 | 0.841 |
| 1.000 | 0.838 | 0.867 | 0.765 | 0.812 | 0.938 |
| 2.000 | 0.583 | 0.562 | 0.529 | 0.545 | 0.709 |
| 3.000 | 0.861 | 0.867 | 0.812 | 0.839 | 0.875 |
| 4.000 | 0.778 | 0.786 | 0.688 | 0.733 | 0.841 |

Accuracy: (0.7568 + 0.8378 + 0.5833 + 0.8611 + 0.7778) / 5 = **0.7634**, SD = **0.1093**.

## 5.3 Table 3 — recomputed (manuscript in parentheses), seed 42

| model | accuracy % | precision % | F1 % | AUC |
|---|---|---|---|---|
| SVM (RBF) | 76.3 ± 10.9 (86.9 ± 2.5) | 76.1 ± 12.6 (88.0 ± 3.2) | 73.5 ± 11.5 (84.6 ± 2.5) | 0.841 ± 0.084 (0.932 ± 0.019) |
| AdaBoost | 79.1 ± 7.3 (85.2 ± 3.1) | 80.6 ± 9.2 (84.6 ± 4.2) | 76.2 ± 6.9 (82.4 ± 3.2) | 0.860 ± 0.052 (0.942 ± 0.018) |
| Logistic Reg. | 79.1 ± 9.0 (85.2 ± 2.8) | 78.3 ± 9.8 (87.5 ± 3.5) | 77.0 ± 8.7 (83.0 ± 2.8) | 0.871 ± 0.096 (0.938 ± 0.021) |
| KNN | 75.8 ± 9.4 (83.6 ± 3.0) | 77.0 ± 10.3 (85.7 ± 3.7) | 71.6 ± 10.8 (82.1 ± 3.1) | 0.811 ± 0.070 (0.918 ± 0.022) |
| Linear SVM | 77.5 ± 8.4 (82.0 ± 3.4) | 78.5 ± 11.9 (83.3 ± 4.0) | 74.7 ± 7.9 (80.0 ± 3.5) | 0.869 ± 0.063 (0.923 ± 0.024) |
| Gradient Boost. | 76.9 ± 2.6 (82.0 ± 3.2) | 76.8 ± 4.1 (84.0 ± 3.9) | 73.7 ± 3.0 (80.0 ± 3.3) | 0.832 ± 0.045 (0.903 ± 0.026) |
| Naive Bayes | 77.4 ± 4.7 (80.3 ± 3.6) | 75.3 ± 5.8 (82.1 ± 4.3) | 75.5 ± 4.3 (78.6 ± 3.7) | 0.860 ± 0.046 (0.897 ± 0.028) |
| Random Forest | 76.9 ± 3.3 (77.0 ± 4.1) | 77.2 ± 6.3 (78.9 ± 4.8) | 73.8 ± 2.6 (75.0 ± 4.2) | 0.843 ± 0.046 (0.889 ± 0.031) |
| Decision Tree | 65.4 ± 7.2 (73.8 ± 4.5) | 62.5 ± 8.2 (75.0 ± 5.1) | 61.8 ± 8.0 (72.4 ± 4.6) | 0.651 ± 0.071 (0.739 ± 0.045) |

Ranking by CV accuracy: AdaBoost > Logistic Reg. > Linear SVM > Naive Bayes > Random Forest > Gradient Boost. > SVM (RBF) > KNN > Decision Tree.
In the manuscript SVM (RBF) is first with 86.9 ± 2.5 %; with the official data and this protocol it is
**7th** (76.3 %),
and the fold-to-fold accuracy SDs range from 2.6 to 10.9
points (folds of about 36 patients), versus 2.5–4.5 printed.

## 5.4 Ten-seed stability and validation-set check

| model | accuracy | acc SD | AUC | AUC SD | val. accuracy | val. AUC |
|---|---|---|---|---|---|---|
| SVM (RBF) | 0.776 | 0.062 | 0.858 | 0.056 | 0.787 | 0.924 |
| AdaBoost | 0.770 | 0.069 | 0.851 | 0.063 | 0.869 | 0.894 |
| Logistic Reg. | 0.803 | 0.065 | 0.871 | 0.058 | 0.836 | 0.919 |
| KNN | 0.783 | 0.059 | 0.841 | 0.061 | 0.787 | 0.901 |
| Linear SVM | 0.795 | 0.066 | 0.871 | 0.050 | 0.803 | 0.912 |
| Gradient Boost. | 0.750 | 0.074 | 0.844 | 0.059 | 0.803 | 0.889 |
| Naive Bayes | 0.795 | 0.062 | 0.868 | 0.058 | 0.869 | 0.909 |
| Random Forest | 0.769 | 0.055 | 0.854 | 0.053 | 0.836 | 0.926 |
| Decision Tree | 0.695 | 0.064 | 0.693 | 0.063 | 0.738 | 0.728 |

## 5.5 Table 3 read as single evaluations on the 61 validation rows

Every printed accuracy of Table 3 is an exact fraction of 61 (file 14), i.e. the printed numbers behave like
one evaluation on the 61-row validation set rather than five-fold means. The same quantity, recomputed
(fit on the 182 training rows, threshold 0.5):

| model | printed accuracy | printed correct / 61 | recomputed correct | recomputed accuracy | match |
|---|---|---|---|---|---|
| SVM (RBF) | 86.900 | 53 | 48 | 78.7% | no |
| AdaBoost | 85.200 | 52 | 53 | 86.9% | no |
| Logistic Reg. | 85.200 | 52 | 51 | 83.6% | no |
| KNN | 83.600 | 51 | 48 | 78.7% | no |
| Linear SVM | 82.000 | 50 | 49 | 80.3% | no |
| Gradient Boost. | 82.000 | 50 | 49 | 80.3% | no |
| Naive Bayes | 80.300 | 49 | 53 | 86.9% | no |
| Random Forest | 77.000 | 47 | 51 | 83.6% | no |
| Decision Tree | 73.800 | 45 | 45 | 73.8% | yes |

Matching counts: **1 of 9**.

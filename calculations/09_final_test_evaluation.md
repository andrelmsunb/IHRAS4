# Stage 7 — Final evaluation on the independent test set (Table 7)

**Code:** `heartcdss/pipeline.py::step_09_test_evaluation`, `heartcdss/metrics.py` ·
**Outputs:** `outputs/tables/table7_final_test.csv`, `test_predictions.csv`, `roc_curve_test.csv`

The tuned SVM (RBF) ({"C": 10, "gamma": 0.01}) is refitted on the **243** development rows
(training + validation) and scored **once** on the **60** test rows; class = 1 when
$\hat P(y=1\mid x)\ge 0.5$ (Platt-scaled SVM probability).

## 9.1 Confusion matrix (test set)

| | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | TN = **26** | FP = **6** |
| actual 1 | FN = **2** | TP = **26** |

Manuscript: TN = 31, FP = 3, FN = 5, TP = 22.

## 9.2 Threshold metrics with exact 95 % intervals

Clopper–Pearson: $[\,B^{-1}(0.025;\,k,\,n-k+1),\; B^{-1}(0.975;\,k+1,\,n-k)\,]$, $B^{-1}$ = Beta quantile.
Worked example (accuracy, k = 52, n = 60): lower = $B^{-1}(0.025; 52, 9)$ = 0.7541,
upper = $B^{-1}(0.975; 53, 8)$ = 0.9406.
F1 is not a binomial proportion; its interval is the percentile interval of 2000 stratified bootstrap resamples.

| metric | formula | k/n | value | 95 % CI | manuscript |
|---|---|---|---|---|---|
| accuracy | (TP+TN)/N | 52/60 | **86.7%** | [75.4%, 94.1%] | 86.9% [76.1%, 94.3%] |
| precision | TP/(TP+FP) | 26/32 | **81.2%** | [63.6%, 92.8%] | 88.0% [68.8%, 97.4%] |
| recall | TP/(TP+FN) | 26/28 | **92.9%** | [76.5%, 99.1%] | 81.5% [61.9%, 93.7%] |
| specificity | TN/(TN+FP) | 26/32 | **81.2%** | [63.6%, 92.8%] | 91.2% [76.3%, 98.1%] |
| f1 | 2TP/(2TP+FP+FN) | 52/60 | **86.7%** | [78.1%, 94.7%] | 84.6% [71.9%, 93.1%] |
| ppv | TP/(TP+FP) | 26/32 | **81.2%** | [63.6%, 92.8%] | 88.0% [68.8%, 97.4%] |
| npv | TN/(TN+FN) | 26/28 | **92.9%** | [76.5%, 99.1%] | 86.1% [70.5%, 95.3%] |

## 9.3 AUC-ROC

* $\widehat{AUC}$ = **0.9431** (manuscript 0.962); DeLong SE = 0.0326;
  95 % CI = AUC ± 1.96·SE = [0.879, 1.000] (clipped at 1).
* Stratified bootstrap (B = 2000, seed 42): [0.867, 0.996].

## 9.4 Youden's index

$J(t) = \text{sens}(t)+\text{spec}(t)-1$, maximised over the ROC thresholds.
Chosen **without the test set** on the out-of-fold scores of the 243 development rows:
$t^*$ = **0.463** (J = 0.682); test metrics at $t^*$: accuracy 86.7%,
recall 92.9%, specificity 81.2%.
For reference only (optimistic, uses test labels): $t^*_{test}$ = 0.563. Manuscript: 0.52.

## 9.5 ROC curve coordinates (ROC figure; `outputs/tables/roc_curve_test.csv`)

Each row is one distinct score threshold $t$: FPR = FP(t)/N₀, TPR = TP(t)/N₁. The area under the polygon by the
trapezoidal rule, $\sum_k (FPR_k-FPR_{k-1})(TPR_k+TPR_{k-1})/2$ = **0.9431**, equals the
Mann–Whitney/DeLong AUC above (0.9431).

| threshold | fpr | tpr | specificity | youden_J |
|---|---|---|---|---|
| inf | 0.000 | 0.000 | 1.000 | 0.000 |
| 0.991 | 0.000 | 0.036 | 1.000 | 0.036 |
| 0.959 | 0.000 | 0.107 | 1.000 | 0.107 |
| 0.956 | 0.031 | 0.107 | 0.969 | 0.076 |
| 0.686 | 0.031 | 0.821 | 0.969 | 0.790 |
| 0.679 | 0.062 | 0.821 | 0.938 | 0.759 |
| 0.674 | 0.062 | 0.857 | 0.938 | 0.795 |
| 0.642 | 0.125 | 0.857 | 0.875 | 0.732 |
| 0.563 | 0.125 | 0.929 | 0.875 | 0.804 |
| 0.459 | 0.219 | 0.929 | 0.781 | 0.710 |
| 0.454 | 0.219 | 0.964 | 0.781 | 0.746 |
| 0.275 | 0.438 | 0.964 | 0.562 | 0.527 |
| 0.251 | 0.438 | 1.000 | 0.562 | 0.562 |
| 0.037 | 1.000 | 1.000 | 0.000 | 0.000 |
